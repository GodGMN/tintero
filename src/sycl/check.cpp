#include "intel_device.hpp"
#include "host_vocabulary.hpp"
#include "pool_scores.hpp"
#include "projection.hpp"
#include "prompt_lookup.hpp"
#include "recurrent.hpp"
#include "ik2/gguf_reader.hpp"
#include "qwen4/weight_codec.hpp"
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <optional>
#include <random>
#include <string_view>

namespace {

void check_host_peaks() {
    using Host = tintero::intel::HostVocabulary;
    constexpr size_t tile = tintero::intel::vocabulary_tile;
    constexpr size_t first = 5 * Host::chunk + 38 * tile;
    constexpr size_t tail = Host::chunk - 38 * tile, n = Host::rows - first;
    Host host;
    host.scores.assign(2 * n, -3.0f);
    host.scores[1] = -0.0f;
    host.scores[3] = 0.0f;
    host.scores[n + tail - 1] = 5;
    host.scores[tail] = 7;
    host.scores.back() = 9;
    std::array<Host::Winner, 24> peaks;
    auto check = [&] { return host.peaks(first, 2, peaks); };
    if (check() != 11 || peaks[0].id != first + 1 || !std::signbit(peaks[0].score) ||
        peaks[3].id != first + tail - 1 || peaks[4].id != first + tail ||
        peaks[21].id != Host::rows - 1 || peaks[21].score != 9)
        throw std::runtime_error("Mismatched host vocabulary peaks");
    host.scores[tail + 1] = std::numeric_limits<float>::quiet_NaN();
    try {
        check();
    } catch (const std::runtime_error&) {
        std::cout << "Host vocabulary peaks PASS\n";
        return;
    }
    throw std::runtime_error("Accepted non-finite host vocabulary logits");
}

void check_router_words() {
    using namespace tintero::intel;
    // Include negative zero and both normal and subnormal high words.
    std::array<uint32_t, 6> words{0, 0x80000000u, 0x00010000u, 0x3f800000u, 0xbe990000u, 0xc1200000u};
    std::array<uint16_t, 6> high;
    const auto data = std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(words.data()), sizeof(words));
    if (!router_words(data) || !router_words(data, high)) throw std::runtime_error("Router words rejected");
    for (size_t i = 0; i < words.size(); ++i) {
        const auto v = qwen4::unpack<qwen4::QUANT_BF16>(reinterpret_cast<const uint8_t*>(high.data()), i);
        if (std::bit_cast<uint32_t>(v) != words[i]) throw std::runtime_error("Router bit pattern changed");
    }
    words.back() |= 1;
    if (router_words(data) || router_words(data, high)) throw std::runtime_error("Lossy router accepted");
    std::cout << "FP32 router high words PASS\n";
}

void check_mixture(sycl::queue& queue) {
    using namespace tintero::intel;
    constexpr size_t width = 2048, active = 8, tokens = 5;
    std::mt19937 rng(481);
    // All products and partial sums fit exactly in a double. Round
    // once per route, independent of host FMA support and contraction.
    auto sample = [&] { return float(int(rng() % 131071) - 65535) * 0x1p-16f; };
    std::vector<float> routed(tokens * active * width), scales(tokens * active);
    for (auto& x : routed) x = sample();
    for (auto& x : scales) x = std::abs(sample());
    std::vector<float> expected(tokens * width), actual(tokens * width);
    for (size_t t = 0; t < tokens; ++t) {
        for (size_t i = 0; i < active; ++i) {
            const auto k = t * active + i;
            for (size_t j = 0; j < width; ++j) {
                auto& v = expected[t * width + j];
                v = float(double(routed[k * width + j]) * scales[k] + v);
            }
        }
    }
    DeviceBuffer<float> data(queue, routed.size()), out(queue, actual.size());
    queue.copy(routed.data(), data.data(), data.size());
    for (size_t n = 1; n <= tokens; ++n) {
        mix_experts(queue, data.data(), std::span(scales).first(n * active), nullptr, nullptr, out.data());
        queue.copy(out.data(), actual.data(), n * width).wait_and_throw();
        if (std::memcmp(expected.data(), actual.data(), n * width * sizeof(float)))
            throw std::runtime_error("Mismatched ordered SYCL expert mixture");
    }
    std::cout << "Ordered SYCL expert mixture PASS\n";
}

void check_compact_router(sycl::queue& queue) {
    using namespace tintero::intel;
    if (!supports_bmg_tiles(queue.get_device()) || !supports_subgroup32(queue.get_device()) ||
        queue.get_device().get_info<sycl::info::device::max_work_group_size>() < 256) return;
    constexpr size_t width = 2048, rows = 256, count = rows * width;
    std::mt19937 rng(1729);
    std::uniform_real_distribution<float> random(-1, 1);
    std::vector<float> x(width), raw(count + width), expected(rows + 1), actual(rows + 1);
    for (auto& v : x) v = random(rng);
    for (size_t j = 0; j < count; ++j)
        raw[j] = std::bit_cast<float>(std::bit_cast<uint32_t>(random(rng)) & 0xffff0000u);
    for (size_t j = count; j < raw.size(); ++j) raw[j] = random(rng);
    std::vector<uint16_t> high(count);
    const auto* bytes = reinterpret_cast<const uint8_t*>(raw.data());
    if (!router_words({bytes, count * sizeof(float)}, high)) throw std::runtime_error("Invalid router fixture");
    DeviceBuffer<float> input(queue, width), output(queue, rows + 1);
    DeviceBuffer<uint8_t> weights(queue, raw.size() * sizeof(float)), packed(queue, count * sizeof(uint16_t));
    queue.copy(x.data(), input.data(), width);
    queue.memcpy(weights.data(), bytes, weights.size());
    queue.memcpy(packed.data(), high.data(), packed.size());
    const auto* shared = weights.data() + count * sizeof(float);
    project(queue, qwen4::QUANT_F32, width, {weights.data(), count * sizeof(float)},
            input, {output.data(), rows}, rows, {.subgroup32 = true});
    project(queue, qwen4::QUANT_F32, width, {shared, width * sizeof(float)},
            input, {output.data() + rows, 1}, 1, {.subgroup32 = true});
    queue.copy(output.data(), expected.data(), rows + 1);
    project_compact_router(queue, packed.data(), shared, input.data(), output.data(), output.data() + rows);
    queue.copy(output.data(), actual.data(), rows + 1).wait_and_throw();
    if (std::memcmp(expected.data(), actual.data(), actual.size() * sizeof(float)))
        throw std::runtime_error("Mismatched compact router or shared gate");
    constexpr size_t limit = qwen4::Weights::draft_batch;
    constexpr float guard = -0x1p120f;
    // The first rows of this fixture also cover both BF16 control
    // shapes. Compare with the corresponding uncompressed FP32 dots.
    for (size_t n : {64, 128}) {
        queue.fill(output.data(), guard, n + 1);
        project(queue, qwen4::QUANT_BF16, width, {packed.data(), n * width * sizeof(uint16_t)},
                input, {output.data(), n}, n, {.subgroup32 = true});
        queue.copy(output.data(), actual.data(), n + 1).wait_and_throw();
        if (actual[n] != guard || std::memcmp(expected.data(), actual.data(), n * sizeof(float)))
            throw std::runtime_error("Mismatched BF16 control projection");
    }
    DeviceBuffer<float> batch(queue, width * limit), combined(queue, limit * (rows + 1) + 1);
    std::vector<float> inputs(batch.size()), result(combined.size()), reference(combined.size());
    for (auto& v : inputs) v = random(rng);
    queue.copy(inputs.data(), batch.data(), inputs.size());
    for (size_t n = 2; n <= limit; ++n) {
        const size_t total = n * (rows + 1);
        const Routes plan{.count = n, .separate_inputs = true, .subgroup32 = true, .tokens = n, .prompt = true};
        project(queue, qwen4::QUANT_BF16, width, {packed.data(), packed.size()}, batch,
                {combined.data(), n * rows}, rows, plan);
        project(queue, qwen4::QUANT_F32, width, {shared, width * sizeof(float)}, batch,
                {combined.data() + n * rows, n}, 1, plan);
        queue.copy(combined.data(), reference.data(), total);
        queue.fill(combined.data(), guard, total + 1);
        project_compact_router(queue, packed.data(), shared, batch.data(), combined.data(),
                               combined.data() + n * rows, n);
        queue.copy(combined.data(), result.data(), total + 1).wait_and_throw();
        if (result[total] != guard || std::memcmp(result.data(), reference.data(), total * sizeof(float)))
            throw std::runtime_error("Mismatched batched router or shared gate");
    }
    std::cout << "Compact FP32 router and shared gate PASS\n";
}

void check_pool_scores() {
    using namespace tintero::intel;
    constexpr size_t dim = 128, heads = 4;
    std::mt19937 rng(457);
    std::uniform_real_distribution<float> random(-1, 1);
    std::vector<float> q(heads * dim), keys(8192 * dim);
    for (float& x : q) x = random(rng);
    std::vector<uint16_t> packed(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        const auto key = sycl::half(random(rng));
        packed[i] = std::bit_cast<uint16_t>(key);
        keys[i] = float(key);
    }
    for (size_t pools : {1, 15, 16, 17, 63, 64, 65, 513, 4096, 8179, 8192}) {
        // Check the final masked store and values near the selection boundary.
        std::vector<float> ref(pools + 1), actual(pools + 1);
        ref.back() = actual.back() = -1;
        score_tiles(keys.data(), q.data(), ref.data(), pools, dim, heads);
        score_pools(keys.data(), packed.data(), q.data(), actual.data(), pools, dim, heads);
        if (actual != ref) throw std::runtime_error("Mismatched QSA pool scores");
    }
    for (size_t n : {512, 513, 1024, 8179, 8192}) {
        std::vector<float> scores(n, 0.0f);
        auto check_rank = [&] {
            for (size_t k : {size_t(1), n / 3, size_t(512), n - 1})
                if (top_pools(scores, k) != rank_pools(scores, k))
                    throw std::runtime_error("Mismatched QSA selection");
        };
        check_rank();
        for (auto& v : scores) v = float(rng() % 17);
        check_rank();
        for (auto& v : scores) v = std::max(0.0f, random(rng));
        check_rank();
        std::sort(scores.begin(), scores.end());
        check_rank();
        std::reverse(scores.begin(), scores.end());
        check_rank();
    }
    std::vector<float> tied(129, 1.0f);
    tied[64] = tied[128] = 3.0f;
    tied[63] = 2.0f;
    if (top_pools(tied, 5) != std::vector<int>{0, 1, 63, 64, 128})
        throw std::runtime_error("Mismatched QSA pool order or tie break");
    std::cout << "QSA pool scores PASS\n";
}

void check_vocabulary_peaks(sycl::queue& queue) {
    using namespace tintero::intel;
    using Winner = qwen4::Weights::TargetTiles::Winner;
    constexpr size_t start = 49152, rows = vocabulary_tile + 1, pitch = rows + 3;
    constexpr size_t tokens = 3, plane = 2 * tokens;
    std::vector<float> logits(pitch * tokens, -6.0f);
    logits[128] = logits[256] = 9; // Same lane.
    logits[pitch + 18] = logits[pitch + 19] = 8; // Different lanes.
    logits[2 * pitch + 129] = 7;
    logits[2 * pitch + 1] = 6;
    for (size_t i = 0; i < tokens; ++i) {
        logits[i * pitch + rows - 1] = 10;
        logits[i * pitch + rows] = 100; // Padding must not win.
    }
    DeviceBuffer<float> input(queue, logits.size());
    std::array<Winner, 2 * plane + 1> result;
    DeviceBuffer<Winner> output(queue, result.size());
    queue.copy(logits.data(), input.data(), logits.size());
    for (bool alternatives : {false, true}) {
        result.fill({77, 123});
        queue.copy(result.data(), output.data(), result.size());
        vocabulary_peaks(queue, input.data(), pitch, tokens, start, rows, output.data(), alternatives);
        queue.copy(output.data(), result.data(), result.size()).wait_and_throw();
        for (size_t t = 0; t < tokens; ++t) {
            const int id = t == 0 ? 128 : t == 1 ? 18 : 129;
            if (result[t].id != int(start) + id || result[t].score != 9 - int(t) ||
                result[tokens + t].score != 10 || result[tokens + t].id != int(start + rows - 1))
                throw std::runtime_error("Incorrect SYCL vocabulary peak");
            if (alternatives && (result[plane + t].id != -1 ||
                result[plane + t].score != (t == 0 ? 9 : t == 1 ? 8 : 6) ||
                result[plane + tokens + t].score != -std::numeric_limits<float>::infinity()))
                throw std::runtime_error("Incorrect SYCL vocabulary alternative");
        }
        if (result[alternatives ? 2 * plane : plane].id != 123)
            throw std::runtime_error("SYCL vocabulary peak overrun");
    }
    for (float v : {std::numeric_limits<float>::quiet_NaN(), -std::numeric_limits<float>::infinity()}) {
        logits[5] = v;
        queue.copy(logits.data(), input.data(), logits.size());
        vocabulary_peaks(queue, input.data(), pitch, tokens, start, rows, output.data(), true);
        queue.copy(output.data(), result.data(), result.size()).wait_and_throw();
        if (std::isfinite(result[0].score)) throw std::runtime_error("Hidden non-finite vocabulary score");
    }
    std::cout << "Vocabulary peaks and alternatives PASS\n";
}

void check_prompt_lookup() {
    using tintero::intel::PromptLookup;
    using Block = qwen4::Model::Block;
    std::array<int, 512> prompt;
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = int(i);
    const auto text = std::span(prompt);
    auto require = [](bool ok) {
        if (!ok) throw std::runtime_error("Incorrect prompt lookup proposal");
    };
    auto confirm = [](PromptLookup& lookup, size_t offered, size_t count, int last) {
        Block block;
        block.offered = offered;
        block.count = count;
        block.ids[count - 1] = last;
        lookup.commit(block);
    };
    PromptLookup direct;
    require(direct.propose(text, text.first(7), 16).empty());
    require(direct.propose(text.first(10), text.first(8), 16).empty());
    require(direct.propose(text, text.first(8), 3).empty());
    size_t start = 8;
    for (size_t n : {8, 16, 16, 32, 64, 128}) {
        const auto suffix = direct.propose(text, text.first(start), 256);
        require(suffix.size() == n - 1 && std::equal(suffix.begin(), suffix.end(), text.begin() + start));
        confirm(direct, n - 1, n, prompt[start + n - 1]);
        start += n;
    }
    require(direct.propose(text, text.first(start), 5).size() == 3);
    PromptLookup end;
    require(end.propose(text.first(11), text.first(8), 8).size() == 3);
    confirm(end, 3, 4, 201);

    // One replacement spans a block boundary. Do not apply it before
    // the target confirms the three IDs immediately after the correction.
    prompt[17] = prompt[20] = prompt[10];
    PromptLookup replace;
    require(replace.propose(text, text.first(8), 64).size() == 7);
    confirm(replace, 7, 3, 900);
    std::vector<int> out(prompt.begin(), prompt.begin() + 10);
    out.insert(out.end(), {900, 901, 11, 12, 13});
    require(replace.propose(text, std::span(out).first(13), 64).empty());
    auto suffix = replace.propose(text, out, 64);
    require(suffix.size() == 7 && suffix[3] == 900 && suffix[4] == 901 && suffix.back() == 19);
    out.insert(out.end(), suffix.begin(), suffix.end());
    out.push_back(900);
    confirm(replace, 7, 8, 900);
    suffix = replace.propose(text, out, 64);
    require(suffix.size() == 15 && suffix[0] == 901 && suffix[1] == 21);
    confirm(replace, 15, 1, 21);
    require(prompt[17] == 10 && prompt[20] == 10);

    // A correction at the bonus can reveal a deletion. A rejected
    // deletion must never be attempted again in the same request.
    PromptLookup erase;
    prompt[21] = prompt[15];
    require(erase.propose(text, text.first(8), 64).size() == 7);
    confirm(erase, 7, 8, 16);
    out.assign(prompt.begin(), prompt.begin() + 15);
    out.insert(out.end(), prompt.begin() + 16, prompt.begin() + 19);
    suffix = erase.propose(text, out, 64);
    require(suffix.size() == 7 && suffix[0] == 19 && suffix[2] == 22);
    confirm(erase, 7, 3, 15);
    auto key = text.subspan(11, 8);
    suffix = erase.propose(text, key, 64);
    require(suffix.size() == 7 && suffix[2] == 15);
    PromptLookup fresh;
    suffix = fresh.propose(text, key, 64);
    require(suffix.size() == 7 && suffix[2] == 15);
    // One target block can include another correction before we check
    // for a match again. Require three unchanged IDs after each edit.
    PromptLookup pair;
    prompt[17] = 17;
    prompt[21] = 21;
    prompt[24] = 15;
    require(pair.propose(text, text.first(8), 64).size() == 7);
    confirm(pair, 7, 3, 900);
    out.assign(prompt.begin(), prompt.begin() + 19);
    out[10] = 900;
    out[15] = 902;
    require(pair.propose(text, std::span(out).first(18), 64).empty());
    suffix = pair.propose(text, out, 64);
    require(suffix.size() == 7 && suffix[0] == 19 && suffix[1] == 900 && suffix[5] == 902);
    PromptLookup both;
    require(both.propose(text, text.first(8), 64).size() == 7);
    confirm(both, 7, 3, 900);
    const auto combined = both.propose(text, out, 64);
    require(std::equal(suffix.begin(), suffix.end(), combined.begin(), combined.end()));
    std::cout << "Prompt lookup edits PASS\n";
}

void check_draft_pages(sycl::queue& queue) {
    using namespace tintero::intel;
    constexpr size_t prefix = 24576, chunk = 39945, vocab = 248320;
    const int recent[40] = {-1, 0, 24575, 24576, 24831, 39944, 39945, 40001,
                            40201, 79889, 79890, 248319, 248320, 24576};
    const std::vector<int> expected = {24576, 24816, 39945, 39993, 40201, 79890};
    if (select_draft_pages(recent, prefix, vocab, chunk) != expected)
        throw std::runtime_error("Mismatched SYCL draft page boundaries");
    // Three of ten recent tokens, including a repeat, fit one high range.
    int clustered[10] = {16401, 16401, 32784};
    const auto window = select_draft_pages(clustered, 16384, vocab, chunk);
    if (window.size() != 16384 / draft_page + 1 || window.front() != 16400 || window.back() != 32784)
        throw std::runtime_error("Mismatched SYCL draft vocabulary window");
    clustered[2] = 32785;
    if (select_draft_pages(clustered, 16384, vocab, chunk) != std::vector<int>{16400, 32784})
        throw std::runtime_error("Extended SYCL draft vocabulary for dispersed tokens");
    std::vector<int> many(max_draft_pages + 1);
    for (size_t i = 0; i < many.size(); ++i) many[i] = int((many.size() - i) * draft_page);
    const auto capped = select_draft_pages(many, 0, vocab, chunk);
    if (capped.size() != max_draft_pages || capped.front() != int(draft_page) ||
        capped.back() != int(max_draft_pages * draft_page))
        throw std::runtime_error("Mismatched SYCL draft page limit");
    // Two accepted rows, followed by two rejections. Neither the first
    // row nor the rejected high scores may supply next-step candidates.
    qwen4::Weights::TargetTiles tiles;
    tiles.rows = 4;
    tiles.last = 1;
    for (int i = 0; i < 69; ++i) {
        const int id = i == 0 ? 1 : int(prefix + i * draft_page);
        tiles.best.insert(tiles.best.end(), {{100, 39945}, {i == 0 || i == 68 ? 3.0f : 1.0f, id},
                                             {100, 40201}, {100, 79890}});
    }
    const int seen[] = {int(prefix + 2 * draft_page), int(prefix + 67 * draft_page)};
    std::vector<int> expected_pages;
    for (int i = 1; i <= 63; ++i) expected_pages.push_back(int(prefix + i * draft_page));
    expected_pages.push_back(seen[1]);
    expected_pages.push_back(int(prefix + 68 * draft_page));
    if (select_draft_pages(seen, prefix, vocab, chunk, tiles) != expected_pages)
        throw std::runtime_error("Mismatched accepted SYCL draft pages");
    tiles.last = tiles.rows;
    if (select_draft_pages(seen, prefix, vocab, chunk, tiles) != std::vector<int>{seen[0], seen[1]})
        throw std::runtime_error("Used an unaccepted SYCL target row");
    if (!supports_subgroup32(queue.get_device())) return;

    constexpr size_t width = 2048, rows = 4 * draft_page, stride = width / 256 * 210;
    std::mt19937 rng(308);
    std::vector<uint8_t> data(rows * stride);
    for (size_t i = 0; i < data.size(); i += 210) {
        for (size_t k = 0; k < 209; ++k) data[i + k] = uint8_t(rng());
        data[i + 209] = 0x1b;
    }
    std::vector<float> x(width), full(rows), selected(2 * draft_page);
    for (auto& v : x) v = float(int(rng() % 8192) - 4096) / 4096.0f;
    DeviceBuffer<uint8_t> weights(queue, data.size());
    DeviceBuffer<float> input(queue, width), output(queue, rows);
    DeviceBuffer<const uint8_t*> pages(queue, 2);
    const uint8_t* spans[] = {weights.data() + draft_page * stride, weights.data() + 3 * draft_page * stride};
    queue.copy(data.data(), weights.data(), data.size());
    queue.copy(x.data(), input.data(), width);
    queue.copy(spans, pages.data(), 2);
    project(queue, qwen4::QUANT_Q6_K, width, {weights.data(), weights.size()},
            input, output, rows, {.subgroup32 = true});
    queue.copy(output.data(), full.data(), full.size());
    project_draft_pages(queue, pages.data(), 2, input.data(), output.data());
    queue.copy(output.data(), selected.data(), selected.size()).wait_and_throw();
    for (size_t i = 0; i < selected.size(); ++i) {
        const size_t row = i + (i < draft_page ? 1 : 2) * draft_page;
        if (!std::isfinite(selected[i]) || selected[i] != full[row])
            throw std::runtime_error("Mismatched SYCL draft projection");
    }
    if (supports_bmg_tiles(queue.get_device())) {
        pack_q6_tiles(queue, weights, width);
        project_q6_tiles(queue, width, nullptr, input.data(), output.data(), selected.size(), selected.size(), 1, pages.data());
        std::vector<float> gathered(selected.size());
        queue.copy(output.data(), gathered.data(), gathered.size()).wait_and_throw();
        if (std::memcmp(gathered.data(), selected.data(), gathered.size() * sizeof(float)))
            throw std::runtime_error("Mismatched packed Q6_K draft pages");

        constexpr size_t columns = 16;
        DeviceBuffer<float> batch(queue, width * columns), values(queue, rows * columns + 1);
        std::vector<float> activation(batch.size()), reference(rows * columns), actual(values.size());
        for (auto& v : activation) v = std::uniform_real_distribution<float>(-1, 1)(rng);
        queue.copy(activation.data(), batch.data(), batch.size());
        queue.copy(data.data(), weights.data(), data.size());
        for (size_t t = 0; t < columns; ++t) {
            queue.copy(activation.data() + t * width, input.data(), width);
            project(queue, qwen4::QUANT_Q6_K, width, {weights.data(), weights.size()},
                    input, output, rows, {.subgroup32 = true});
            queue.copy(output.data(), reference.data() + t * rows, rows);
        }
        if (HostVocabulary::supported()) {
            queue.wait_and_throw();
            HostVocabulary host;
            for (size_t n = 1; n <= HostVocabulary::max_batch; ++n) {
                host.project(data, std::span(activation).first(n * width));
                if (std::memcmp(host.scores.data(), reference.data(), n * rows * sizeof(float)))
                    throw std::runtime_error("Mismatched AVX-512 and B50 Q6_K logits");
            }
            std::cout << "Host Q6_K vocabulary PASS\n";
        }
        // Physical tails stay in GGUF order. A shorter draft prefix
        // can also end inside a complete interleaved tile.
        for (size_t cut = 0; cut < 4; ++cut) {
            const size_t physical = rows - cut;
            DeviceBuffer<uint8_t> tile(queue, physical * stride);
            queue.copy(data.data(), tile.data(), tile.size());
            pack_q6_tiles(queue, tile, width);
            for (size_t n : {1, 2, 3, 4, 5, 8, 16}) {
                for (size_t trim = 0; trim < (n == 1 ? 8 : 1); ++trim) {
                    const size_t count = physical - trim;
                    constexpr float guard = -0x1p120f;
                    queue.fill(values.data(), guard, n * count + 1);
                    project_q6_tiles(queue, width, tile.data(), batch.data(), values.data(), count, physical, n);
                    queue.copy(values.data(), actual.data(), n * count + 1).wait_and_throw();
                    if (actual[n * count] != guard) throw std::runtime_error("Packed Q6_K overwrote tail guard");
                    for (size_t t = 0; t < n; ++t)
                        if (std::memcmp(reference.data() + t * rows, actual.data() + t * count, count * sizeof(float)))
                            throw std::runtime_error("Mismatched Q6_K vocabulary projection");
                }
            }
        }
    }
    std::cout << "Q6_K draft pages PASS\n";
}

void check_q6_block(sycl::queue& queue) {
    using namespace tintero::intel;
    if (!supports_bmg_tiles(queue.get_device())) return;
    constexpr size_t width = 4096, rows = 2048, columns = 16;
    constexpr float guard = -0x1p120f;
    std::mt19937 rng(408);
    std::vector<uint8_t> data(rows * width / 256 * 210);
    for (size_t i = 0; i < data.size(); i += 210) {
        for (size_t k = 0; k < 209; ++k) data[i + k] = uint8_t(rng());
        data[i + 209] = 0x1b;
    }
    std::uniform_real_distribution<float> random(-1, 1);
    std::vector<float> x(columns * width), reference(columns * rows), actual(reference.size() + 1);
    for (auto& v : x) v = random(rng);
    DeviceBuffer<uint8_t> weights(queue, data.size());
    DeviceBuffer<float> input(queue, x.size()), single(queue, width), values(queue, actual.size());
    queue.copy(data.data(), weights.data(), data.size());
    queue.copy(x.data(), input.data(), x.size());
    for (size_t t = 0; t < columns; ++t) {
        queue.copy(x.data() + t * width, single.data(), width);
        project(queue, qwen4::QUANT_Q6_K, width, {weights.data(), weights.size()},
                single, {values.data(), rows}, rows, {.subgroup32 = true});
        queue.copy(values.data(), reference.data() + t * rows, rows);
    }
    pack_q6_tiles(queue, weights, width);
    for (size_t n : {1, 2, 3, 4, 5, 8, 16}) {
        queue.fill(values.data(), guard, n * rows + 1);
        project_q6_tiles(queue, width, weights.data(), input.data(), values.data(), rows, rows, n);
        queue.copy(values.data(), actual.data(), n * rows + 1).wait_and_throw();
        if (actual[n * rows] != guard || std::memcmp(reference.data(), actual.data(), n * rows * sizeof(float)))
            throw std::runtime_error("Mismatched Q6_K block projection");
    }
    std::cout << "Q6_K block output PASS\n";
}

void check_bf16_rows(sycl::queue& queue) {
    using namespace tintero::intel;
    if (!supports_bmg_tiles(queue.get_device())) return;
    constexpr size_t width = 2048, rows = 512, limit = 16;
    constexpr float guard = -0x1p120f;
    std::mt19937 rng(2031);
    std::uniform_real_distribution<float> random(-1, 1);
    std::vector<uint16_t> weights(2 * rows * width);
    for (auto& v : weights) v = uint16_t(std::bit_cast<uint32_t>(random(rng)) >> 16);
    std::vector<float> x(limit * width);
    for (auto& v : x) v = random(rng);
    DeviceBuffer<uint8_t> matrices(queue, weights.size() * sizeof(uint16_t));
    DeviceBuffer<float> input(queue, x.size()), single(queue, limit * rows + 1);
    DeviceBuffer<float> first(queue, single.size()), second(queue, single.size()), ref(queue, limit * rows);
    const auto* key = matrices.data();
    const auto* value = key + rows * width * 2;
    std::vector<float> got(single.size()), expected(ref.size());
    queue.memcpy(matrices.data(), weights.data(), matrices.size());
    queue.copy(x.data(), input.data(), x.size());
    for (size_t n : {1, 2, 3, 4, 5, 8, 16}) {
        for (auto* buf : {&single, &first, &second}) queue.fill(buf->data(), guard, n * rows + 1);
        project_bf16_rows(queue, n, input.data(), key, single.data());
        project_bf16_rows(queue, n, input.data(), key, first.data(), value, second.data());
        auto compare = [&](const uint8_t* w, const DeviceBuffer<float>& result) {
            project(queue, qwen4::QUANT_BF16, width, {w, width * rows * 2}, input, ref, rows,
                    {.count = n, .separate_inputs = n > 1, .subgroup32 = true, .tokens = n, .prompt = n > 1});
            queue.copy(ref.data(), expected.data(), n * rows);
            queue.copy(result.data(), got.data(), n * rows + 1).wait_and_throw();
            if (got[n * rows] != guard || std::memcmp(got.data(), expected.data(), n * rows * sizeof(float)))
                throw std::runtime_error("Mismatched BF16 attention projection");
        };
        compare(key, single);
        compare(key, first);
        compare(value, second);
    }
    std::cout << "BF16 attention rows PASS\n";
}

void check_q4_experts(sycl::queue& queue) {
    using namespace tintero::intel;
    if (!supports_bmg_tiles(queue.get_device())) return;
    std::mt19937 rng(3099);
    constexpr size_t active = Routes::max_active;
    constexpr float guard = -0x1p120f;
    for (size_t width : {512, 2048}) {
        const size_t rows = width == 512 ? 2048 : 512, bytes = rows * width / 256 * 144;
        Routes plan{.ids = {2, 0, 1, 2, 0, 2, 1, 0}, .count = active,
                    .separate_inputs = width == 512, .subgroup32 = true};
        std::vector<uint8_t> data(3 * bytes);
        for (size_t j = 0; j < data.size(); j += 144) {
            for (size_t k = 0; k < 144; ++k) data[j + k] = uint8_t(rng());
            data[j + 1] = 0x18;
            data[j + 3] = 0x21;
        }
        std::uniform_real_distribution<float> random(-1, 1);
        std::vector<float> x(width * (plan.separate_inputs ? active : 1)), expected(rows * active);
        std::vector<float> actual(expected.size() + 1);
        for (auto& v : x) v = random(rng);
        DeviceBuffer<uint8_t> w(queue, data.size());
        DeviceBuffer<float> in(queue, x.size()), single(queue, width), out(queue, actual.size());
        queue.copy(data.data(), w.data(), data.size());
        queue.copy(x.data(), in.data(), x.size());
        for (size_t i = 0; i < active; ++i) {
            queue.copy(x.data() + (plan.separate_inputs ? width * i : 0), single.data(), width);
            project(queue, qwen4::QUANT_Q4_K, width, {w.data() + bytes * plan.ids[i], bytes},
                    single, {out.data(), rows}, rows, {.subgroup32 = true});
            queue.copy(out.data(), expected.data() + i * rows, rows);
        }
        queue.fill(out.data(), guard, out.size());
        project(queue, qwen4::QUANT_Q4_K, width, {w.data(), w.size()}, in, out, rows, plan);
        queue.copy(out.data(), actual.data(), actual.size()).wait_and_throw();
        if (actual.back() != guard || std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)))
            throw std::runtime_error("Mismatched routed Q4_K projection");
    }
    std::cout << "Q4_K expert pairs PASS\n";
}

void check_iq_swiglu(sycl::queue& queue) {
    using namespace tintero::intel;
    if (!supports_subgroup32(queue.get_device()) ||
        queue.get_device().get_info<sycl::info::device::max_work_group_size>() < 256) return;
    constexpr size_t width = 2048, rows = 512, count = rows * Routes::max_active;
    Routes routes{.ids = {1, 2, 1, 0, 0, 2, 0, 1}, .count = Routes::max_active,
                  .subgroup32 = true, .interleaved_iq = true};
    std::mt19937 rng(914);
    DeviceBuffer<float> x(queue, width), gate(queue, count), up(queue, count), fused(queue, count);
    std::vector<float> input(width), expected(count), actual(count);
    for (auto& v : input) v = std::uniform_real_distribution<float>(-1, 1)(rng);
    queue.copy(input.data(), x.data(), width).wait_and_throw();
    for (auto type : {qwen4::QUANT_IQ2_XXS, qwen4::QUANT_IQ2_XS, qwen4::QUANT_IQ3_XXS,
                      qwen4::QUANT_IQ2_S, qwen4::QUANT_IQ3_S}) {
        int elems, bytes;
        if (!strata::block_geometry(type, elems, bytes)) throw std::logic_error("Unknown IQ format");
        const size_t size = 3 * rows * (width / elems) * bytes;
        DeviceBuffer<uint8_t> wg(queue, size), wu(queue, size);
        auto prepare = [&](auto& weights, auto& output) {
            std::vector<uint8_t> raw(size);
            for (auto& v : raw) v = uint8_t(rng());
            for (size_t j = 0; j < size; j += bytes) raw[j + 1] = 13 + rng() % 9;
            queue.copy(raw.data(), weights.data(), size).wait_and_throw();
            interleave_iq(queue, weights, width, type);
            project(queue, type, width, {weights.data(), size}, x, output, rows, routes);
        };
        prepare(wg, gate);
        prepare(wu, up);
        auto* g = gate.data();
        const auto* u = up.data();
        queue.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
            const size_t i = id[0];
            g[i] = (g[i] / (1.0f + sycl::exp(-g[i]))) * u[i];
        });
        expert_swiglu(queue, type, wg.data(), wu.data(), x.data(), fused.data(),
                      std::span(routes.ids).first<Routes::max_active>());
        queue.copy(g, expected.data(), count);
        queue.copy(fused.data(), actual.data(), count).wait_and_throw();
        if (actual != expected) throw std::runtime_error("Mismatched IQ SwiGLU type " + std::to_string(type));

        // Slots repeat within and across inputs. Groups longer than
        // four split into multiple jobs and may end with a partial job.
        constexpr size_t limit = qwen4::Weights::draft_batch;
        DeviceBuffer<float> batch_x(queue, limit * width), ref(queue, limit * count);
        DeviceBuffer<float> first(queue, limit * count), second(queue, limit * count);
        DeviceBuffer<ExpertGroup> device(queue, limit * Routes::max_active);
        std::vector<float> batch(limit * width), reference(limit * count), paired(limit * count);
        for (auto& v : batch) v = std::uniform_real_distribution<float>(-1, 1)(rng);
        queue.copy(batch.data(), batch_x.data(), batch.size());
        for (size_t n = 2; n <= limit; ++n) {
            Routes plan{.count = n * Routes::max_active, .subgroup32 = true, .tokens = n, .interleaved_iq = true};
            for (size_t i = 0; i < plan.count; ++i) plan.ids[i] = int(i % 3);
            ExpertGroups groups;
            groups.upload(queue, plan, device);
            expert_gate_up(queue, type, wg.data(), wu.data(), batch_x.data(), first.data(), second.data(),
                           plan.grouped);
            auto compare = [&](const auto& weights, const auto& result) {
                project(queue, type, width, {weights.data(), size}, batch_x, ref, rows, plan);
                queue.copy(ref.data(), reference.data(), n * count);
                queue.copy(result.data(), paired.data(), n * count).wait_and_throw();
                if (std::memcmp(reference.data(), paired.data(), n * count * sizeof(float)))
                    throw std::runtime_error("Mismatched paired IQ projection type " + std::to_string(type));
            };
            compare(wg, first);
            compare(wu, second);
        }
    }
    std::cout << "IQ expert SwiGLU PASS\n";
}

void check_q8_mixer(sycl::queue& queue) {
    using namespace tintero::intel;
    if (!supports_subgroup32(queue.get_device()) ||
        queue.get_device().get_info<sycl::info::device::max_work_group_size>() < 256) return;
    constexpr size_t width = 2048, channels = 4 * width, rank = 256;
    DeviceBuffer<uint8_t> down(queue, channels * (rank + 4) / 32 * 34), up(queue, rank * channels / 32 * 34);
    DeviceBuffer<float> x(queue, channels), low(queue, rank + 4), gates(queue, channels);
    DeviceBuffer<float> ref(queue, rank + 4 + width), fused(queue, ref.size());
    std::mt19937 rng(956);
    auto fill = [&](auto& dst) {
        std::vector<uint8_t> bytes(dst.size());
        for (size_t i = 0; i < bytes.size(); i += 34) {
            bytes[i] = uint8_t(rng());
            bytes[i + 1] = 24 + rng() % 9;
            for (size_t j = 2; j < 34; ++j) bytes[i + j] = uint8_t(rng());
        }
        queue.copy(bytes.data(), dst.data(), bytes.size()).wait_and_throw();
    };
    fill(down);
    fill(up);
    std::vector<float> input(channels), expected(ref.size()), actual(ref.size());
    for (auto& v : input) v = std::uniform_real_distribution<float>(-1, 1)(rng);
    queue.copy(input.data(), x.data(), channels);
    project(queue, qwen4::QUANT_Q8_0, channels, {down.data(), down.size()}, x, low, rank + 4,
            {.subgroup32 = true});
    auto* a = low.data();
    auto* result = ref.data();
    queue.parallel_for(sycl::range<1>(rank + 4), [=](sycl::id<1> id) {
        const float v = a[id[0]] * 0.25f;
        const float s = 1.0f / (1.0f + sycl::exp(-v));
        result[id[0]] = id[0] < rank ? v * s : 2.0f * s;
    });
    project(queue, qwen4::QUANT_Q8_0, rank, {up.data(), up.size()}, ref, gates, channels,
            {.subgroup32 = true});
    const auto* src = x.data();
    const auto* g = gates.data();
    queue.parallel_for(sycl::range<1>(width), [=](sycl::id<1> id) {
        float sum = 0;
        for (size_t i = id[0]; i < channels; i += width)
            sum += src[i] * (1.0f / (1.0f + sycl::exp(-g[i])));
        result[rank + 4 + id[0]] = sum * 0.25f;
    });
    mix_q8(queue, down.data(), up.data(), x.data(), fused.data(), fused.data() + rank, fused.data() + rank + 4);
    queue.copy(ref.data(), expected.data(), expected.size());
    queue.copy(fused.data(), actual.data(), actual.size()).wait_and_throw();
    for (size_t i = 0; i < actual.size(); ++i) {
        if (expected[i] != actual[i]) throw std::runtime_error("Mismatched Q8 mixer at " + std::to_string(i));
    }
    if (supports_bmg_tiles(queue.get_device())) {
        DeviceBuffer<uint8_t> wd(queue, down.size()), wu(queue, up.size());
        pack_q8_mixer(queue, down, wd, channels);
        pack_q8_mixer(queue, up, wu, rank);
        queue.fill(fused.data(), 0.0f, fused.size());
        mix_q8(queue, wd.data(), wu.data(), x.data(), fused.data(), fused.data() + rank,
               fused.data() + rank + 4, true);
        queue.copy(fused.data(), actual.data(), actual.size()).wait_and_throw();
        if (std::memcmp(expected.data(), actual.data(), actual.size() * sizeof(float)))
            throw std::runtime_error("Mismatched interleaved Q8 mixer");
        // Exercise both the cold single-token fallback and every prompt
        // width. Compare all raw dots before sigmoid or stream reduction.
        auto verify = [&](const auto& raw, const auto& packed, size_t cols, size_t rows, bool shared = false) {
            constexpr size_t limit = qwen4::Weights::prompt_batch;
            DeviceBuffer<float> in(queue, limit * cols), dots(queue, limit * rows);
            std::vector<float> inputs(in.size()), original(dots.size()), tiled(dots.size());
            for (float& v : inputs) v = std::uniform_real_distribution<float>(-1, 1)(rng);
            queue.copy(inputs.data(), in.data(), in.size());
            for (size_t n = 1; n <= limit; ++n) {
                if (n != 1 && !qwen4::Weights::is_prompt_batch(n)) continue;
                Routes routes{.count = n, .separate_inputs = n > 1, .subgroup32 = true,
                              .tokens = n, .prompt = n > 1};
                project(queue, qwen4::QUANT_Q8_0, cols, {raw.data(), raw.size()}, in, dots, rows, routes);
                queue.copy(dots.data(), original.data(), n * rows);
                queue.fill(dots.data(), 0.0f, n * rows);
                routes.packed_q8 = !shared;
                routes.shared_q8 = shared;
                project(queue, qwen4::QUANT_Q8_0, cols, {packed.data(), packed.size()}, in, dots, rows, routes);
                queue.copy(dots.data(), tiled.data(), n * rows).wait_and_throw();
                if (std::memcmp(original.data(), tiled.data(), n * rows * sizeof(float)))
                    throw std::runtime_error("Packed Q8 projection mismatch for " +
                                             std::to_string(cols) + " inputs and batch " + std::to_string(n));
                if (cols == channels && n >= 2 && n <= 5) {
                    // Activation and factors occupy separate contiguous regions.
                    auto* raw_dots = dots.data();
                    auto* values = fused.data();
                    queue.parallel_for(sycl::range<1>(n * rows), [=](sycl::id<1> id) {
                        const size_t t = id[0] / rows, r = id[0] % rows;
                        const float v = raw_dots[id[0]] * 0.25f;
                        const float sig = 1.0f / (1.0f + sycl::exp(-v));
                        if (r < rank) values[t * rank + r] = v * sig;
                        else values[n * rank + t * 4 + r - rank] = 2.0f * sig;
                    });
                    queue.copy(values, original.data(), n * rows);
                    queue.fill(values, 0.0f, n * rows);
                    mix_q8_down(queue, packed.data(), in.data(), values, values + n * rank, n);
                    queue.copy(values, tiled.data(), n * rows).wait_and_throw();
                    if (std::memcmp(original.data(), tiled.data(), n * rows * sizeof(float)))
                        throw std::runtime_error("Mismatched batched Q8 mixer factors");
                } else if (cols == rank && n >= 2 && n <= qwen4::Weights::draft_batch) {
                    // Compare against a separately materialized wide gate.
                    DeviceBuffer<float> streams(queue, n * rows), result(queue, n * width);
                    std::vector<float> state(n * rows);
                    for (auto& v : state) v = std::uniform_real_distribution<float>(-1, 1)(rng);
                    queue.copy(state.data(), streams.data(), state.size());
                    const auto* raw_dots = dots.data();
                    const auto* residual = streams.data();
                    auto* values = result.data();
                    queue.parallel_for(sycl::range<1>(n * width), [=](sycl::id<1> id) {
                        const size_t base = id[0] / width * rows + id[0] % width;
                        float sum = 0;
                        for (size_t j = 0; j < rows; j += width) {
                            const float gate = 1.0f / (1.0f + sycl::exp(-raw_dots[base + j]));
                            sum = sycl::fma(residual[base + j], gate, sum);
                        }
                        values[id[0]] = sum * 0.25f;
                    });
                    queue.copy(values, original.data(), result.size());
                    queue.fill(values, 0.0f, result.size());
                    mix_q8_up(queue, packed.data(), in.data(), residual, values, n);
                    queue.copy(values, tiled.data(), result.size()).wait_and_throw();
                    if (std::memcmp(original.data(), tiled.data(), result.size() * sizeof(float)))
                        throw std::runtime_error("Mismatched batched Q8 mixer output");
                }
            }
        };
        verify(down, wd, channels, rank + 4);
        verify(up, wu, rank, channels);
        // A shared expert interleaves four consecutive blocks of one row.
        // Compare both directions at every width, including prompt chunks.
        constexpr size_t hidden = 512, size = width * hidden / 32 * 34;
        DeviceBuffer<uint8_t> gate(queue, size), other(queue, size), wg(queue, size), wo(queue, size);
        fill(gate);
        fill(other);
        pack_q8_shared(queue, gate, wg, width);
        pack_q8_shared(queue, other, wo, hidden);
        verify(gate, wg, width, hidden, true);
        verify(other, wo, hidden, width, true);
        pack_q8_shared(queue, other, wo, width);
        DeviceBuffer<float> inputs(queue, width * 5), first(queue, hidden * 5), second(queue, first.size());
        std::vector<float> batch(inputs.size());
        for (auto& v : batch) v = std::uniform_real_distribution<float>(-1, 1)(rng);
        queue.copy(batch.data(), inputs.data(), batch.size());
        expected.resize(first.size());
        actual.resize(first.size());
        for (size_t n : {1, 2, 3, 4, 5}) {
            Routes raw{.count = n, .separate_inputs = n > 1, .subgroup32 = true,
                       .tokens = n, .prompt = n > 1};
            project(queue, qwen4::QUANT_Q8_0, width, {gate.data(), size}, inputs, first, hidden, raw);
            project(queue, qwen4::QUANT_Q8_0, width, {other.data(), size}, inputs, second, hidden, raw);
            auto* g = first.data();
            auto* u = second.data();
            queue.parallel_for(sycl::range<1>(n * hidden), [=](sycl::id<1> id) {
                const float v = g[id];
                g[id] = (v / (1.0f + sycl::exp(-v))) * u[id];
            });
            queue.copy(g, expected.data(), n * hidden);
            shared_swiglu_q8(queue, wg.data(), wo.data(), inputs.data(), u, n);
            queue.copy(u, actual.data(), n * hidden).wait_and_throw();
            if (std::memcmp(expected.data(), actual.data(), n * hidden * sizeof(float)))
                throw std::runtime_error("Mismatched packed shared SwiGLU batch " + std::to_string(n));
        }
    }
    std::cout << "Q8 mixer PASS\n";
}

void check_recurrence(sycl::queue& queue) {
    using namespace tintero::intel;
    using State = qwen4::SyclDeltaState;
    if (!supports_subgroup32(queue.get_device()) ||
        queue.get_device().get_info<sycl::info::device::max_work_group_size>() < State::dim) return;
    constexpr size_t heads = 4, keys = 2, width = heads * State::dim;
    constexpr size_t channels = 2 * keys * State::dim + width;
    constexpr size_t stride = channels + width, cells = width * State::dim;
    // Prime the ring once, cross chunk boundaries, then resume one-token decode.
    constexpr size_t tokens = 1 + 3 * 128 + 64 + 32 + 16 + 8 + 4 + 1;
    std::mt19937 rng(934);
    std::uniform_real_distribution<float> random(-1, 1);
    std::vector<float> params(4 * channels + 2 * heads + State::dim);
    std::vector<float> raw(tokens * stride), controls(tokens * 2 * heads);
    for (auto* values : {&params, &raw, &controls})
        for (auto& v : *values) v = random(rng);
    for (size_t h = 0; h < heads; ++h)
        params[4 * channels + heads + h] = -std::abs(params[4 * channels + heads + h]);
    auto run = [&](bool batched, bool verify = false) {
        State state(queue, cells, channels, params);
        State::Buffer x(queue, raw.size()), b(queue, controls.size()), y(queue, tokens * width);
        State::Buffer scratch(queue, 128 * channels);
        queue.copy(raw.data(), x.data(), raw.size());
        queue.copy(controls.data(), b.data(), controls.size());
        size_t pos = 0;
        if (verify) {
            // Start at a nonzero ring position. Alternate short and long
            // verifications, then resume normal decode and prompt kernels.
            state.step(queue, keys, heads, 1e-6f, x.data(), b.data(), y.data());
            pos = 1;
            constexpr size_t cases[][2] = {
                {2, 1}, {2, 2}, {3, 1}, {3, 2}, {3, 3}, {4, 1}, {4, 3}, {4, 2}, {4, 4},
                {5, 1}, {5, 2}, {5, 3}, {5, 4}, {5, 5}, {8, 1}, {8, 8},
                {16, 2}, {16, 4}, {16, 16}, {32, 2}, {32, 17}, {32, 32},
                {64, 1}, {64, 63}, {64, 64}, {128, 1}, {128, 127}, {128, 128}
            };
            for (auto [batch, keep] : cases) {
                // Restore controls overwritten by rejected proposals.
                queue.copy(controls.data() + pos * 2 * heads, b.data() + pos * 2 * heads, batch * 2 * heads);
                state.prefill<true>(queue, keys, heads, 1e-6f, batch, x.data() + pos * stride,
                                    b.data() + pos * 2 * heads, scratch.data(), y.data() + pos * width);
                state.select_prefix(keep);
                pos += keep;
                // Resume direct decode immediately after each possible
                // rejection in a five-row verification. Reload the one
                // control row that the rejected suffix overwrote.
                if (batch == 5 && keep < batch) {
                    queue.copy(controls.data() + pos * 2 * heads, b.data() + pos * 2 * heads, 2 * heads);
                    state.step(queue, keys, heads, 1e-6f, x.data() + pos * stride,
                               b.data() + pos * 2 * heads, y.data() + pos * width);
                    ++pos;
                }
            }
            state.step(queue, keys, heads, 1e-6f, x.data() + pos * stride,
                       b.data() + pos * 2 * heads, y.data() + pos * width);
            ++pos;
        }
        // Finish the verification run with a four-row prompt batch.
        const auto chunks = verify ? std::array{0, 0, 0, 0, 0, 0, 0, 0, 0, 4}
                                   : std::array{1, 128, 128, 128, 64, 32, 16, 8, 4, 1};
        for (size_t chunk : chunks) {
            if (batched && chunk > 1) {
                state.prefill(queue, keys, heads, 1e-6f, chunk, x.data() + pos * stride,
                              b.data() + pos * 2 * heads, scratch.data(), y.data() + pos * width);
                pos += chunk;
            } else {
                for (size_t i = 0; i < chunk; ++i, ++pos)
                    state.step(queue, keys, heads, 1e-6f, x.data() + pos * stride,
                               b.data() + pos * 2 * heads, y.data() + pos * width);
            }
        }
        if (pos != tokens) throw std::logic_error("Invalid recurrence test length");
        std::vector<float> result(y.size() + cells + 4 * channels);
        queue.copy(y.data(), result.data(), y.size());
        queue.copy(state.memory.data(), result.data() + y.size(), cells);
        for (size_t i = 0; i < 4; ++i)
            queue.copy(state.taps + (state.slot + i) % 4 * channels,
                       result.data() + y.size() + cells + i * channels, channels);
        queue.wait_and_throw();
        return result;
    };
    const auto reference = run(false);
    if (reference != run(true)) throw std::runtime_error("Mismatched SYCL prompt recurrence");
    if (reference != run(true, true)) throw std::runtime_error("Mismatched SYCL verification prefix");
    std::cout << "Batched recurrence PASS\n";
}

void check_half_scales(sycl::queue& queue) {
    constexpr size_t count = 1u << 16;
    tintero::intel::DeviceBuffer<float> buffer(queue, count);
    auto* out = buffer.data();
    queue.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) {
        out[i[0]] = qwen4::iq_lowbit::half_bits_to_float(uint16_t(i[0]));
    }).wait_and_throw();
    std::vector<float> actual(count);
    queue.copy(out, actual.data(), count).wait_and_throw();
    for (size_t i = 0; i < count; ++i) {
        const float ref = qwen4::iq_lowbit::half_bits_to_float(uint16_t(i));
        if (std::isnan(ref) && std::isnan(actual[i])) continue;
        if (std::bit_cast<uint32_t>(actual[i]) != std::bit_cast<uint32_t>(ref))
            throw std::runtime_error("Binary16 conversion mismatch at " + std::to_string(i));
    }
    std::cout << "Binary16 scales 65536 PASS\n";
}

float half_value(const uint8_t* p) {
    return static_cast<float>(std::bit_cast<sycl::half>(uint16_t(p[0] | p[1] << 8)));
}

// Scalar host reference. Expand the eight scale/min pairs before reading the nibbles.
double reference(uint32_t type, const uint8_t* p, const std::vector<float>& x) {
    double sum = 0;
    if (type == qwen4::QUANT_Q8_0) {
        for (size_t i = 0; i < x.size(); i += 32, p += 34)
            for (int j = 0; j < 32; ++j)
                sum += double(half_value(p)) * int8_t(p[2+j]) * x[i+j];
        return sum;
    }
    if (type != qwen4::QUANT_Q4_K) {
        qwen4::dispatch(type, [&](auto format) {
            for (size_t i = 0; i < x.size(); ++i)
                sum += double(qwen4::unpack<decltype(format)::value>(p, int(i))) * x[i];
        });
        return sum;
    }
    for (size_t i = 0; i < x.size(); i += 256, p += 144) {
        double d[8], m[8];
        for (int j = 0; j < 4; ++j) {
            d[j] = half_value(p) * (p[4+j] % 64);
            m[j] = half_value(p+2) * (p[8+j] % 64);
            d[j+4] = half_value(p) * (p[12+j] % 16 + 16 * (p[4+j] / 64));
            m[j+4] = half_value(p+2) * (p[12+j] / 16 + 16 * (p[8+j] / 64));
        }
        for (int j = 0; j < 128; ++j) {
            const int g = 2 * (j / 32);
            const size_t k = i + g * 32 + j % 32;
            sum += (d[g] * (p[16+j] % 16) - m[g]) * x[k];
            sum += (d[g+1] * (p[16+j] / 16) - m[g+1]) * x[k+32];
        }
    }
    return sum;
}

void check(sycl::queue& queue, uint32_t type, size_t width, size_t rows,
           const uint8_t* data, size_t stride) {
    std::vector<float> x(width);
    for (size_t i = 0; i < width; ++i) x[i] = std::sin(float(i+1) * 0.37f);
    using tintero::intel::DeviceBuffer;
    DeviceBuffer<uint8_t> weights(queue, rows * stride);
    DeviceBuffer<float> input(queue, width), result(queue, rows);
    queue.memcpy(weights.data(), data, rows * stride).wait_and_throw();
    queue.memcpy(input.data(), x.data(), width * sizeof(float)).wait_and_throw();
    tintero::intel::project(queue, type, width, {weights.data(), weights.size()}, input, result, rows,
                            {.subgroup32 = tintero::intel::supports_subgroup32(queue.get_device())}).wait_and_throw();
    std::vector<float> actual(rows);
    queue.memcpy(actual.data(), result.data(), rows * sizeof(float)).wait_and_throw();
    if (tintero::intel::supports_subgroup32(queue.get_device()) &&
        queue.get_device().has(sycl::aspect::usm_host_allocations)) {
        using Allocator = sycl::usm_allocator<float, sycl::usm::alloc::host>;
        std::vector<float, Allocator> host(rows, Allocator(queue));
        tintero::intel::project(queue, type, width, {weights.data(), weights.size()}, input,
                                host, rows, {.subgroup32 = true}).wait_and_throw();
        if (std::memcmp(host.data(), actual.data(), rows * sizeof(float)))
            throw std::runtime_error("Host USM projection differs from device result");
    }
    if (tintero::intel::supports_subgroup32(queue.get_device()) &&
        queue.get_device().get_info<sycl::info::device::max_work_group_size>() >= 256) {
        // Every column has a different input. Check against independent
        // projections, including the wide mixers and partial final strides.
        constexpr size_t n = qwen4::Weights::prompt_batch;
        DeviceBuffer<float> batch_input(queue, n * width), batch_result(queue, n * rows);
        std::vector<float> inputs(n * width), outputs(n * rows), single(rows);
        for (size_t i = 0; i < inputs.size(); ++i) inputs[i] = std::sin(float(i + 1) * 0.37f);
        queue.copy(inputs.data(), batch_input.data(), inputs.size()).wait_and_throw();
        for (size_t t = 0; t < n; ++t) {
            queue.copy(inputs.data() + t * width, input.data(), width).wait_and_throw();
            tintero::intel::project(queue, type, width, {weights.data(), weights.size()},
                                    input, result, rows, {.subgroup32 = true}).wait_and_throw();
            queue.copy(result.data(), outputs.data() + t * rows, rows).wait_and_throw();
        }
        std::optional<DeviceBuffer<uint8_t>> tiled;
        if (rows % 4 == 0 && (type == qwen4::QUANT_IQ4_XS || type == qwen4::QUANT_Q4_K ||
                              type == qwen4::QUANT_Q5_K)) {
            tiled.emplace(queue, weights.size());
            queue.copy(weights.data(), tiled->data(), tiled->size()).wait_and_throw();
            tintero::intel::pack_dense(queue, *tiled, type);
            tintero::intel::project(queue, type, width, {tiled->data(), tiled->size()}, input, result, rows,
                                    {.subgroup32 = true, .packed_dense = true}).wait_and_throw();
            queue.copy(result.data(), single.data(), rows).wait_and_throw();
            if (std::memcmp(single.data(), outputs.data() + (n - 1) * rows, rows * sizeof(float)))
                throw std::runtime_error("Packed dense decode differs from GGUF projection");
        }
        for (size_t batch = 2; batch <= n; ++batch) {
            if (!qwen4::Weights::is_prompt_batch(batch)) continue;
            tintero::intel::project(queue, type, width, {weights.data(), weights.size()},
                                    batch_input, batch_result, rows,
                                    {.count = batch, .separate_inputs = true, .subgroup32 = true,
                                     .tokens = batch, .prompt = true}).wait_and_throw();
            std::vector<float> batched(batch * rows);
            queue.copy(batch_result.data(), batched.data(), batched.size()).wait_and_throw();
            if (type == qwen4::QUANT_Q6_K && width == 2048 && batch <= qwen4::Weights::draft_batch &&
                tintero::intel::supports_bmg_tiles(queue.get_device())) {
                // Check every possible four-row tail against single-input
                // projections, including a guard after the last result.
                for (size_t trim = 0; trim < 4 && trim < rows; ++trim) {
                    const size_t count = rows - trim;
                    constexpr float guard = -0x1p120f;
                    queue.fill(batch_result.data(), guard, batch * count + 1);
                    tintero::intel::project(queue, type, width, {weights.data(), count * stride},
                                            batch_input, batch_result, count,
                                            {.count = batch, .separate_inputs = true, .subgroup32 = true,
                                             .tokens = batch, .prompt = true});
                    std::vector<float> values(batch * count + 1);
                    queue.copy(batch_result.data(), values.data(), values.size()).wait_and_throw();
                    if (values.back() != guard) throw std::runtime_error("Q6_K projection overwrote tail guard");
                    for (size_t t = 0; t < batch; ++t)
                        if (std::memcmp(values.data() + t * count, outputs.data() + t * rows, count * sizeof(float)))
                            throw std::runtime_error("Q6_K vocabulary tail differs from single projection");
                }
            }
            if (tiled) {
                std::vector<float> packed(batched.size());
                queue.fill(batch_result.data(), 0.0f, packed.size()).wait_and_throw();
                tintero::intel::project(queue, type, width, {tiled->data(), tiled->size()},
                                        batch_input, batch_result, rows,
                                        {.count = batch, .separate_inputs = true, .subgroup32 = true,
                                         .tokens = batch, .prompt = true, .packed_dense = true}).wait_and_throw();
                queue.copy(batch_result.data(), packed.data(), packed.size()).wait_and_throw();
                if (std::memcmp(packed.data(), batched.data(), packed.size() * sizeof(float)))
                    throw std::runtime_error("Packed dense prompt differs from GGUF projection");
            }
            for (size_t i = 0; i < batched.size(); ++i) {
                if (!std::isfinite(batched[i]) || std::abs(batched[i] - outputs[i]) > 1e-5f * (1 + std::abs(outputs[i])))
                    throw std::runtime_error("Prompt projection mismatch at token " + std::to_string(i / rows));
            }
        }
        if ((type == qwen4::QUANT_IQ3_XXS || qwen4::iq_lowbit::is_type(type)) && rows >= 8) {
            // Nonconsecutive experts, all group sizes and repeated full groups.
            // Test gate/up (two routes share each input) and down (distinct inputs).
            using namespace tintero::intel;
            constexpr size_t count = 44;
            const size_t height = rows / 8;
            const std::span<const uint8_t> matrices(weights.data(), height * 8 * stride);
            const auto tile = iq_tile_rows(type);
            const bool interleave = tile && height % tile == 0 && (width == 512 || width == 2048);
            std::optional<DeviceBuffer<uint8_t>> packed;
            if (interleave) {
                packed.emplace(queue, matrices.size());
                queue.copy(matrices.data(), packed->data(), matrices.size()).wait_and_throw();
                interleave_iq(queue, *packed, width, type);
            }
            auto check_packed = [&](Routes current, const auto& input, auto& result, const auto& reference) {
                if (!packed) return;
                current.interleaved_iq = true;
                std::vector<float> actual(current.count * height);
                queue.fill(result.data(), 0.0f, result.size()).wait_and_throw();
                project(queue, type, width, {packed->data(), packed->size()}, input, result, height, current)
                    .wait_and_throw();
                queue.copy(result.data(), actual.data(), actual.size()).wait_and_throw();
                if (std::memcmp(reference.data(), actual.data(), actual.size() * sizeof(float)))
                    throw std::runtime_error("Interleaved IQ result differs from GGUF projection");
            };
            DeviceBuffer<float> xs(queue, count * width), ys(queue, count * height);
            inputs.resize(count * width);
            for (size_t i = 0; i < inputs.size(); ++i) inputs[i] = std::sin(float(i + 1) * 0.37f);
            queue.copy(inputs.data(), xs.data(), inputs.size()).wait_and_throw();
            Routes routes;
            routes.count = count;
            size_t k = 0;
            for (int i = 0; i < 8; ++i)
                for (int id = i; id < 8; ++id) routes.ids[k++] = id;
            while (k < count) routes.ids[k++] = 7;
            routes.subgroup32 = true;
            routes.tokens = count / 2;
            ExpertGroups groups;
            DeviceBuffer<ExpertGroup> table(queue, Routes::capacity);
            groups.upload(queue, routes, table);
            for (bool separate : {false, true}) {
                auto compare = [&](Routes& current) {
                    current.separate_inputs = separate;
                    project(queue, type, width, matrices, xs, ys, height, current).wait_and_throw();
                    queue.copy(ys.data(), outputs.data(), ys.size()).wait_and_throw();
                    check_packed(current, xs, ys, outputs);
                    for (size_t slot = 0; slot < current.count; ++slot) {
                        const size_t index = separate ? slot : slot / (current.count / current.tokens);
                        queue.copy(inputs.data() + index * width, input.data(), width).wait_and_throw();
                        project(queue, type, width, matrices, input, result, height,
                                {.ids = {current.ids[slot]}, .subgroup32 = true}).wait_and_throw();
                        queue.copy(result.data(), single.data(), height).wait_and_throw();
                        for (size_t r = 0; r < height; ++r)
                            if (outputs[slot * height + r] != single[r])
                                throw std::runtime_error("IQ expert mismatch at slot " + std::to_string(slot));
                    }
                };
                compare(routes);
                // Include duplicates so a fifth slot for one expert
                // starts a fresh group even in a four-token batch.
                Routes short_batch{.ids = {2, 2, 2, 5, 2, 7, 2, 2}, .count = 8,
                                   .subgroup32 = true, .tokens = 4};
                ExpertGroups small_groups;
                DeviceBuffer<ExpertGroup> short_table(queue, short_batch.count);
                small_groups.upload(queue, short_batch, short_table);
                compare(short_batch);
                // One token, all eight routes, with a different expert order.
                Routes decode{.ids = {7, 0, 3, 5, 1, 6, 2, 4}, .count = 8, .subgroup32 = true};
                compare(decode);
                if (packed) {
                    Routes one{.ids = {5}, .subgroup32 = true};
                    compare(one);
                }
            }
            // Compare all 2,048 route slots, including indices above 255, to
            // the generic projection split across several submissions.
            if (width <= 2048) {
                Routes full{.count = Routes::capacity, .subgroup32 = true, .tokens = n};
                for (size_t i = 0; i < full.count; ++i) full.ids[i] = int((i + i / 8) % 8);
                std::vector<float> generic(full.count * height), grouped(generic.size());
                DeviceBuffer<float> all(queue, generic.size());
                project(queue, type, width, matrices, batch_input, all, height, full).wait_and_throw();
                queue.copy(all.data(), generic.data(), generic.size()).wait_and_throw();
                check_packed(full, batch_input, all, generic);
                queue.fill(all.data(), 0.0f, all.size()).wait_and_throw();
                groups.upload(queue, full, table);
                project(queue, type, width, matrices, batch_input, all, height, full).wait_and_throw();
                queue.copy(all.data(), grouped.data(), grouped.size()).wait_and_throw();
                check_packed(full, batch_input, all, grouped);
                if (generic != grouped) throw std::runtime_error("Mismatched full IQ routing table");
            }
        }
    }
    double max_error = 0;
    for (size_t r = 0; r < rows; ++r) {
        const double expected = reference(type, data + r * stride, x);
        const double error = std::abs(actual[r] - expected);
        if (!std::isfinite(error) || error > 1e-4 * (1 + std::abs(expected)))
            throw std::runtime_error("Projection mismatch at row " + std::to_string(r) +
                ": got " + std::to_string(actual[r]) + ", expected " + std::to_string(expected));
        max_error = std::max(max_error, error);
    }
    std::cout << strata::ggml_type_name(type) << " " << rows << "x" << width
              << " max_abs_error=" << max_error << " PASS\n";
}

void fixture(sycl::queue& queue, uint32_t type, size_t rows = 37, size_t blocks = 3) {
    int elems, bytes;
    if (!strata::block_geometry(type, elems, bytes)) throw std::logic_error("Unknown block");
    std::vector<uint8_t> data(rows * blocks * bytes);
    for (size_t i = 0; i < data.size(); ++i) data[i] = uint8_t(i * 83 + i / 13);
    for (size_t b = 0; b < rows * blocks; ++b) {
        auto* p = data.data() + b * bytes;
        if (type == qwen4::QUANT_F32 || type == qwen4::QUANT_BF16) {
            const float v = std::cos(float(b + 1) * 0.13f) * 0.125f;
            if (type == qwen4::QUANT_F32) std::memcpy(p, &v, sizeof(v));
            else {
                const auto bits = uint16_t(std::bit_cast<uint32_t>(v) >> 16);
                std::memcpy(p, &bits, sizeof(bits));
            }
            continue;
        }
        p[0] = 17;
        p[1] = b % 3 == 0 ? 0x00 : (b % 3 == 1 ? 0x9c : 0x1b);
        if (type == qwen4::QUANT_Q6_K) {
            p[208] = p[0];
            p[209] = p[1];
        }
        if (type == qwen4::QUANT_Q4_K || type == qwen4::QUANT_Q5_K) {
            p[2] = 51;
            p[3] = 0x24;
        }
    }
    check(queue, type, blocks * elems, rows, data.data(), blocks * bytes);
}

void check_routes(sycl::queue& queue) {
    using namespace tintero::intel;
    // Two rows per matrix, one column. Route in a different order than storage.
    const float matrices[] = {1, 2, 3, 4, 5, 6};
    const float x[] = {2, 3};
    DeviceBuffer<uint8_t> weights(queue, sizeof(matrices));
    DeviceBuffer<float> input(queue, 2), output(queue, 4);
    queue.memcpy(weights.data(), matrices, sizeof(matrices)).wait_and_throw();
    queue.memcpy(input.data(), x, sizeof(x)).wait_and_throw();
    Routes routes{{2, 0}, 2};
    routes.subgroup32 = supports_subgroup32(queue.get_device());
    auto run = [&] {
        project(queue, qwen4::QUANT_F32, 1, {weights.data(), weights.size()},
                input, output, 2, routes).wait_and_throw();
        std::array<float, 4> result;
        queue.memcpy(result.data(), output.data(), sizeof(result)).wait_and_throw();
        return result;
    };
    if (run() != std::array<float, 4>{10, 12, 2, 4})
        throw std::runtime_error("Incorrect broadcast expert input");
    routes.separate_inputs = true;
    if (run() != std::array<float, 4>{10, 12, 3, 6})
        throw std::runtime_error("Incorrect per-expert input");
    // A single route uses the dense kernel on a 32-wide GPU. Select
    // a nonzero matrix and leave the previous second output untouched.
    routes.count = 1;
    routes.ids[0] = 1;
    if (run() != std::array<float, 4>{6, 8, 3, 6})
        throw std::runtime_error("Incorrect single expert offset or output extent");
    if (routes.subgroup32) {
        DeviceBuffer<float> batch(queue, 8);
        Routes grouped{{2, 0, 1, 2}, 4, false, true, 2};
        project(queue, qwen4::QUANT_F32, 1, {weights.data(), weights.size()},
                input, batch, 2, grouped).wait_and_throw();
        std::array<float, 8> result;
        queue.copy(batch.data(), result.data(), result.size()).wait_and_throw();
        if (result != std::array<float, 8>{10, 12, 2, 4, 9, 12, 15, 18})
            throw std::runtime_error("Incorrect grouped expert inputs");
    }
    routes.count = 2;
    routes.ids[1] = 3;
    try {
        run();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Out-of-range expert accepted");
}

void check_file(sycl::queue& queue, const char* path, const char* name) {
    strata::GgufFile file(path);
    const auto* t = file.find(name);
    if (!t || t->shape.size() != 2 || !t->shape[0] || !t->shape[1])
        throw std::invalid_argument("Expected a named 2D tensor");
    int elems, bytes;
    if (!strata::block_geometry(t->type, elems, bytes) || t->shape[0] % elems ||
        t->shape[0] > (1u << 20))
        throw std::invalid_argument("Invalid or oversized projection width");
    const size_t stride = t->shape[0] / elems * bytes;
    const auto available = file.file_size() - file.data_start();
    if (t->offset > available || t->shape[1] > (available - t->offset) / stride)
        throw std::invalid_argument("Tensor extends past end of GGUF");
    check(queue, t->type, t->shape[0], std::min<uint64_t>(64, t->shape[1]), file.tensor_data(*t), stride);
}

} // namespace

int main(int argc, char** argv) try {
    const bool cpu = argc > 1 && std::string_view(argv[1]) == "--cpu";
    const int first = cpu ? 2 : 1;
    if (argc != first && argc != first + 2)
        throw std::invalid_argument("Usage: tintero-sycl-check [--cpu] [model.gguf tensor_name]");
    auto queue = tintero::intel::make_queue(cpu);
    const auto device = queue.get_device();
    std::cout << (cpu ? "CPU " : "Intel GPU ") << device.get_info<sycl::info::device::name>()
              << " memory_bytes=" << device.get_info<sycl::info::device::global_mem_size>() << '\n';
    if (argc == first) {
        check_host_peaks();
        check_router_words();
        check_mixture(queue);
        check_compact_router(queue);
        check_pool_scores();
        check_recurrence(queue);
        check_q8_mixer(queue);
        check_vocabulary_peaks(queue);
        check_prompt_lookup();
        check_draft_pages(queue);
        check_q6_block(queue);
        check_bf16_rows(queue);
        check_q4_experts(queue);
        check_iq_swiglu(queue);
        check_half_scales(queue);
        check_routes(queue);
        fixture(queue, qwen4::QUANT_Q8_0);
        fixture(queue, qwen4::QUANT_Q8_0, 36);
        fixture(queue, qwen4::QUANT_Q8_0, 36, 8);
        fixture(queue, qwen4::QUANT_Q8_0, 37, 8);
        // Shared-expert row pairs and the odd-height fallback.
        fixture(queue, qwen4::QUANT_Q8_0, 36, 16);
        fixture(queue, qwen4::QUANT_Q8_0, 37, 16);
        // Wide mixer tiles, an incomplete four-row group and a partial stride.
        fixture(queue, qwen4::QUANT_Q8_0, 260, 256);
        fixture(queue, qwen4::QUANT_Q8_0, 258, 256);
        fixture(queue, qwen4::QUANT_Q8_0, 12, 129);
        fixture(queue, qwen4::QUANT_Q8_0, 13, 129);
        fixture(queue, qwen4::QUANT_F32, 256, 2048);
        fixture(queue, qwen4::QUANT_BF16, 64, 2048);
        // Above 256 rows the BF16 projection uses a single subgroup per row.
        fixture(queue, qwen4::QUANT_BF16, 257, 2048);
        fixture(queue, qwen4::QUANT_Q4_K);
        // Exercise four-row prompt tiles as well as the odd-height fallback.
        fixture(queue, qwen4::QUANT_Q4_K, 36);
        fixture(queue, qwen4::QUANT_Q5_K, 36);
        fixture(queue, qwen4::QUANT_IQ4_XS, 36);
        // Full IQ4_XS work groups and a height that tiles only for a single input.
        fixture(queue, qwen4::QUANT_IQ4_XS, 64, 8);
        fixture(queue, qwen4::QUANT_IQ4_XS, 96, 7);
        // An even height outside the four-row tile selects paired K rows
        // and the single-row IQ4_XS fallback.
        fixture(queue, qwen4::QUANT_Q4_K, 34, 8);
        fixture(queue, qwen4::QUANT_Q5_K, 34, 8);
        fixture(queue, qwen4::QUANT_IQ4_XS, 34, 8);
        fixture(queue, qwen4::QUANT_Q6_K);
        fixture(queue, qwen4::QUANT_Q6_K, 36);
        fixture(queue, qwen4::QUANT_Q6_K, 37, 8);
        fixture(queue, qwen4::QUANT_IQ3_XXS);
    } else {
        check_file(queue, argv[first], argv[first+1]);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "SYCL check failed: " << e.what() << '\n';
    return 1;
}
