// NemoChonk prompt reuse against a fake device. Its state depends on every token read, its rows on
// the state that wrote them, and its logits on all of both, so a wrong restore changes the answer.
#include "../src/nemochonk/prefix_cache.hpp"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>

using namespace nemo;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(std::string(#x) + " (line " + std::to_string(__LINE__) + ")"); } while (false)

namespace {
constexpr int turn = PrefixCache::turn_token;
constexpr size_t layers = 8, words = 4;

uint64_t mix(uint64_t h, uint64_t v) {
    h = (h ^ v) * 0x9e3779b97f4a7c15ull;
    return h ^ (h >> 29);
}

struct Device {
    size_t context, state_size;
    std::vector<uint64_t> rows;    // [layer][token][word], contiguous per layer as in the engine
    uint64_t state = 1, checkpoint = 0;
    size_t pos = 0, saved = SIZE_MAX, read = 0, copied = 0;
    int fail_reads = -1;
    uint64_t rounding = 0, decode_rounding = 0;    // decode can round unlike a prompt read

    Device(size_t ctx, size_t bytes) : context(ctx), state_size(bytes), rows(layers * ctx * words) {}
    size_t state_bytes() const { return state_size; }
    size_t row_layers() const { return layers; }
    size_t row_bytes() const { return layers * words * sizeof(uint64_t); }
    void reset() { state = 1; pos = 0; saved = SIZE_MAX; }
    void save_prefix() { checkpoint = state; saved = pos; }
    void restore_prefix() { CHECK(saved != SIZE_MAX); state = checkpoint; pos = saved; }
    void read_state(std::span<uint8_t> dst, bool from_checkpoint) const {
        CHECK(dst.size() == state_size && (!from_checkpoint || saved != SIZE_MAX));
        std::memcpy(dst.data(), from_checkpoint ? &checkpoint : &state, sizeof state);
    }
    void write_state(std::span<const uint8_t> src, size_t position) {
        CHECK(src.size() == state_size);
        std::memcpy(&state, src.data(), sizeof state);
        pos = position;
    }
    void read_rows(size_t from, size_t to, uint8_t* dst) {
        CHECK(from <= to && to <= context);
        if (fail_reads >= 0 && !fail_reads--) throw std::runtime_error("copy failed");
        const size_t bytes = (to - from) * words * 8;
        for (size_t l = 0; l < layers; ++l) std::memcpy(dst + l * bytes, &rows[(l * context + from) * words], bytes);
        copied += to - from;
    }
    void write_rows(size_t from, size_t to, const uint8_t* src) {
        CHECK(from <= to && to <= context);
        const size_t bytes = (to - from) * words * 8;
        for (size_t l = 0; l < layers; ++l) std::memcpy(&rows[(l * context + from) * words], src + l * bytes, bytes);
        copied += to - from;
    }
    std::vector<float> forward(std::span<const int> tokens) {
        for (int t : tokens) {
            CHECK(pos < context);
            state = mix(state, uint64_t(t) + 7 + rounding);
            for (size_t l = 0; l < layers; ++l)
                for (size_t w = 0; w < words; ++w) rows[(l * context + pos) * words + w] = mix(state, l * words + w);
            ++pos;
            ++read;
        }
        return split(state);
    }
    // Depends on every row in use as well. Compared at the end of each prompt and answer.
    std::vector<float> digest() const {
        uint64_t h = state;
        for (size_t l = 0; l < layers; ++l)
            for (size_t i = 0; i < pos * words; ++i) h = mix(h, rows[l * context * words + i]);
        return split(h);
    }
    static std::vector<float> split(uint64_t h) {
        return {float(h & 0xffff), float(h >> 16 & 0xffff), float(h >> 32 & 0xffff), float(h >> 48)};
    }
};

struct Result {
    size_t reused;
    std::vector<int> answer;
};

// The engine's request loop. stop_after ends the prompt early, as STOP does.
Result request(Device& device, PrefixCache& cache, const std::vector<int>& prompt, int generate, size_t batch,
               size_t stop_after = SIZE_MAX) {
    const size_t reused = cache.begin(device, prompt);
    CHECK(device.pos == reused && reused <= prompt.size());
    size_t pos = reused;
    std::vector<float> logits;
    if (pos == prompt.size()) logits = cache.logits();
    while (pos < prompt.size()) {
        if (pos >= stop_after) return {reused, {}};
        const size_t n = cache.next(prompt.size());
        CHECK(n && n <= batch && pos + n <= prompt.size());
        const auto ids = std::span<const int>(prompt).subspan(pos, n);
        logits = device.forward(ids);
        cache.advance(device, ids, prompt);
        pos += n;
    }
    cache.finish(device, logits);
    Device cold(device.context, device.state_size);
    CHECK(cold.forward(prompt) == logits && cold.digest() == device.digest());
    std::vector<int> answer;
    for (int i = 0; i < generate; ++i) {
        if (i) {
            device.rounding = cold.rounding = device.decode_rounding;
            logits = device.forward(std::span(answer).last(1));
            cache.decoded(answer.back());
            CHECK(cold.forward(std::span(answer).last(1)) == logits);
            device.rounding = 0;
        }
        answer.push_back(100 + int(logits[0]) % 1000);
    }
    CHECK(cold.digest() == device.digest() && cache.tree().consistent());
    return {reused, answer};
}

std::vector<int> text(size_t n, int seed) {
    std::mt19937 rng(seed);
    std::vector<int> v(n);
    for (int& t : v) t = 100 + int(rng() % 50000);
    return v;
}

std::vector<int> join(std::initializer_list<std::vector<int>> parts) {
    std::vector<int> v;
    for (const auto& p : parts) v.insert(v.end(), p.begin(), p.end());
    return v;
}

constexpr size_t state_bytes = 32768;
constexpr size_t MiB = 1 << 20;

void legacy() {
    Device d(4096, state_bytes);
    PrefixCache cache({}, 64);
    const auto a = text(150, 1);
    const auto r = request(d, cache, a, 5, 64);
    CHECK(r.reused == 0 && !cache.enabled());
    const auto b = join({a, r.answer, text(30, 2)});
    CHECK(request(d, cache, b, 3, 64).reused == 150);              // not the answer
    CHECK(request(d, cache, b, 3, 64).reused == b.size());         // exact repeat
    CHECK(request(d, cache, a, 3, 64).reused == 0);                // a shorter prompt starts over
    CHECK(cache.bytes() == 0 && d.copied == 0);
}

void turns() {
    Device d(8192, state_bytes);
    PrefixCache cache({MiB, true}, 64);
    const auto a = text(150, 1);
    const auto r = request(d, cache, a, 40, 64);
    const auto b = join({a, r.answer, text(30, 2)});
    CHECK(request(d, cache, b, 3, 64).reused == 189);              // the last token was never read
    CHECK(cache.source() == PrefixCache::Source::Live);
    // Resuming inside a chunk adds no step when there is nothing to save on the way.
    CHECK(cache.begin(d, join({b, text(64, 3)})) == b.size() && cache.next(b.size() + 64) == 64);
    PrefixCache quiet({MiB, false}, 64);
    Device e(8192, state_bytes);
    request(e, quiet, a, 40, 64);
    CHECK(request(e, quiet, b, 3, 64).reused == 150);
    CHECK(quiet.source() == PrefixCache::Source::Prompt);
}

void edits_and_stop() {
    Device d(8192, state_bytes);
    PrefixCache cache({MiB, true, 1024}, 64);
    const auto system = text(700, 1), history = text(1300, 2);
    const auto a = join({system, {turn}, history, {turn}, text(90, 3)});
    request(d, cache, a, 5, 64);
    const size_t last = system.size() + 1 + history.size();
    const auto edited = join({system, {turn}, history, {turn}, text(120, 4)});
    CHECK(request(d, cache, edited, 5, 64).reused == last / 64 * 64);
    CHECK(cache.source() == PrefixCache::Source::Mark);
    // A new conversation with the same system prompt.
    const auto other = join({system, {turn}, text(2000, 5)});
    CHECK(request(d, cache, other, 5, 64).reused == 640);
    // The turn after a generated answer, edited. Its state is not on a whole chunk.
    const auto answer = request(d, cache, other, 100, 64).answer;
    const auto follow = [&](int seed) { return join({other, answer, {turn}, text(200, seed)}); };
    CHECK(request(d, cache, follow(7), 5, 64).reused == other.size() + 99);
    CHECK(cache.source() == PrefixCache::Source::Live);
    CHECK(request(d, cache, follow(8), 5, 64).reused == other.size() + 99);
    CHECK(cache.source() == PrefixCache::Source::Mark);
    // Long versions of that turn. Each displaces the previous one, but not the state before them.
    for (int seed = 9; seed < 12; ++seed)
        CHECK(request(d, cache, join({other, answer, {turn}, text(900, seed)}), 5, 64).reused == other.size() + 99);
    // The end of the system prompt is not on a block of the tree. It outlives an edit too.
    Device e(8192, state_bytes);
    PrefixCache small({MiB, true, 1024}, 64);
    const auto head = text(400, 20);
    const auto chat = [&](int seed) { return join({head, {turn}, text(900, seed)}); };
    request(e, small, chat(21), 5, 64);
    for (int seed = 22; seed < 25; ++seed) CHECK(request(e, small, chat(seed), 5, 64).reused == 384);
    // STOP while reading keeps what was read.
    const auto longer = join({system, {turn}, text(3000, 6)});
    request(d, cache, longer, 5, 64, 1920);
    CHECK(request(d, cache, longer, 5, 64).reused == 1920);
    CHECK(cache.source() == PrefixCache::Source::Live);
}

void conversations() {
    Device d(8192, state_bytes);
    PrefixCache cache({8 * MiB, true}, 64);
    const auto system = text(1000, 1);
    std::vector<std::vector<int>> chats;
    for (int i = 0; i < 4; ++i) chats.push_back(join({system, {turn}, text(1500, 10 + i)}));
    std::vector<std::vector<int>> answers(4);
    for (int i = 0; i < 4; ++i) answers[i] = request(d, cache, chats[i], 100, 64).answer;
    const size_t once = cache.bytes();
    for (int round = 0; round < 3; ++round)
        for (int i = 0; i < 4; ++i) {
            const size_t before = chats[i].size();
            chats[i] = join({chats[i], answers[i], {turn}, text(50, 100 * round + i)});
            const auto r = request(d, cache, chats[i], 100, 64);
            CHECK(r.reused == before + 99);                        // the end of its own answer
            CHECK(cache.source() == PrefixCache::Source::Store);
            answers[i] = r.answer;
        }
    // The shared system prompt is stored once: three parked chats hold well under three full copies.
    CHECK(once < 3 * 2500 * (d.row_bytes() + sizeof(int)) + 16 * (state_bytes + 16));
}

void failed_copy() {
    Device d(8192, state_bytes);
    PrefixCache cache({8 * MiB, true}, 64);
    const auto a = join({text(100, 1), {turn}, text(1500, 2)}), b = join({text(90, 3), {turn}, text(1500, 4)});
    request(d, cache, a, 5, 64);
    d.fail_reads = 2;
    bool threw = false;
    try { request(d, cache, b, 5, 64); } catch (const std::runtime_error&) { threw = true; }
    d.fail_reads = -1;
    CHECK(threw && cache.tree().consistent() && cache.tree().bytes() == 0);
    cache.invalidate();
    CHECK(request(d, cache, a, 5, 64).reused == 0);
    request(d, cache, b, 5, 64);
    CHECK(request(d, cache, a, 5, 64).reused == a.size());
}

// Without `turns` nothing a prompt resumes from may come from decode, rows included.
void regenerated_answer() {
    Device d(8192, state_bytes);
    PrefixCache cache({8 * MiB, false}, 64);
    auto prefill = [&](const std::vector<int>& prompt) {
        const size_t reused = cache.begin(d, prompt);
        for (size_t pos = reused; pos < prompt.size();) {
            const auto ids = std::span<const int>(prompt).subspan(pos, cache.next(prompt.size()));
            d.forward(ids);
            cache.advance(d, ids, prompt);
            pos += ids.size();
        }
        cache.finish(d, {1});
        Device cold(8192, state_bytes);
        cold.forward(prompt);
        CHECK(cold.digest() == d.digest());
        return reused;
    };
    const auto a = join({text(100, 1), {turn}, text(200, 2)}), answer = text(700, 3);
    auto decode = [&] {
        d.rounding = 1;
        for (int token : answer) {
            d.forward({&token, 1});
            cache.decoded(token);
        }
        d.rounding = 0;
    };
    const auto follow = join({a, answer, {turn}, text(300, 4)});
    prefill(a);
    decode();
    CHECK(prefill(follow) == a.size());
    prefill(text(1500, 5));
    prefill(a);
    decode();
    CHECK(prefill(follow) == follow.size() && cache.source() == PrefixCache::Source::Store);
}

// An insertion can evict the last child of the node it extends and then still not fit, because
// the conversation being restored is pinned. That node must not stay behind without a state.
void abandoned_insert() {
    constexpr size_t block = 64, row = 64;
    auto state = [] { auto s = std::make_shared<Snapshot>(); s->state.resize(1024); return s; };
    const auto read = [](size_t, size_t, uint8_t*) {};
    const auto head = text(2 * block, 1);
    const auto a = join({head, text(2 * block, 2)}), b = join({head, text(4 * block, 3)}), c = text(4 * block, 4);
    const size_t token = row + sizeof(int);
    PrefixTree tree((a.size() + c.size() + block) * token + 2 * 1024, block);
    CHECK(tree.insert(a, {{a.size(), state(), 1}}, row, 0, read) == a.size());
    CHECK(tree.insert(c, {{c.size(), state(), 1}}, row, 0, read) == c.size());
    {
        PrefixTree::Pin pin(tree.find(join({c, {1}})).node);
        CHECK(tree.insert(b, {{b.size(), state(), 1}}, row, 0, read) == 0);
    }
    CHECK(tree.consistent() && tree.bytes() == c.size() * token + 1024);
    // The same when copying the rows fails.
    CHECK(tree.insert(a, {{a.size(), state(), 1}}, row, 0, read) == a.size());
    bool threw = false;
    try {
        tree.insert(b, {{b.size(), state(), 1}}, row, 2 * block * token,
                    [](size_t, size_t, uint8_t*) { throw std::bad_alloc(); });
    } catch (const std::bad_alloc&) { threw = true; }
    CHECK(threw && tree.consistent() && tree.bytes() == 0);
}

// Random conversations that grow, fork, get edited, stopped and repeated, under budgets from
// nothing to ample. Every request checks its logits against a cold read.
size_t fuzz(unsigned seed, size_t budget, bool live, size_t batch) {
    std::mt19937 rng(seed);
    Device d(6000, state_bytes);
    d.decode_rounding = !live;
    PrefixCache cache({budget, live, 512}, batch);
    const auto system = text(200 + rng() % 600, int(seed));
    std::vector<std::vector<int>> chats;
    size_t asked = 0;
    for (int step = 0; step < 60; ++step) {
        if (chats.size() < 2 || rng() % 8 == 0)
            chats.push_back(join({rng() % 4 ? system : text(300, int(rng())), {turn}, text(1 + rng() % 900, int(rng()))}));
        auto& chat = chats[rng() % chats.size()];
        const auto kind = rng() % 10;
        if (kind == 0) chat.resize(1 + rng() % chat.size());                               // truncated
        else if (kind == 1) chat[rng() % chat.size()] = 77;                                // edited anywhere
        else if (kind == 2) chats.push_back(join({chat, {turn}, text(200, int(rng()))}));  // forked
        auto& prompt = kind == 2 ? chats.back() : chat;
        if (prompt.size() > 5000) prompt = text(400, int(rng()));
        const size_t stop = rng() % 7 ? SIZE_MAX : rng() % prompt.size();
        const auto r = request(d, cache, prompt, int(rng() % 150), batch, stop);
        CHECK(cache.bytes() <= budget);
        asked += prompt.size();
        if (rng() % 3) prompt = join({prompt, r.answer, {turn}, text(1 + rng() % 200, int(rng()))});
        if (rng() % 25 == 0) cache.invalidate();
    }
    return asked - std::min(asked, d.read);
}

void archive() {
#if defined(__linux__)
    namespace fs = std::filesystem;
    std::string dir = (fs::temp_directory_path() / "nemochonk-prefix-XXXXXX").string();
    CHECK(mkdtemp(dir.data()));
    setenv("TINTERO_PREFIX_PERSIST_DIR", dir.c_str(), 1);
    setenv("TINTERO_PREFIX_PERSIST_MIB", "64", 1);
    setenv("TINTERO_PREFIX_PERSIST_STEP", "256", 1);
    const std::string model = dir + "-model";
    std::ofstream(model) << "weights";
    const auto a = join({text(300, 1), {turn}, text(1500, 2)});
    std::vector<int> next;
    for (int start = 0; start < 3; ++start) {    // each round is a new process
        tintero::PrefixArchive disk;
        disk.open({model}, "test", 8192, state_bytes, true);
        CHECK(disk);
        Device d(8192, state_bytes);
        PrefixCache cache({start == 1 ? 0 : MiB, start != 1}, 64, &disk);
        const auto& prompt = start ? next : a;
        const auto r = request(d, cache, prompt, 5, 64);
        CHECK(r.reused == (start ? (prompt.size() - 1) / 64 * 64 : 0));    // the last whole chunk
        CHECK(start == 0 || cache.source() == PrefixCache::Source::Disk);
        const size_t before = prompt.size();
        next = join({prompt, r.answer, {turn}, text(700, 30 + start)});
        CHECK(request(d, cache, next, 5, 64).reused >= before);
        disk.wait();
    }
    fs::remove_all(dir);
    fs::remove(model);
#endif
}
} // namespace

int main() {
    try {
        legacy();
        turns();
        edits_and_stop();
        conversations();
        failed_copy();
        abandoned_insert();
        regenerated_answer();
        size_t saved[3]{};
        for (unsigned seed = 0; seed < 40; ++seed) {
            const size_t batch = seed % 3 == 0 ? 1 + seed : seed % 3 == 1 ? 64 : 512;
            const size_t budgets[] = {0, 300000, 8 * MiB};
            for (int i = 0; i < 3; ++i) saved[i] += fuzz(seed, budgets[i], seed % 2, batch);
        }
        std::cout << "tokens reused: checkpoint only " << saved[0] << ", 0.3 MB " << saved[1] << ", 8 MB " << saved[2] << "\n";
        CHECK(saved[0] < saved[1] && saved[1] < saved[2]);
        archive();
        std::cout << "NemoChonk prefix tests passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
