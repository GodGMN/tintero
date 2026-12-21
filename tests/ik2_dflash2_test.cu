#include "ik2_draft_sampling.hpp"
#include "ik2_kernels.cuh"
#include <random>
#include "ik2_dflash2_kernels.cuh"
#include "ik2_draft_weights.hpp"
#include "ik2_kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <numeric>

namespace df = ik2::draft::df2;

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

static void gpu(cudaError_t err) { check(err == cudaSuccess, cudaGetErrorString(err)); }

template <class T> static T* upload(const std::vector<T>& v) {
    T* ptr;
    gpu(cudaMalloc(&ptr, v.size() * sizeof(T)));
    gpu(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return ptr;
}

template <class T> static std::vector<T> read(T* ptr, size_t count) {
    std::vector<T> result(count);
    gpu(cudaMemcpy(result.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    return result;
}

static void weights_test() {
    using namespace ik2::draft;
    namespace fs = std::filesystem;
    auto dir = fs::temp_directory_path() / ("ik2-weights-" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    check(fs::create_directory(dir), "temporary directory");
    auto path = dir / "model.safetensors";
    std::string name = "candidate_selector.hidden_projection.weight";
    std::string header = "{\"" + name + "\":{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[0,4]}}";
    uint64_t size = header.size();
    std::vector<uint16_t> expected{0x3f80, 0xbf80};
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&size), sizeof(size));
        out << header;
        out.write(reinterpret_cast<const char*>(expected.data()), 4);
    }
    for (auto& source : {path, dir}) {
        auto f = st_open(source.string());
        check(st_bf16(f, name, {2, 1}) == expected, "tensor data differs");
    }
    fs::resize_file(path, fs::file_size(path) - 1);
    bool rejected = false;
    try { st_open(path.string()); } catch (const std::runtime_error&) { rejected = true; }
    fs::remove_all(dir);
    check(rejected, "accepted truncated weights");
}

static void conv_test() {
    constexpr int w = df::width;
    std::vector<uint16_t> base(4 * w);
    for (int j = 0; j < 4; ++j)
        std::fill_n(base.begin() + j*w, w, uint16_t(0x3f80 + j * 128)); // 1, 2, 4, 8
    auto db = upload(base);
    for (int block : {8, 12, 16}) {
        for (int active : {1, 2}) {
            const int rows = active * block;
            std::vector<float> x(rows * w), dynamic(rows * df::dyn_width);
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < w; ++c) x[r*w+c] = (r + c % 3) % 7;
                for (int j = 0; j < df::dyn_width; ++j) dynamic[r*df::dyn_width+j] = (r + j) % 5;
            }
            auto dx = upload(x), dy = upload(x), dd = upload(dynamic);
            for (int side = 0; side < 2; ++side) {
                df::conv<<<dim3(w / 256, rows), 256>>>(dx, dd, db, side, block, dy);
                auto y = read(dy, x.size());
                for (int r = 0; r < rows; ++r) for (int c = 0; c < w; ++c) {
                    int j = r * df::dyn_width + side * 2 * df::groups + c / 16;
                    float want = ((1 << (2 * side)) + dynamic[j]) * x[r*w+c];
                    if (r % block) want += ((2 << (2 * side)) + dynamic[j+df::groups]) * x[(r-1)*w+c];
                    check(y[r*w+c] == want, "two-tap convolution differs");
                }
            }
            gpu(cudaFree(dx)); gpu(cudaFree(dy)); gpu(cudaFree(dd));
        }
    }
    gpu(cudaFree(db));
}

static void rejection_test() {
    using namespace ik2::draft;
    // Token 0 has excess draft mass. Token 1 is absent from the draft,
    // token 2 is absent from the target, and token 3 has equal mass.
    DraftMass q{};
    for (int i = 0; i < kCandidates; ++i) q.ids[i] = i;
    q.probabilities[0] = .5;
    q.probabilities[2] = q.probabilities[3] = .25;
    const std::vector<std::pair<int, double>> target{{0,.25}, {1,.5}, {3,.25}};
    std::mt19937_64 rng(1024);
    int counts[4]{}, accepted = 0;
    constexpr int draws = 100000;
    for (int i = 0; i < draws; ++i) {
        double u = std::uniform_real_distribution<double>(0,1)(rng);
        int candidate = u < .5 ? 0 : (u < .75 ? 2 : 3);
        auto p = target;
        int result = verify_draft(p, candidate, q, rng);
        check(result != 2, "emitted a token outside target support");
        ++counts[result];
        accepted += result == candidate;
    }
    for (auto [id, prob] : target)
        check(std::abs(double(counts[id])/draws-prob) < .008, "incorrect rejection-sampled distribution");
    check(std::abs(double(accepted)/draws-.5) < .008, "incorrect draft acceptance probability");
}

static void selector_test() {
    const int stride = df::codebook_rows, rows = 2;
    std::vector<float> base(rows * stride, 10000);
    for (int r = 0; r < rows; ++r) {
        auto first = base.begin() + r*stride;
        std::fill_n(first, df::vocab, -2);
        for (int i = 0; i < 32; ++i) first[(7919*i) % df::vocab] = 4;
        first[11] = 100; first[12] = 35;
    }
    auto logits = upload(base);
    auto parts = upload(std::vector<int>(rows * df::parts * df::top));
    auto ids = upload(std::vector<int>(rows * df::top));
    df::radix_parts<<<dim3(df::parts, rows), 256>>>(logits, stride, parts);
    df::merge_parts<<<rows, 128>>>(logits, stride, parts, ids);
    auto selected = read(ids, rows * df::top);
    std::vector<int> order(df::vocab);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return base[a] > base[b]; });
    for (int r = 0; r < rows; ++r)
        check(std::equal(order.begin(), order.begin()+df::top, selected.begin()+r*df::top), "top-16 differs");

    std::vector<uint16_t> pred(13 * df::rank), succ((*std::max_element(selected.begin(), selected.end())+1) * df::rank);
    std::vector<float> hidden(rows * df::rank, 1);
    pred[0] = 0x3f80;       // anchor 0: -40 for candidate 11. Post-correction cap selects 11 (60 > 35).
    pred[11*df::rank] = 0x4000;  // predecessor 11: -80, so row two selects 12.
    succ[11*df::rank] = 0xc220;
    auto dp = upload(pred), ds = upload(succ);
    auto dh = upload(hidden);
    auto tokens = upload(std::vector<int>(3));
    df::walk<<<1, 512>>>(logits, stride, ids, dh, dp, ds, rows, tokens);
    check(read(tokens, 3) == std::vector<int>({0,11,12}), "selector walk differs");
    using ik2::draft::Draws;
    using ik2::draft::DraftMass;
    Draws draws{1.0, {0.999, 0.0}};
    auto* dd = upload(std::vector<Draws>{draws});
    auto* dm = upload(std::vector<DraftMass>(rows));
    df::walk<true><<<1, 512>>>(logits, stride, ids, dh, dp, ds, rows, tokens, dd, dm);
    const auto path = read(tokens, 3);
    const auto mass = read(dm, rows);
    check(path == std::vector<int>({0,12,11}), "sampled selector ignored its draw or predecessor");
    for (int r = 0; r < rows; ++r) {
        double weights[df::top], total = 0;
        for (int i = 0; i < df::top; ++i) {
            const int id = selected[r*df::top+i];
            check(mass[r].ids[i] == id, "sampled support differs");
            double corrected = base[r*stride+id] + (r == 0 && id == 11 ? -40 : 0);
            weights[i] = std::exp(30*std::tanh(corrected/30));
            total += weights[i];
        }
        for (int i = 0; i < df::top; ++i)
            check(std::abs(mass[r].probabilities[i]-weights[i]/total) < 1e-6, "incorrect conditional draft mass");
    }
    gpu(cudaFree(dd)); gpu(cudaFree(dm));
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    gpu(cudaStreamCreate(&stream));
    gpu(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    df::radix_parts<<<dim3(df::parts, rows), 256, 0, stream>>>(logits, stride, parts);
    df::merge_parts<<<rows, 128, 0, stream>>>(logits, stride, parts, ids);
    df::walk<<<1, 512, 0, stream>>>(logits, stride, ids, dh, dp, ds, rows, tokens);
    gpu(cudaStreamEndCapture(stream, &graph));
    gpu(cudaGraphInstantiate(&exec, graph, 0));
    for (int anchor : {0, 11}) {
        gpu(cudaMemcpy(tokens, &anchor, sizeof(anchor), cudaMemcpyHostToDevice));
        gpu(cudaGraphLaunch(exec, stream));
        gpu(cudaStreamSynchronize(stream));
        const auto want = anchor == 0 ? std::vector<int>{0, 11, 12} : std::vector<int>{11, 12, 11};
        check(read(tokens, 3) == want, "selector graph replay differs");
    }
    gpu(cudaGraphExecDestroy(exec));
    gpu(cudaGraphDestroy(graph));
    gpu(cudaStreamDestroy(stream));
    gpu(cudaFree(logits)); gpu(cudaFree(parts)); gpu(cudaFree(ids));
    gpu(cudaFree(dp)); gpu(cudaFree(ds)); gpu(cudaFree(dh)); gpu(cudaFree(tokens));

    // Also verify a full 16-token window (15 proposals) for greedy and probabilistic walk.
    {
        constexpr int wide_rows = ik2::draft::kDFlash2BlockMax - 1;
        std::vector<float> wbase(wide_rows * stride, -2.f);
        for (int r = 0; r < wide_rows; ++r) {
            auto first = wbase.begin() + r * stride;
            for (int i = 0; i < 32; ++i) first[(7919 * i + r) % df::vocab] = 4.f;
            first[11] = 100.f;
            first[12] = 35.f;
        }
        auto wlogits = upload(wbase);
        auto wparts = upload(std::vector<int>(wide_rows * df::parts * df::top));
        auto wids = upload(std::vector<int>(wide_rows * df::top));
        df::radix_parts<<<dim3(df::parts, wide_rows), 256>>>(wlogits, stride, wparts);
        df::merge_parts<<<wide_rows, 128>>>(wlogits, stride, wparts, wids);
        auto wselected = read(wids, wide_rows * df::top);
        std::vector<uint16_t> wpred(13 * df::rank), wsucc((*std::max_element(wselected.begin(), wselected.end()) + 1) * df::rank);
        std::vector<float> whidden(wide_rows * df::rank, 1.f);
        wpred[0] = 0x3f80;              // anchor 0 -> 11
        wpred[11 * df::rank] = 0x4000;  // 11 -> 12
        wpred[12 * df::rank] = 0x3f80;  // 12 -> 11
        wsucc[11 * df::rank] = 0xc220;  // -40 * pred
        auto wdp = upload(wpred), wds = upload(wsucc);
        auto wdh = upload(whidden);
        auto wtokens = upload(std::vector<int>(wide_rows + 1, 0));
        df::walk<<<1, 512>>>(wlogits, stride, wids, wdh, wdp, wds, wide_rows, wtokens);
        std::vector<int> want_greedy(wide_rows + 1);
        want_greedy[0] = 0;
        for (int r = 0; r < wide_rows; ++r) want_greedy[r + 1] = (r % 2 == 0) ? 11 : 12;
        check(read(wtokens, wide_rows + 1) == want_greedy, "15-proposal greedy selector walk differs");
        Draws wdraws{};
        wdraws.temperature = 1.0;
        for (int r = 0; r < wide_rows; ++r) wdraws.uniform[r] = (r % 2 == 0) ? 0.999 : 0.0;
        auto* wdd = upload(std::vector<Draws>{wdraws});
        auto* wdm = upload(std::vector<DraftMass>(wide_rows));
        gpu(cudaMemset(wtokens, 0, (wide_rows + 1) * sizeof(int)));
        df::walk<true><<<1, 512>>>(wlogits, stride, wids, wdh, wdp, wds, wide_rows, wtokens, wdd, wdm);
        auto wpath = read(wtokens, wide_rows + 1);
        check(wpath[0] == 0 && wpath[1] == 12 && wpath[2] == 11 && wpath[wide_rows] == 12,
              "15-proposal probabilistic selector walk differs");
        gpu(cudaFree(wdd)); gpu(cudaFree(wdm));
        gpu(cudaFree(wlogits)); gpu(cudaFree(wparts)); gpu(cudaFree(wids));
        gpu(cudaFree(wdp)); gpu(cudaFree(wds)); gpu(cudaFree(wdh)); gpu(cudaFree(wtokens));
    }
}

template<int Bits>
static void quantized_projection_test() {
    constexpr int n = 80, k = 256, rows = 129, ld = n+3, limit = (1 << (Bits-1))-1;
    std::mt19937 rng(405);
    std::vector<float> weights(n*k);
    std::vector<uint16_t> bf16(n*k), inputs(rows*k);
    for (int c = 0; c < n; ++c) {
        const float scale = c%5 ? std::ldexp(1.f, c%5-4) : 0.f;
        for (int j = 0; j < k; ++j) {
            int q = j ? int(rng()%(2*limit+1))-limit : limit;
            float value = weights[c*k+j] = scale*q;
            uint32_t bits;
            std::memcpy(&bits, &value, sizeof(bits));
            bf16[c*k+j] = bits >> 16;
        }
    }
    for (auto& x : inputs) x = rng()%2 ? 0x3c00 : 0xbc00;
    auto* w = upload(bf16);
    auto* x = upload(inputs);
    auto* packed = upload(std::vector<uint8_t>(n*k*Bits/8));
    auto* scales = upload(std::vector<float>(n));
    auto* output = upload(std::vector<float>(ld*rows));
    df::quantize_rows<Bits><<<n, 256>>>(w, k, packed, scales);
#ifdef STRATA_USE_HIP
    const auto codes = read(packed, n*k*Bits/8);
    const auto row_scales = read(scales, n);
    for (int c = 0; c < n; ++c) {
        const float scale = weights[c*k] / limit;
        check(row_scales[c] == scale, "incorrect quantized row scale");
        for (int j = 0; j < k; ++j) {
            const int i = c*k + j;
            const unsigned code = (codes[i*Bits/8] >> ((i*Bits)%8)) & ((1u<<Bits)-1);
            const int q = scale ? int(weights[i] / scale) : 0;
            check(int(code) == q + limit + 1, "incorrect packed projection weight");
        }
    }
#endif
    for (int t : {1, 8, 15, 27, 64, rows}) {
#ifdef STRATA_USE_HIP
        df::project_quant<Bits><<<dim3((n+63)/64,(t+15)/16),128>>>(packed, scales, x, n, k, t, output, ld);
#else
        df::project_rows<false,Bits>(reinterpret_cast<uint16_t*>(packed), x, n, k, t, output, ld, nullptr, scales);
#endif
        const auto actual = read(output, t*ld);
        for (int r = 0; r < t; ++r) for (int c = 0; c < n; ++c) {
            float expected = 0;
            for (int j = 0; j < k; ++j) expected += inputs[r*k+j] == 0x3c00 ? weights[c*k+j] : -weights[c*k+j];
            float tolerance = 0;
#ifdef STRATA_USE_HIP
            // Mixed-sign RDNA3 FP16 WMMA dots can round even integer sums.
            // Allow 1/32 of one quantization step across all 16 WMMA instructions.
            tolerance = row_scales[c] / 32;
#endif
            if (!(std::fabs(actual[r*ld+c] - expected) <= tolerance)) {
                char message[192];
                std::snprintf(message, sizeof(message),
                              "quantized projection Bits=%d t=%d r=%d c=%d actual=%.9g expected=%.9g",
                              Bits, t, r, c, actual[r*ld+c], expected);
                throw std::runtime_error(message);
            }
        }
    }
#ifdef STRATA_USE_HIP
    // Compare each slot to an independent launch, including the padded output stride.
    for (int groups : {2, 5, 8}) {
        for (int i = 0; i < groups; ++i)
            df::project_quant_mv8<Bits><<<(n+3)/4,128>>>(packed, scales, x + i*8*k, n, k, output + i*8*ld, ld);
        const auto expected = read(output, groups*8*ld);
        gpu(cudaMemset(output, 0, groups*8*ld*sizeof(float)));
        df::project_quant_mv8<Bits><<<dim3((n+3)/4,groups),128>>>(packed, scales, x, n, k, output, ld);
        check(read(output, groups*8*ld) == expected, "grouped MV8 differs from independent slots");
    }
#endif
    gpu(cudaFree(w)); gpu(cudaFree(x)); gpu(cudaFree(packed)); gpu(cudaFree(scales)); gpu(cudaFree(output));
}

#ifndef STRATA_USE_HIP
static void projection_test() {
    constexpr int n = 32, k = 256, stride = n + 7;
    std::mt19937 rng(41);
    std::vector<uint16_t> w(n*k), x(64*k);
    auto sign = [&](uint16_t& v) { v = rng() & 1 ? 0x3f80 : 0xbf80; };
    std::for_each(w.begin(), w.end(), sign);
    std::for_each(x.begin(), x.end(), sign);
    auto* dw = upload(w);
    auto* dx = upload(x);
    auto* packed = upload(w);
    auto* dy = upload(std::vector<float>(64 * stride));
    df::pack_projection<<<dim3(n/16, k/64), 128>>>(dw, k, reinterpret_cast<uint4*>(packed));
    for (int rows : {1, 7, 13, 26, 49, 64}) {
        df::project_rows(packed, dx, n, k, rows, dy, stride, nullptr);
        const auto y = read(dy, rows * stride);
        for (int t = 0; t < rows; ++t) for (int c = 0; c < n; ++c) {
            int expected = 0;
            for (int j = 0; j < k; ++j) expected += w[c*k+j] == x[t*k+j] ? 1 : -1;
            check(y[t*stride+c] == expected, "packed BF16 projection differs from the dot product");
        }
    }
    gpu(cudaFree(dw)); gpu(cudaFree(dx)); gpu(cudaFree(packed)); gpu(cudaFree(dy));
}

#endif

static void proposals_test(const char* checkpoint, bool mtp) {
    using namespace ik2::draft;
    constexpr int slots = 8, C = df::width, ld = slots * kDFlash2BlockMax;
    cudaStream_t stream;
    cublasHandle_t blas;
    gpu(cudaStreamCreate(&stream));
    check(cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS, "create BLAS handle");
    check(cublasSetStream(blas, stream) == CUBLAS_STATUS_SUCCESS, "set BLAS stream");
    const int context = mtp ? 2048 : 32;
    const int vocab = mtp ? 4096 : df::vocab;
    auto* batch = load(checkpoint, C, context, blas, stream, slots);
    auto* reference = load(checkpoint, C, context, blas, stream);
    check(is_dflash2(batch) == !mtp, "wrong draft checkpoint type");
    std::mt19937 rng(217);
    std::vector<int8_t> q(size_t(vocab) * C);
    for (auto& x : q) x = int(rng() % 255) - 127;
    auto* head = upload(q);
    auto* scales = upload(std::vector<uint16_t>(q.size() / 32, 0x2000));
    std::vector<float> data(4 * ld * C);
    for (auto& x : data) x = (int(rng() % 8192) - 4096) / 1024.f;
    auto* taps = upload(data);
    uint16_t* folded_head = nullptr;
    if (mtp) {
        gpu(cudaMalloc(&folded_head, q.size() * sizeof(uint16_t)));
        ik2::k::decode_q8p_f16(head, scales, q.size(), folded_head, stream);
    }
    for (auto* d : {batch, reference}) {
        check(max_block(d) == (mtp ? kDSparkBlock : kDFlash2BlockMax), "wrong proposal width");
        if (mtp) fold(d, folded_head, vocab);
        else gpu(cudaMemcpy(dflash2_mask(d), data.data(), C * sizeof(float), cudaMemcpyHostToDevice));
        set_head_q8(d, head, scales);
    }
    struct Step {
        int window;
        std::vector<ContextWindow> writes;
        std::vector<int> ids, positions, anchors, expected;
    };
    const int windows[] = {2, 5, 8, 9, 12, 16, 15, 7, 16, 12, 8, 14, 16, 11, 16};
    std::vector<Step> steps(std::size(windows));
    int lengths[slots]{};
    std::vector<int> order{3, 7, 1, 5, 0, 2, 6, 4};
    for (int n = 0; n < int(steps.size()); ++n) {
        auto& step = steps[n];
        const int active = (n == 5 || n == 8) ? slots : (2 + n % 7);
        step.window = std::min(windows[n], max_block(batch));
        std::rotate(order.begin(), order.begin() + 1, order.end());
        step.ids.assign(order.begin(), order.begin() + active);
        for (int i = 0; i < active; ++i) {
            const int slot = order[i];
            const int count = (n == 5) ? kDFlash2BlockMax : (1 + (i + n) % kDFlash2BlockMax);
            if (n == 8 && i == 0) lengths[slot] = 0;
            step.writes.push_back({slot, i * kDFlash2BlockMax, count, lengths[slot]});
            step.positions.push_back(lengths[slot] += count);
            step.anchors.push_back(rng() % vocab);
        }
        step.expected.resize(active * step.window);
    }
    // Replay an entire request history before reusing the one-slot reference model.
    for (int slot = 0; slot < slots; ++slot) {
        for (int n = 0; n < int(steps.size()); ++n) {
            auto& step = steps[n];
            for (int i = 0; i < int(step.ids.size()); ++i) {
                const auto& w = step.writes[i];
                if (w.slot != slot) continue;
                write_context(reference, taps, ld, w.first, w.count, w.position);
                set_f_rnn(reference, taps, ld, w.first + w.count - 1);
                int* out = step.expected.data() + i * step.window;
                out[0] = step.anchors[i];
                propose(reference, out[0], taps + (n + i + 1) * C, step.positions[i], nullptr,
                        vocab, vocab, out + 1, step.window - 1);
            }
        }
    }
    // A stable input address exercises graph replay with fresh slot IDs, positions and anchors.
    auto* embeddings = upload(std::vector<float>(slots * C));
    for (int n = 0; n < int(steps.size()); ++n) {
        const auto& step = steps[n];
        const int active = step.ids.size();
        std::vector<int> actual(active * step.window, -1);
        for (int i = 0; i < active; ++i) actual[i * step.window] = step.anchors[i];
        gpu(cudaMemcpyAsync(embeddings, taps + (n + 1) * C, size_t(active) * C * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream));
        commit_windows(batch, taps, ld, step.writes);
        propose_batch(batch, active, step.ids.data(), step.positions.data(), embeddings, nullptr,
                      vocab, vocab, step.window, actual.data());
        for (int j = 0; j < int(actual.size()); ++j) {
            if (actual[j] == step.expected[j]) continue;
            const int i = j / step.window;
            std::fprintf(stderr, "step %d slot %d position %d draft %d: got %d expected %d\n",
                         n, step.ids[i], step.positions[i], j % step.window, actual[j], step.expected[j]);
            check(false, "batched draft IDs differ from independent proposals");
        }
    }
    if (mtp) {
        std::puts("Batched MTP proposals matched independent slots across unequal commits and slot reuse");
        return;
    }
    auto* long_ctx = load(checkpoint, C, 4096, blas, stream);
    gpu(cudaMemcpy(dflash2_mask(long_ctx), data.data(), C*sizeof(float), cudaMemcpyHostToDevice));
    set_head_q8(long_ctx, head, scales);
    const auto spans = cache_spans(long_ctx);
    std::vector<std::vector<float>> expected;
    std::vector<int> full(kDFlash2BlockMax - 1), skipped(kDFlash2BlockMax - 1);
    for (int pass = 0; pass < 2; ++pass) {
        for (auto span : spans) gpu(cudaMemsetAsync(span.ptr, 0, span.rows*span.row_bytes, stream));
        for (int pos = 0; pos < 4096;) {
            // The window boundary splits a chunk, and the final chunk wraps around the ring.
            int n = std::min(61, 4096-pos);
            const float* chunk = taps + (pos % 4)*C;
            if (pass == 0) write_context(long_ctx, chunk, ld, 0, n, pos);
            else prefill_context(long_ctx, chunk, ld, n, pos, 4096);
            pos += n;
        }
        propose(long_ctx, 17, taps, 4096, nullptr, df::vocab, df::vocab,
                pass ? skipped.data() : full.data(), kDFlash2BlockMax - 1);
        for (size_t i = 0; i < spans.size(); ++i) {
            auto span = spans[i];
            auto kv = read(static_cast<float*>(span.ptr), span.rows*span.row_bytes/sizeof(float));
            if (!pass) expected.push_back(std::move(kv));
            else check(!std::memcmp(expected[i].data(), kv.data(), kv.size()*sizeof(float)), "4096-token KV differs");
        }
    }
    check(full == skipped, "4096-token proposals differ");
    std::puts("4096-token prefill matched full K/V and proposal IDs bit for bit");
    std::puts("Batched proposals matched independent slots across ring wrap and reuse");
}

int main(int argc, char** argv) {
    try {
        weights_test();
        rejection_test();
        if (argc == 2 && std::strcmp(argv[1], "--weights-only") == 0) return 0;
#ifndef STRATA_USE_HIP
        if (ik2::k::cuda_kernel_arch() < 80) return 77;
        projection_test();
#endif
        if (argc == 3 && (!std::strcmp(argv[1], "--checkpoint") || !std::strcmp(argv[1], "--mtp"))) {
            proposals_test(argv[2], !std::strcmp(argv[1], "--mtp"));
            return 0;
        }
        quantized_projection_test<8>();
        quantized_projection_test<4>();
        conv_test();
        selector_test();
        std::puts("DFlash2 weights, convolution, top-16 and selector passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
