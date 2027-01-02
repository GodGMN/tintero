#include "../src/glimmer/kernels.cuh"
#include "../src/glimmer/mma.cuh"
#include "../src/glimmer/quant.cuh"
#include "../src/glimmer/rdna4_attention.cuh"
#include "../src/qwen4/weight_codec.hpp"

#include <iostream>
#include <random>
#include <string_view>

using namespace glimmer;

void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

template <typename T> struct Managed {
    T* p;
    explicit Managed(size_t count) { check(cudaMallocManaged(&p, sizeof(T) * count)); }
    ~Managed() { (void)cudaFree(p); }
};

void test_draft_convolution() {
    constexpr int n = 3 * batch;
    Managed<float> input(n * width), dynamic(n * 4 * width / group), base(4 * width);
    Managed<float> expected(n * width), actual(n * width);
    for (int i = 0; i < n * width; ++i) input.p[i] = float(i / width + 1);
    std::fill_n(dynamic.p, n * 4 * width / group, 1.f);
    std::fill_n(base.p, 4 * width, 2.f);
    for (int side : {0, 1}) {
        for (int t = 0; t < n; t += batch) {
            const auto* x = input.p + t * width;
            convolve<<<dim3(width / 256, batch), 256>>>(x, dynamic.p + t * 4 * width / group, base.p, side,
                                                        expected.p + t * width, side ? x : nullptr);
        }
        convolve<<<dim3(width / 256, n), 256>>>(input.p, dynamic.p, base.p, side, actual.p, side ? input.p : nullptr);
        check(cudaDeviceSynchronize());
        if (memcmp(expected.p, actual.p, n * width * sizeof(float)))
            throw std::runtime_error("draft convolution crossed a conversation boundary");
    }
}

void test_placement() {
    const WeightPlacement layout{256, 1024};
    if (layout.device_bytes() != 768 || layout.resident(255) || !layout.resident(256) ||
        !layout.resident(1023) || layout.resident(1024) ||
        layout.host_offset(255) != 255 || layout.host_offset(1024) != 256 ||
        layout.crosses(0, 256) || layout.crosses(256, 768) || layout.crosses(1024, 256) ||
        !layout.crosses(0, 257) || !layout.crosses(1023, 2))
        throw std::runtime_error("invalid Glimmer weight placement");
    const WeightPlacement host{};
    if (host.device_bytes() || host.resident(0) || host.host_offset(512) != 512 || host.crosses(0, 512))
        throw std::runtime_error("invalid all-host Glimmer placement");
}

void test_projection(int cols) {
    constexpr int rows = 32;
    const int blocks = cols / 256;
    Managed<uint8_t> weights(rows * blocks * 144);
    Managed<float> input(batch * cols), ref(batch * rows), actual(batch * rows);
    Managed<int8_t> quant(batch * cols);
    Managed<half2> ds(batch * cols / 32);
    std::mt19937 gen(344);
    for (int i = 0; i < rows * blocks; ++i) {
        auto* p = weights.p + i * 144;
        for (int j = 0; j < 144; ++j) p[j] = gen() & 255;
        const half scale = 0.001f, bias = 0.002f;
        memcpy(p, &scale, 2);
        memcpy(p + 2, &bias, 2);
    }
    for (int i = 0; i < cols * batch; ++i) input.p[i] = (int(gen() % 2001) - 1000) * 0.001f;
    using namespace tintero::q4k;
    quantize_to_q8_1_kernel<float><<<cols * batch / 128, dim3(32, 4)>>>(input.p, quant.p, ds.p, cols * batch / 32);
    gemv_q4k_q8_1_multi_rows_kernel<16>
        <<<rows / 8, dim3(32, 8)>>>(weights.p, blocks * 144, quant.p, ds.p, ref.p, cols, rows);
    Managed<PackedTile> packed(rows / 16 * blocks);
    pack_weights<<<rows / 16 * blocks, 32>>>(reinterpret_cast<uint32_t*>(weights.p), packed.p, blocks);
    pack_input<16><<<cols * batch / 128, dim3(32, 4)>>>(input.p, quant.p, ds.p, cols / 32, batch);
    Projections jobs{};
    jobs.count = 1;
    jobs.parts[0] = {packed.p, actual.p, rows};
    projection<16><<<rows / 16, dim3(32, 4)>>>(jobs, quant.p, ds.p, cols, 1);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < batch * rows; ++i) {
        if (!(std::abs(ref.p[i] - actual.p[i]) < 0.002f))
            throw std::runtime_error("MMA differs from DP4A at " + std::to_string(i));
    }
    std::vector<float> expected(actual.p, actual.p + batch * rows);
    pack_input<8><<<cols * 8 / 128, dim3(32, 4)>>>(input.p, quant.p, ds.p, cols / 32, 8);
    projection<8><<<rows / 16, dim3(32, 4)>>>(jobs, quant.p, ds.p, cols, 1);
    check(cudaDeviceSynchronize());
    if (!std::equal(actual.p, actual.p + 8 * rows, expected.begin()))
        throw std::runtime_error("8 and 16 token projections differ");
    for (int i = 0; i < batch; ++i) {
        pack_input<1><<<cols / 128, dim3(32, 4)>>>(input.p + i * cols, quant.p, ds.p, cols / 32, 1);
        jobs.parts[0].output = actual.p + i * rows;
        projection<1><<<rows / 16, dim3(32, 4)>>>(jobs, quant.p, ds.p, cols, 1);
    }
    check(cudaDeviceSynchronize());
    if (!std::equal(actual.p, actual.p + batch * rows, expected.begin()))
        throw std::runtime_error("single and batched projections differ");

    // Grouped matrices with a partial final chunk. Streaming uses one tile.
    using Schedule = ProjectionSchedule;
    auto check_group = [&]<int N, Schedule mode = Schedule::Default>() {
        constexpr bool stream_tile = mode == Schedule::Stream || mode == Schedule::StreamStaged;
        constexpr int chunks = stream_tile ? 1 : 2;
        constexpr int n = chunks * N - (N == 8 || stream_tile ? 3 : 9);
        Managed<float> input2(2 * N * cols), out2(2 * N * rows), second(2 * N * rows);
        Managed<int8_t> quant2(2 * N * cols);
        Managed<Scale<N>> ds2(2 * N * cols / 32);
        for (int i = 0; i < 2 * N; ++i)
            std::copy_n(input.p + ((i + i / batch) % batch) * cols, cols, input2.p + i * cols);
        check(cudaMemset(quant2.p, 0, 2 * N * cols));
        check(cudaMemset(ds2.p, 0, 2 * N * cols / 32 * sizeof(Scale<N>)));
        pack_input<N><<<cols * n / 128, dim3(32, 4)>>>(input2.p, quant2.p, ds2.p, cols / 32, n);
        jobs.count = 2;
        jobs.parts[0] = {packed.p, out2.p, rows};
        jobs.parts[1] = {packed.p + blocks, second.p, rows / 2};
        projection<N, mode><<<3 * chunks, dim3(32, 4)>>>(jobs, quant2.p, ds2.p, cols, chunks);
        check(cudaDeviceSynchronize());
        for (int i = 0; i < n; ++i) {
            const auto* ref_row = expected.data() + ((i + i / batch) % batch) * rows;
            if (!std::equal(ref_row, ref_row + rows, out2.p + i * rows) ||
                !std::equal(ref_row + rows / 2, ref_row + rows, second.p + i * rows / 2))
                throw std::runtime_error("grouped projection mismatch");
        }
    };
    check_group.operator()<8>();
    check_group.operator()<16>();
#ifdef STRATA_USE_HIP
    int device;
    cudaDeviceProp prop{};
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&prop, device));
    if (std::string(prop.gcnArchName).starts_with("gfx1201")) {
        // Swap the two 16-row tiles for up so a gate/up mix-up is observable.
        Managed<PackedTile> other(2 * blocks);
        std::copy_n(packed.p + blocks, blocks, other.p);
        std::copy_n(packed.p, blocks, other.p + blocks);
        auto check_ffn = [&]<int N>(int n) {
            Managed<float> up(N * rows);
            Managed<int8_t> fused(N * rows), separate(N * rows);
            Managed<half2> scales(N), reference(N);
            check(cudaMemset(fused.p, 0, N * rows));
            check(cudaMemset(separate.p, 0, N * rows));
            check(cudaMemset(scales.p, 0, N * sizeof(half2)));
            check(cudaMemset(reference.p, 0, N * sizeof(half2)));
            pack_input<N, true><<<(n * cols + 511) / 512, dim3(32, 4)>>>(input.p, quant.p, ds.p, cols / 32, n);
            gate_up_pack<N><<<1, dim3(32, 16)>>>(packed.p, other.p, quant.p, ds.p, cols, n, fused.p, scales.p);
            jobs.count = 2;
            jobs.parts[0] = {packed.p, actual.p, rows};
            jobs.parts[1] = {other.p, up.p, rows};
            projection<N><<<4, dim3(32, 4)>>>(jobs, quant.p, ds.p, cols, 1);
            pack_input<N, true><<<1, dim3(32, 4)>>>(actual.p, separate.p, reference.p, 1, n, up.p);
            check(cudaDeviceSynchronize());
            if (memcmp(fused.p, separate.p, N * rows) || memcmp(scales.p, reference.p, N * sizeof(half2)))
                throw std::runtime_error("fused gate/up changed down input");
        };
        check_ffn.operator()<1>(1);
        for (int n : {2, 7, 8}) check_ffn.operator()<8>(n);
        for (int n : {9, 15, 16}) check_ffn.operator()<16>(n);
    }
    check_group.operator()<8, Schedule::Vocabulary>();
    check_group.operator()<16, Schedule::Vocabulary>();
    check_group.operator()<8, Schedule::Stream>();
    check_group.operator()<8, Schedule::StreamStaged>();
    check_group.operator()<16, Schedule::Stream>();
    check_group.operator()<16, Schedule::StreamStaged>();
#endif
    check_group.operator()<32>();
    check_group.operator()<64>();
}

Tree branching_tree() {
    Transitions lattice{};
    for (int d = 0; d < batch; ++d)
        for (int j = 0; j < candidates; ++j) lattice.ids[d][j] = 100 * d + j;
    lattice.scores[1][0][0] = 21;
    lattice.scores[1][0][1] = 20;
    // The second child has a nearly certain continuation. The first is uniform.
    lattice.scores[2][1][5] = 20;
    Tree tree;
    tree.build(lattice, 42, 4);
    if (tree.ids[0] != 42 || tree.child(0, 100, 4) != 1 || tree.child(0, 101, 4) != 2 || tree.child(1, 205, 4) != -1 ||
        tree.child(2, 205, 4) != 3 || tree.paths.depth[3] != 2 || tree.paths.slot[3][1] != 2 ||
        tree.paths.slot[3][2] != 3)
        throw std::runtime_error("incorrect proposal tree");
    return tree;
}

void test_feedback() {
    const float cost = verification_cost(1048575);
    VerificationFeedback history;
    if (history.cost(1048575) != cost) throw std::runtime_error("non-neutral initial feedback");
    history.observe(0, 15, 0);
    const float first = history.cost(1048575);
    history.observe(4, 8, 1);
    if (first <= cost || history.cost(1048575) <= first || history.cost(131071) != 0)
        throw std::runtime_error("incorrect verification feedback after unused alternatives");
    for (int i = 0; i < 100; ++i) history.observe(0, 15, 0);
    if (history.cost(1048575) > 2.5f * cost)
        throw std::runtime_error("unbounded verification feedback");
    history.observe(4, 7, 1);
    if (history.cost(1048575) != cost) throw std::runtime_error("failed to restore verification budget");
    VerificationFeedback recent;
    recent.observe(0, 0, 0);
    recent.observe(3, 15, 3);
    if (recent.temperature(100) != 1.3f) throw std::runtime_error("unexpected exploration at neutral acceptance");
    recent.observe(0, 15, 0);
    if (recent.temperature(131071) != 1.6f || recent.temperature(131072) != 1.3f)
        throw std::runtime_error("incorrect exploration after rejection");
    recent.observe(7, 7, 7);
    if (recent.temperature(100) != 1.3f) throw std::runtime_error("exploration failed to recover");

    // A likely first child with uniform continuations. At 1.3, a grandchild
    // outranks the root's next alternative. At 1.6, the sibling wins.
    Transitions scores{};
    scores.scores[1][0][0] = 4;
    auto verify = [&](const VerificationFeedback& state, int depth, int size) {
        Tree short_tree, long_tree;
        short_tree.build(scores, 42, 3, 2, 0, state.temperature(100));
        if (short_tree.paths.depth[2] != depth || long_tree.build(scores, 42, 8, 7, state.cost(131072)) != size)
            throw std::runtime_error("incorrect tree after acceptance feedback");
    };
    VerificationFeedback state;
    verify(state, 2, 8);
    state.observe(0, 7, 0);
    verify(state, 1, 2);
    state.observe(7, 7, 7);
    verify(state, 2, 8);
    verify(VerificationFeedback{}, 2, 8);
}

void test_tree() {
    if (verification_size(15, 1, 200) != 1 || verification_size(0, 7, 100) != 1 ||
        verification_size(15, 2, 100) != 6 || verification_size(15, 2, 3) != 3 ||
        verification_size(7, 7, 100) != 8 || verification_size(15, 15, 100) != 15 ||
        verification_size(15, 16, 17) != 16)
        throw std::runtime_error("incorrect verification budget");
    Transitions lattice{};
    for (int j = 0; j < candidates; ++j) {
        lattice.ids[1][j] = j;
        lattice.scores[1][0][j] = -1.3f * j;
    }
    Tree tail;
    const int size = tail.build(lattice, 42, 8, 1);
    if (size != 6) throw std::runtime_error("incorrect tail probability cutoff");
    for (int i = 1; i < size; ++i)
        if (tail.child(0, i - 1, size) != i || tail.paths.depth[i] != 1)
            throw std::runtime_error("proposal exceeded the output limit");
    if (verification_cost(131071) != 0 || verification_cost(131072) <= 0 ||
        verification_cost(262144) <= verification_cost(131072) ||
        verification_cost(1048575) != 1.f / 16)
        throw std::runtime_error("incorrect context cost");
    Tree narrow, chain;
    const float cost = verification_cost(1048575);
    if (narrow.build(lattice, 42, 8, 1, cost) != 3)
        throw std::runtime_error("adaptive verification retained unlikely siblings");
    for (int i = 1; i < batch; ++i) lattice.scores[i][0][0] = 50;
    if (chain.build(lattice, 42, batch, batch - 1, cost) != batch || chain.paths.depth[batch - 1] != batch - 1)
        throw std::runtime_error("adaptive verification shortened a confident chain");

    constexpr int capacity = window + batch, kv = 256, pos = capacity - 2;
    Managed<Paths> paths(1);
    *paths.p = branching_tree().paths;
    Managed<half> cache(2 * capacity * kv * layers);
    Managed<float> query(batch * queries), output(batch * queries), features(4 * taps * width);
    std::fill_n(query.p, batch * queries, 0.f);
    std::fill_n(cache.p, 2 * capacity * kv, half(0.f));
    for (int j = 0; j < 4; ++j) {
        const int row = (pos + j) % capacity;
        std::fill_n(cache.p + row * kv, kv, half(j));
        std::fill_n(cache.p + (row + capacity) * kv, kv, half(float(1 << j)));
        std::fill_n(features.p + j * taps * width, taps * width, float(j));
    }
    attend<<<dim3(queries / head, 4), dim3(32, 8)>>>(query.p, cache.p, nullptr, output.p, pos, capacity, kv, true,
                                                     false, paths.p);
    check(cudaDeviceSynchronize());
    constexpr int numerators[] = {1, 3, 5, 13};
    for (int j = 0; j < 4 * queries; ++j)
        if (output.p[j] != float(numerators[j / queries]) / window)
            throw std::runtime_error("attention crossed branches");

    CacheMap map{};
    for (int i = 0; i < layers; ++i) {
        map.capacities[i] = capacity;
        map.offsets[i] = 2 * capacity * kv * i;
    }
    check(cudaMemset(cache.p + 2 * capacity * kv, 0, (layers - 1) * 2 * capacity * kv * sizeof(half)));
    commit_path<<<layers + taps * width / 256, 256>>>(paths.p, 3, pos, map, cache.p, features.p);
    check(cudaDeviceSynchronize());
    for (int j = 1; j <= 2; ++j) {
        for (int c = 0; c < taps * width; ++c)
            if (features.p[j * taps * width + c] != j + 1) throw std::runtime_error("incorrect draft feature path");
        const int row = (pos + j) % capacity;
        for (int c = 0; c < kv; ++c)
            if (float(cache.p[row * kv + c]) != j + 1 || float(cache.p[(row + capacity) * kv + c]) != (1 << (j + 1)))
                throw std::runtime_error("incorrect branch after KV ring wrap");
    }
}

void test_winners() {
    constexpr int tiles = (vocab + qwen4::top_tile - 1) / qwen4::top_tile;
    Managed<float> logits(3 * vocab);
    Managed<uint64_t> keys(3 * tiles);
    Managed<int> winners(3);
    std::fill_n(logits.p, 3 * vocab, -10.f);
    logits.p[23] = logits.p[vocab - 2] = 4.f;
    logits.p[2 * vocab - 1] = -1.f;
    logits.p[3 * vocab - 1] = NAN;
    best_token<true><<<dim3(tiles, 3), 256>>>(logits.p, keys.p, winners.p);
    best_token<false><<<dim3(1, 3), 256>>>(nullptr, keys.p, winners.p);
    check(cudaDeviceSynchronize());
    if (winners.p[0] != 23 || winners.p[1] != vocab - 1 || winners.p[2] != -1)
        throw std::runtime_error("incorrect target tie, tail or invalid logit");

    // Compare every tile, including a tie created by saturating two
    // different logits and a non-finite value in the final partial tile.
    Managed<uint64_t> fused(3 * tiles);
    logits.p[23] = 10000.f;
    logits.p[vocab - 2] = 20000.f;
    constexpr float scale = 0.125f, cap = 30.f;
    best_token<true, true><<<dim3(tiles, 3), 256>>>(logits.p, fused.p, winners.p, scale, cap);
    softcap<<<(3 * vocab + 255) / 256, 256>>>(logits.p, scale, cap, 3 * vocab);
    best_token<true><<<dim3(tiles, 3), 256>>>(logits.p, keys.p, winners.p);
    check(cudaDeviceSynchronize());
    if (memcmp(keys.p, fused.p, 3 * tiles * sizeof(uint64_t)))
        throw std::runtime_error("fused logit cap changed tile ranking");
}

void test_window() {
    constexpr int capacity = window + batch, kv = 256;
    Managed<half> cache(2 * capacity * kv);
    Managed<float> query(batch * queries), output(batch * queries);
    std::fill_n(query.p, batch * queries, 0.f);
    std::fill_n(cache.p, capacity * kv, half(0.f));
    for (int p = 0; p < capacity; ++p) std::fill_n(cache.p + (capacity + p) * kv, kv, half(float(p % 2)));
    // A speculative block wrapped over slot zero. Rejected slots are poisoned.
    std::fill_n(cache.p + capacity * kv, batch * kv, half(100.f));
    std::fill_n(cache.p + capacity * kv, kv, half(0.f));
    attend<<<dim3(queries / head, 1), dim3(32, 8)>>>(query.p, cache.p, nullptr, output.p, capacity, capacity, kv, true,
                                                     false);
    check(cudaDeviceSynchronize());
    for (int j = 0; j < queries; ++j)
        if (output.p[j] != 0.5f) throw std::runtime_error("local attention saw stale speculative tokens");
}

void test_device_swa_min_pos_and_graph_replay() {
    constexpr int capacity = window + batch, kv = 256;
    Managed<half> cache(2 * capacity * kv);
    Managed<float> query(queries), output(queries);
    Managed<int> d_pos(1);
    Managed<int> d_swa_min_pos(layers);
    std::fill_n(query.p, queries, 0.f);
    std::fill_n(cache.p, capacity * kv, half(0.f)); // zero keys => uniform softmax over visible positions
    for (int p = 0; p < capacity; ++p) {
        const float val = (p < 64) ? 100.f : (p < 128 ? 2.f : 10.f);
        std::fill_n(cache.p + (capacity + p) * kv, kv, half(val));
    }
    std::fill_n(d_swa_min_pos.p, layers, 0);

    // Capture a single CUDA Graph reading persistent d_pos and d_swa_min_pos[2] on device.
    cudaStream_t cap_stream = nullptr, run_stream = nullptr;
    check(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));
    check(cudaStreamCreateWithFlags(&run_stream, cudaStreamNonBlocking));
    check(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal));
    attend<<<dim3(queries / head, 1), dim3(32, 8), 0, cap_stream>>>(
        query.p, cache.p, nullptr, output.p, 0, capacity, kv, true, false,
        nullptr, d_pos.p, 0, d_swa_min_pos.p + 2);
    cudaGraph_t graph = nullptr;
    check(cudaStreamEndCapture(cap_stream, &graph));
    cudaGraphExec_t exec = nullptr;
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphDestroy(graph));

    auto replay_and_check = [&](int pos_val, int smin_val, float expected) {
        check(cudaMemcpyAsync(d_pos.p, &pos_val, sizeof(int), cudaMemcpyHostToDevice, run_stream));
        check(cudaMemcpyAsync(d_swa_min_pos.p + 2, &smin_val, sizeof(int), cudaMemcpyHostToDevice, run_stream));
        check(cudaGraphLaunch(exec, run_stream));
        check(cudaStreamSynchronize(run_stream));
        for (int j = 0; j < queries; ++j) {
            if (std::abs(output.p[j] - expected) > 1e-3f)
                throw std::runtime_error("device d_swa_min_pos graph replay mismatch: got " +
                                         std::to_string(output.p[j]) + " expected " + std::to_string(expected));
        }
    };

    // Replay 1: smin=64 masks out poisoned [0..63] (value 100), leaving only [64..127] (value 2).
    replay_and_check(127, 64, 2.f);
    // Replay 2 (ZERO graph recapture): smin=128 masks out [0..127], leaving only [128..131] (value 10).
    replay_and_check(131, 128, 10.f);
    // Replay 3 (ZERO graph recapture): smin=0 restores full local window over [0..63] (value 100).
    replay_and_check(63, 0, 100.f);

    check(cudaGraphExecDestroy(exec));
    check(cudaStreamDestroy(cap_stream));
    check(cudaStreamDestroy(run_stream));

    // Global layers (local=false) ignore d_swa_min_pos and attend across [0..127]: (64*100 + 64*2)/128 = 51.
    *d_pos.p = 127;
    d_swa_min_pos.p[3] = 64;
    attend<<<dim3(queries / head, 1), dim3(32, 8)>>>(
        query.p, cache.p, nullptr, output.p, 0, capacity, kv, false, false,
        nullptr, d_pos.p, 0, d_swa_min_pos.p + 3);
    check(cudaDeviceSynchronize());
    for (int j = 0; j < queries; ++j) {
        if (std::abs(output.p[j] - 51.f) > 1e-2f)
            throw std::runtime_error("global attention must ignore d_swa_min_pos");
    }
}

#ifdef STRATA_USE_HIP
void test_rms_residual() {
    int device;
    cudaDeviceProp prop{};
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&prop, device));
    if (!std::string(prop.gcnArchName).starts_with("gfx1201")) return;
    Managed<float> x(width), w(width), scaled(width), residual(width);
    std::mt19937 gen(344);
    for (int j = 0; j < width; ++j) {
        x.p[j] = (int(gen() % 2001) - 1000) * 0.001f;
        w.p[j] = (int(gen() % 2001) - 1000) * 0.003f;
        residual.p[j] = x.p[j];
    }
    rms<<<1, 256>>>(x.p, w.p, scaled.p, 1e-8f);
    rms<<<1, 256>>>(x.p, w.p, residual.p, 1e-8f, residual.p);
    check(cudaDeviceSynchronize());
    for (int j = 0; j < width; ++j) {
        if (residual.p[j] != scaled.p[j] + x.p[j])
            throw std::runtime_error("RMSNorm changed rounding before the residual add");
    }
}

template <int N> void test_swiglu_pack() {
    int device;
    cudaDeviceProp prop{};
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&prop, device));
    if (!std::string(prop.gcnArchName).starts_with("gfx1201")) return;
    constexpr int n = N > 16 ? 37 : N == 1 ? 1 : N - 1, cols = 256, padded = 64 * cols;
    Managed<float> gate(n * cols), up(n * cols);
    Managed<int8_t> fused(padded), separate(padded);
    Managed<Scale<N>> ds(padded / 32), ref(padded / 32);
    std::mt19937 gen(344);
    for (int i = 0; i < n * cols; ++i) {
        gate.p[i] = (int(gen() % 2001) - 1000) * 0.01f;
        up.p[i] = (int(gen() % 2001) - 1000) * 0.002f;
    }
    for (auto* q : {fused.p, separate.p}) check(cudaMemset(q, 0, padded));
    for (auto* d : {ds.p, ref.p}) check(cudaMemset(d, 0, padded / 32 * sizeof(Scale<N>)));
    // Cover a zero group and a partial final block in the vectorized path.
    std::fill_n(gate.p, 32, 0.f);
    if constexpr (N == 8 || N == 16)
        pack_input<N, true><<<(n * cols + 511) / 512, dim3(32, 4)>>>(gate.p, fused.p, ds.p, cols / 32, n, up.p);
    else
        pack_input<N><<<n * cols / 128, dim3(32, 4)>>>(gate.p, fused.p, ds.p, cols / 32, n, up.p);
    swiglu<<<n * cols / 256, 256>>>(gate.p, up.p);
    pack_input<N><<<n * cols / 128, dim3(32, 4)>>>(gate.p, separate.p, ref.p, cols / 32, n);
    check(cudaDeviceSynchronize());
    if (memcmp(fused.p, separate.p, padded) || memcmp(ds.p, ref.p, padded / 32 * sizeof(Scale<N>)))
        throw std::runtime_error("fused SwiGLU changed Q8_1 packing");
    if constexpr (N == 1 || N == 8 || N == 16) {
        check(cudaMemset(fused.p, 0, padded));
        check(cudaMemset(ds.p, 0, padded / 32 * sizeof(Scale<N>)));
        pack_input<N, true><<<(n * cols + 511) / 512, dim3(32, 4)>>>(gate.p, fused.p, ds.p, cols / 32, n);
        check(cudaDeviceSynchronize());
        if (memcmp(fused.p, separate.p, padded) || memcmp(ds.p, ref.p, padded / 32 * sizeof(Scale<N>)))
            throw std::runtime_error("vectorized Q8_1 packing mismatch");
    }
}

void test_paired_attention() {
    int device;
    cudaDeviceProp prop{};
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&prop, device));
    if (!std::string(prop.gcnArchName).starts_with("gfx1201")) return;
    constexpr int n = batch, capacity = window + prefill;
    Managed<half> cache(2 * capacity * 1024);
    Managed<float> q(n * queries), gate(n * queries), expected(n * queries), actual(n * queries);
    Managed<Paths> paths(1);
    *paths.p = {};
    for (int i = 1; i < n; ++i) {
        paths.p->depth[i] = 1;
        paths.p->slot[i][1] = i;
    }
    std::mt19937 gen(344);
    auto value = [&]() { return (int(gen() % 2001) - 1000) * 0.002f; };
    for (int i = 0; i < 2 * capacity * 1024; ++i) cache.p[i] = half(value());
    for (int i = 0; i < n * queries; ++i) {
        q.p[i] = value();
        gate.p[i] = value();
    }
    for (bool draft : {false, true}) {
        for (int pos : {137, 3 * capacity - 7}) {
            auto run = [&]<int Heads>(float* out) {
                attend<Heads><<<dim3(32 / Heads, n), dim3(32, 8)>>>(
                    q.p, cache.p, draft ? nullptr : gate.p, out, pos, capacity, draft ? 1024 : 256, true, draft,
                    draft ? nullptr : paths.p);
            };
            run.template operator()<1>(expected.p);
            run.template operator()<2>(actual.p);
            check(cudaDeviceSynchronize());
            if (memcmp(expected.p, actual.p, n * queries * sizeof(float)))
                throw std::runtime_error("paired attention changed the FP32 output");
        }
    }
}

// A branch that begins in one tile and commits across its boundary. Compare
// every stored channel, including the untouched neighbor rows.
void test_tiled_commit() {
    constexpr int pos = 30, n = 4, capacity = 32, kv = 256, plane = capacity * kv;
    Managed<half> packed(layers * 2 * plane), linear(2 * plane);
    Managed<float> k(n * kv), v(n * kv), weight(head), features(n * taps * width);
    Managed<Paths> paths(1);
    *paths.p = branching_tree().paths;
    for (int j = 0; j < n * kv; ++j) {
        k.p[j] = float(j + 1);
        v.p[j] = float(-j);
    }
    std::fill_n(weight.p, head, 1.f);
    check(cudaMemset(features.p, 0, n * taps * width * sizeof(float)));
    check(cudaMemset(packed.p, 0, layers * 2 * plane * sizeof(half)));
    norm_rope<<<dim3(2, n), head / 2>>>(k.p, weight.p, pos, false, false, linear.p, capacity, v.p);
    norm_rope<<<dim3(2, n), head / 2>>>(k.p, weight.p, pos, false, false, packed.p, capacity, v.p,
                                        nullptr, nullptr, true);
    CacheMap map{};
    for (int i = 0; i < layers; ++i) {
        map.offsets[i] = i * 2 * plane;
        map.capacities[i] = capacity;
    }
    map.tiled[0] = true;
    commit_path<<<layers + taps * width / 256, 256>>>(paths.p, 3, pos, map, packed.p, features.p);
    check(cudaDeviceSynchronize());
    constexpr int source[n] = {0, 2, 3, 3};
    for (int t = 0; t < n; ++t)
        for (int c = 0; c < kv; ++c) {
            const int j = (pos + source[t]) % capacity * kv + c;
            if (float(linear.p[j]) != float(packed.p[tile_index<false>((pos + t) % capacity, c)]) ||
                float(linear.p[plane + j]) != float(packed.p[plane + tile_index<true>((pos + t) % capacity, c)]))
                throw std::runtime_error("incorrect branch after packed KV compaction");
        }
}

// Wrap twice, then compare the mixed kernel with a full-size FP16 cache
// whose cold rows were independently dequantized on the host.
void test_q8_history() {
    int device;
    cudaDeviceProp prop{};
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&prop, device));
    if (!std::string(prop.gcnArchName).starts_with("gfx1201")) return;
    constexpr int kv = 256, pos = 2 * recent_ring - 2, n = 8, splits = 32;
    constexpr int capacity = (pos + n + 15) / 16 * 16;
    constexpr int cold = cold_rows(pos), plane = capacity * kv, ring = recent_ring * kv;
    static_assert(cold_rows(recent + prefill - 1) == 0 && cold_rows(recent + prefill) == prefill);
    Managed<half> packed(2 * plane), mixed(2 * ring + cold * q8_row_halves);
    Managed<float> q(n * queries), gate(n * queries), expected(n * queries), actual(n * queries);
    Managed<float> partial(n * 32 * splits * partial_stride);
    Managed<Paths> paths(1);
    *paths.p = branching_tree().paths;
    std::mt19937 gen(344);
    auto value = [&]() { return (int(gen() % 2001) - 1000) * 0.002f; };
    for (int i = 0; i < 2 * plane; ++i) packed.p[i] = half(value());
    std::fill_n(packed.p, 256, half(0));
    for (int i = 0; i < n * queries; ++i) {
        q.p[i] = value();
        gate.p[i] = value();
    }
    CacheMap map{};
    for (int p = 0; p < cold; p += prefill) {
        for (int side : {0, 1})
            check(cudaMemcpy(mixed.p + side * ring + p % recent_ring * kv, packed.p + side * plane + p * kv,
                             prefill * kv * sizeof(half), cudaMemcpyDeviceToDevice));
        compress_history<<<dim3(2, prefill / 16, 1), 256>>>(mixed.p, map, p);
    }
    check(cudaDeviceSynchronize());
    const auto* tiles = reinterpret_cast<const Q8Tile*>(mixed.p + 2 * ring);
    for (int side : {0, 1}) {
        for (int p = 0; p < cold; p += 16) {
            const auto& src = side ? tiles[p / 16].v : tiles[p / 16].k;
            for (int i = 0; i < 16 * kv; ++i) {
                half& ref = packed.p[side * plane + p * kv + i];
                const float scale = float(src.scales[i / 256 * 16 + i % 128 / 8]);
                const half decoded = (int(src.bytes[i]) - 128) * scale;
                if (!(std::abs(float(decoded) - float(ref)) <= scale * 0.6f))
                    throw std::runtime_error("invalid global Q8 quantization");
                ref = decoded;
            }
        }
        for (int p = cold; p < capacity; p += 16)
            std::copy_n(packed.p + side * plane + p * kv, 16 * kv, mixed.p + side * ring + p % recent_ring * kv);
    }
    for (const Paths* tree : {static_cast<Paths*>(nullptr), paths.p}) {
        const dim3 grid(2, n / 2, splits), block(32, 2);
        attention_tiles<false, false, KVLoad::Tiled><<<grid, block>>>(q.p, packed.p, partial.p, pos, capacity, tree, nullptr);
        merge_tiles<<<32 * n, head>>>(partial.p, gate.p, expected.p, splits);
        auto compare = [&]<KVLoad Load>(int waves) {
            attention_tiles<false, false, Load><<<dim3(2, n / waves, splits), dim3(32, waves)>>>(
                q.p, mixed.p, partial.p, pos, recent_ring, tree, nullptr);
            merge_tiles<<<32 * n, head>>>(partial.p, gate.p, actual.p, splits);
            check(cudaDeviceSynchronize());
            if (memcmp(expected.p, actual.p, n * queries * sizeof(float)))
                throw std::runtime_error("Q8 attention differs from the expanded history");
        };
        compare.operator()<KVLoad::Q8>(2);
        compare.operator()<KVLoad::Q8Shared>(8);
    }
}

template <bool Local, int n = Local ? 37 : 7> void test_attention_tiles(int splits, int pos) {
    int device;
    cudaDeviceProp prop{};
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&prop, device));
    if (!std::string(prop.gcnArchName).starts_with("gfx1201")) return;
    constexpr int kv = 256;
    const int capacity = Local ? window + prefill : (pos + n + 15) / 16 * 16;
    Managed<half> cache(2 * capacity * kv);
    Managed<float> q(n * queries), gate(n * queries), expected(n * queries), actual(n * queries);
    Managed<float> partial(n * 32 * splits * partial_stride);
    Managed<Paths> paths(1);
    Managed<int> position(1);
    *position.p = pos;
    *paths.p = {};
    std::mt19937 gen(344);
    auto value = [&]() { return (int(gen() % 2001) - 1000) * 0.002f; };
    for (int i = 0; i < 2 * capacity * kv; ++i) cache.p[i] = half(value());
    for (int i = 0; i < n * queries; ++i) {
        q.p[i] = value();
        gate.p[i] = value();
    }
    for (int t = 1; t < std::min(n, batch); ++t) {
        paths.p->depth[t] = 1;
        paths.p->slot[t][1] = t;
    }
    Managed<half> packed(2 * capacity * kv);
    if (!Local) {
        // Poison padding so an unmasked read past the final position propagates a NaN.
        std::fill_n(packed.p, 2 * capacity * kv, half(NAN));
        for (int t = 0; t < pos + n; ++t)
            for (int c = 0; c < kv; ++c) {
                packed.p[tile_index<false>(t, c)] = cache.p[t * kv + c];
                packed.p[capacity * kv + tile_index<true>(t, c)] = cache.p[(capacity + t) * kv + c];
            }
    }
    for (const Paths* tree : {static_cast<Paths*>(nullptr), paths.p}) {
        if ((Local || n > batch) && tree) continue;
        attend<<<dim3(32, n), dim3(32, 8)>>>(q.p, cache.p, gate.p, expected.p, pos, capacity, kv, Local, false, tree);
        attention_tiles<Local><<<dim3(2, n, splits), 32>>>(q.p, cache.p, partial.p, 0, capacity, tree, position.p);
        merge_tiles<<<32 * n, head>>>(partial.p, gate.p, actual.p, splits);
        check(cudaDeviceSynchronize());
        for (int i = 0; i < n * queries; ++i)
            if (!(std::abs(expected.p[i] - actual.p[i]) < 0.002f))
                throw std::runtime_error("RDNA4 attention differs from reference at " + std::to_string(i));
        if (!Local) {
            const int waves = n % 2 == 0 ? 2 : 1;
            attention_tiles<false, false, KVLoad::Tiled><<<dim3(2, n / waves, splits), dim3(32, waves)>>>(
                q.p, packed.p, partial.p, 0, capacity, tree, position.p);
            merge_tiles<<<32 * n, head>>>(partial.p, gate.p, expected.p, splits);
            check(cudaDeviceSynchronize());
            if (memcmp(expected.p, actual.p, n * queries * sizeof(float)))
                throw std::runtime_error("packed global attention changed the FP32 output");
        }
        if (tree) {
            attention_tiles<false, true><<<dim3(2, n, splits), 32>>>(q.p, cache.p, partial.p, 0, capacity, tree,
                                                                    position.p);
            merge_tiles<<<32 * n, head>>>(partial.p, gate.p, expected.p, splits);
            check(cudaDeviceSynchronize());
            if (memcmp(expected.p, actual.p, n * queries * sizeof(float)))
                throw std::runtime_error("staging keys changed tree attention");
        }
        if (!Local && splits == 32) {
            attend<1, true><<<dim3(32, n), dim3(32, 8)>>>(
                q.p, packed.p, gate.p, actual.p, pos, capacity, kv, false, false, tree);
            attend<<<dim3(32, n), dim3(32, 8)>>>(
                q.p, cache.p, gate.p, expected.p, pos, capacity, kv, false, false, tree);
            check(cudaDeviceSynchronize());
            if (memcmp(expected.p, actual.p, n * queries * sizeof(float)))
                throw std::runtime_error("packed short attention changed the FP32 output");
        }
    }
}
#endif

// Query the same 32 x 4 block used by Engine::project. The occupancy API
// gives a residency limit, independent of how much work a launch supplies.
template <int N> void projection_resources() {
    cudaFuncAttributes attr{};
    int blocks = 0;
    check(cudaFuncGetAttributes(&attr, projection<N>));
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, projection<N>, 32 * 4, 0));
    std::cout << N << ',' << attr.numRegs << ',' << attr.sharedSizeBytes << ',' << blocks << '\n';
}

float cpu_dequant_elem(uint32_t ty, const uint8_t* row, int i) {
    if (ty == kTypeQ4_0) {
        const uint8_t* blk = row + size_t(i / 32) * 18;
        const int j = i % 32;
        const int q = (blk[2 + (j % 16)] >> (4 * (j / 16))) & 15;
        return qwen4::iq_lowbit::half_bits_to_float(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8)) * float(q - 8);
    }
    float out = 0.f;
    qwen4::dispatch(ty, [&](auto tag) { out = qwen4::unpack<decltype(tag)::value>(row, i); });
    return out;
}

void test_mixed_quants() {
    constexpr int rows = 128, cols = 512, max_n = 64;
    Managed<float> x(max_n * cols), out_ref(max_n * rows), out_test(max_n * rows);
    Managed<int8_t> yq(max_n * cols);
    Managed<half2> yds(max_n * (cols / 32));
    for (int i = 0; i < max_n * cols; ++i) x.p[i] = std::sin(0.013f * i) * 0.5f;
    quantize_q8_1_swiglu_kernel<<<(max_n * cols / 32 + 3) / 4, dim3(32, 4)>>>(
        x.p, nullptr, yq.p, yds.p, max_n * (cols / 32));
    check(cudaDeviceSynchronize());

    // Activations for the CPU reference. The kernels read scale * sum rounded to FP16, so keep it exact here:
    // a power-of-two scale and |sum| < 2048. Any remaining difference then comes from the weight decoder.
    constexpr int ref_n = 4;
    constexpr float ref_scale = 1.0f / 64;
    Managed<int8_t> ref_q(ref_n * cols);
    Managed<half2> ref_ds(ref_n * (cols / 32));
    Managed<float> out_cpu(ref_n * rows);
    std::mt19937 gen(344);
    for (int g = 0; g < ref_n * (cols / 32); ++g) {
        int sum = 0;
        for (int j = 0; j < 32; ++j) {
            int v = int(gen() % 255) - 127;
            if (std::abs(sum + v) > 2047) v = -v;
            ref_q.p[g * 32 + j] = int8_t(v);
            sum += v;
        }
        ref_ds.p[g].x = half(ref_scale);
        ref_ds.p[g].y = half(ref_scale * float(sum));
    }

    const uint32_t types[] = {kTypeQ4_0, kTypeQ4K, kTypeQ5K, kTypeQ6K, kTypeIQ2XXS, kTypeIQ2XS,
                              kTypeIQ3XXS, kTypeIQ3S, kTypeIQ2S, kTypeIQ4XS};
    for (uint32_t ty : types) {
        const size_t bbytes = quant_block_bytes(ty);
        const size_t nbytes = size_t(rows) * (cols / 256) * bbytes;
        Managed<uint8_t> w(nbytes);
        uint32_t rng = 0x12345678u ^ (ty * 0x9E3779B9u);
        for (size_t i = 0; i < nbytes; ++i) {
            rng = rng * 1664525u + 1013904223u;
            w.p[i] = uint8_t(rng >> 24);
        }
        // Keep FP16 scales finite and well-scaled at block header/footer offsets.
        const uint16_t f16_small = 0x2C00u; // 0.0625
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < cols / 256; ++b) {
                uint8_t* blk = w.p + (size_t(r) * (cols / 256) + b) * bbytes;
                if (ty == kTypeQ4_0) {
                    for (int g = 0; g < 8; ++g) {
                        blk[g * 18 + 0] = f16_small & 0xFF;
                        blk[g * 18 + 1] = f16_small >> 8;
                    }
                } else if (ty == kTypeQ6K) {
                    blk[208] = f16_small & 0xFF; blk[209] = f16_small >> 8;
                } else {
                    blk[0] = f16_small & 0xFF; blk[1] = f16_small >> 8;
                    if (ty == kTypeQ4K || ty == kTypeQ5K) {
                        blk[2] = f16_small & 0xFF; blk[3] = f16_small >> 8;
                    }
                }
            }
        }
        // Reference: run n=1 for each column independently.
        for (int c = 0; c < max_n; ++c) {
            launch_quant_matmul(ty, w.p, yq.p + size_t(c) * cols, yds.p + size_t(c) * (cols / 32),
                                out_ref.p + size_t(c) * rows, cols, rows, 1, nullptr);
        }
        // Verify n=1 against an independent CPU dequantizer.
        for (int c = 0; c < ref_n; ++c) {
            launch_quant_matmul(ty, w.p, ref_q.p + size_t(c) * cols, ref_ds.p + size_t(c) * (cols / 32),
                                out_cpu.p + size_t(c) * rows, cols, rows, 1, nullptr);
        }
        check(cudaDeviceSynchronize());

        const size_t row_bytes = size_t(cols / 256) * bbytes;
        for (int c = 0; c < ref_n; ++c) {
            for (int r = 0; r < rows; ++r) {
                const uint8_t* w_row = w.p + size_t(r) * row_bytes;
                double acc = 0.0;
                for (int k = 0; k < cols; ++k) {
                    const float xk = float(ref_q.p[c * cols + k]) * ref_scale;
                    acc += double(cpu_dequant_elem(ty, w_row, k)) * double(xk);
                }
                const float cpu_ref = float(acc), got = out_cpu.p[c * rows + r];
                if (!std::isfinite(got) || std::fabs(got - cpu_ref) > 1e-4f * (1.0f + std::fabs(cpu_ref))) {
                    throw std::runtime_error("CPU reference mismatch for type " + std::to_string(ty) +
                                             " c=" + std::to_string(c) + " r=" + std::to_string(r) +
                                             " got=" + std::to_string(got) + " cpu_ref=" + std::to_string(cpu_ref));
                }
            }
        }

        for (int n : {2, 4, 6, 7, 8, 11, 16, 64}) {
            check(cudaMemset(out_test.p, 0, size_t(n) * rows * sizeof(float)));
            launch_quant_matmul(ty, w.p, yq.p, yds.p, out_test.p, cols, rows, n, nullptr);
            check(cudaDeviceSynchronize());
            for (int i = 0; i < n * rows; ++i) {
                const float ref = out_ref.p[i], got = out_test.p[i];
                // Verification must reproduce plain decoding, or greedy tokens could change.
                if (n <= batch && got != ref)
                    throw std::runtime_error("batched projection changed the rounding for type " + std::to_string(ty) +
                                             " n=" + std::to_string(n));
                if (!std::isfinite(got) || std::fabs(got - ref) > 1e-3f * (1.0f + std::fabs(ref))) {
                    throw std::runtime_error("mixed quant mismatch for type " + std::to_string(ty) +
                                             " n=" + std::to_string(n) + " got=" + std::to_string(got) +
                                             " ref=" + std::to_string(ref));
                }
            }
        }
    }

    // Verify embed_quant against independent CPU reference on all 10 supported quant types (and vs embed on Q4_K).
    Managed<int> ids(2);
    ids.p[0] = 1; ids.p[1] = 3;
    Managed<float> e_ref(2 * width), e_got(2 * width);
    const uint16_t f16_small = 0x2C00u; // 0.0625
    for (uint32_t ty : types) {
        const size_t bbytes = quant_block_bytes(ty);
        const size_t row_bytes = size_t(width / 256) * bbytes;
        Managed<uint8_t> emb(size_t(4) * row_bytes);
        uint32_t rng = 0x55AA3311u ^ (ty * 0x9E3779B9u);
        for (size_t i = 0; i < size_t(4) * row_bytes; ++i) {
            rng = rng * 1664525u + 1013904223u;
            emb.p[i] = uint8_t(rng >> 24);
        }
        for (int r = 0; r < 4; ++r) {
            for (int b = 0; b < width / 256; ++b) {
                uint8_t* blk = emb.p + size_t(r) * row_bytes + size_t(b) * bbytes;
                if (ty == kTypeQ4_0) {
                    for (int g = 0; g < 8; ++g) {
                        blk[g * 18 + 0] = f16_small & 0xFF;
                        blk[g * 18 + 1] = f16_small >> 8;
                    }
                } else if (ty == kTypeQ6K) {
                    blk[208] = f16_small & 0xFF; blk[209] = f16_small >> 8;
                } else {
                    blk[0] = f16_small & 0xFF; blk[1] = f16_small >> 8;
                    if (ty == kTypeQ4K || ty == kTypeQ5K) {
                        blk[2] = f16_small & 0xFF; blk[3] = f16_small >> 8;
                    }
                }
            }
        }
        launch_embed_quant(ty, emb.p, ids.p, e_got.p, 2, nullptr);
        if (ty == kTypeQ4K) embed<<<dim3(width / 256, 2), 256>>>(emb.p, ids.p, e_ref.p);
        check(cudaDeviceSynchronize());
        for (int t = 0; t < 2; ++t) {
            const uint8_t* row = emb.p + size_t(ids.p[t]) * row_bytes;
            for (int j = 0; j < width; ++j) {
                const float cpu_ref = cpu_dequant_elem(ty, row, j);
                const float got = e_got.p[t * width + j];
                if (!std::isfinite(got) || std::fabs(got - cpu_ref) > 1e-4f * (1.0f + std::fabs(cpu_ref)))
                    throw std::runtime_error("embed_quant CPU mismatch for type " + std::to_string(ty));
                if (ty == kTypeQ4K && std::fabs(got - e_ref.p[t * width + j]) > 1e-5f)
                    throw std::runtime_error("embed_quant Q4_K mismatch vs embed");
            }
        }
    }
}

// Every fused kernel must agree with the separate kernels it replaces.
void test_joined_norms() {
    constexpr int n = 5, groups = n * width / 32;
    Managed<float> x(n * width), skip(n * width), actual(n * width), norm(n * width), post(width), pre(width);
    Managed<int8_t> q(n * width), ref_q(n * width);
    Managed<half2> ds(groups), ref_ds(groups);
    std::mt19937 gen(344);
    auto value = [&]() { return (int(gen() % 2001) - 1000) * 0.002f; };
    for (int i = 0; i < width; ++i) {
        post.p[i] = value();
        pre.p[i] = value();
    }
    for (bool start : {false, true}) {
        for (int i = 0; i < n * width; ++i) {
            x.p[i] = value() * (1 + i / width);
            actual.p[i] = skip.p[i] = value();
        }
        if (!start) rms<<<n, 256>>>(x.p, post.p, skip.p, 1e-8f, skip.p);
        rms<<<n, 256>>>(skip.p, pre.p, norm.p, epsilon);
        quantize_q8_1_swiglu_kernel<<<(groups + 3) / 4, dim3(32, 4)>>>(norm.p, nullptr, ref_q.p, ref_ds.p, groups);
        residual_norm_quantize_kernel<<<n, dim3(32, 8)>>>(start ? nullptr : x.p, post.p, actual.p, pre.p, q.p, ds.p,
                                                          1e-8f, epsilon);
        check(cudaDeviceSynchronize());
        for (int i = 0; i < n * width; ++i)
            if (!(std::fabs(actual.p[i] - skip.p[i]) < 1e-5f) || std::abs(q.p[i] - ref_q.p[i]) > 1)
                throw std::runtime_error("joined normalization mismatch at " + std::to_string(i));
        for (int i = 0; i < groups; ++i) {
            const auto a = __half22float2(ds.p[i]), b = __half22float2(ref_ds.p[i]);
            int sum = 0;
            for (int j = 0; j < 32; ++j) sum += q.p[i * 32 + j];
            if (!(std::fabs(a.x - b.x) <= 2e-3f * b.x) || !(std::fabs(a.y - a.x * sum) <= 2e-3f * (std::fabs(a.y) + a.x)))
                throw std::runtime_error("joined quantization scale mismatch at " + std::to_string(i));
        }
    }
}

void test_joined_rope() {
    constexpr int n = 4, pos = 2500, capacity = window + 512;
    for (int kv : {256, 1024}) {
        const bool draft = kv == 1024;
        Managed<float> k(n * kv), v(n * kv), q(n * queries), k2(n * kv), q2(n * queries), kw(head), qw(head);
        Managed<half> cache(2 * capacity * kv), cache2(2 * capacity * kv);
        Managed<Paths> paths(1);
        *paths.p = branching_tree().paths;
        std::mt19937 gen(344);
        auto value = [&]() { return (int(gen() % 2001) - 1000) * 0.002f; };
        for (int i = 0; i < n * kv; ++i) {
            k2.p[i] = k.p[i] = value();
            v.p[i] = value();
        }
        for (int i = 0; i < n * queries; ++i) q2.p[i] = q.p[i] = value();
        for (int i = 0; i < head; ++i) {
            kw.p[i] = value();
            qw.p[i] = value();
        }
        std::fill_n(cache.p, 2 * capacity * kv, half(7.f));
        std::fill_n(cache2.p, 2 * capacity * kv, half(7.f));
        const Paths* tree = draft ? nullptr : paths.p;
        norm_rope<<<dim3(kv / head, n), head / 2>>>(k.p, kw.p, pos, true, draft, cache.p, capacity, v.p, tree);
        norm_rope<<<dim3(queries / head, n), head / 2>>>(q.p, qw.p, pos, true, draft, nullptr, 0, nullptr, tree);
        norm_rope_pair<<<dim3((kv + queries) / head, n), head / 2>>>(k2.p, kw.p, v.p, q2.p, qw.p, pos, true, draft,
                                                                     cache2.p, capacity, kv / head, tree, nullptr);
        check(cudaDeviceSynchronize());
        if (memcmp(cache.p, cache2.p, 2 * capacity * kv * sizeof(half)) || memcmp(q.p, q2.p, n * queries * sizeof(float)))
            throw std::runtime_error("joined RoPE mismatch");
    }
}

void test_bf16_batch() {
    constexpr int rows = 256, max_n = 32;
    Managed<__nv_bfloat16> w(rows * width);
    Managed<float> x(max_n * width), expected(max_n * rows), actual(max_n * rows);
    std::mt19937 gen(344);
    auto value = [&]() { return (int(gen() % 2001) - 1000) * 0.002f; };
    for (int i = 0; i < rows * width; ++i) w.p[i] = __float2bfloat16(value());
    for (int i = 0; i < max_n * width; ++i) x.p[i] = value();
    for (int n : {1, 5, 16, 32}) {
        std::fill_n(actual.p, max_n * rows, 123.f);
        project_bf16<<<dim3(rows / 4, (n + 7) / 8), dim3(32, 2)>>>(w.p, x.p, expected.p, rows, n);
        project_bf16_batch<<<dim3(rows / 32, (n + 15) / 16), dim3(32, 8)>>>(w.p, x.p, actual.p, rows, n);
        check(cudaDeviceSynchronize());
        for (int i = 0; i < max_n * rows; ++i)
            if (!(std::fabs(actual.p[i] - (i < n * rows ? expected.p[i] : 123.f)) < 2e-3f))
                throw std::runtime_error("BF16 batch projection mismatch at " + std::to_string(i));
    }
}

#ifdef STRATA_USE_HIP
void test_rdna2_attention() {
    constexpr int kv = 256, n = 4, pos = 1031, capacity = 1200, splits = 16;
    Managed<half> cache(size_t(2) * capacity * kv);
    Managed<float> q(n * queries), gate(n * queries), ref(n * queries), got(n * queries);
    Managed<float> partial(n * 32 * splits * partial_stride);
    std::mt19937 gen(42);
    auto val = [&]() { return (int(gen() % 2001) - 1000) * 0.002f; };
    for (size_t i = 0; i < size_t(2) * capacity * kv; ++i) cache.p[i] = half(val());
    for (int i = 0; i < n * queries; ++i) {
        q.p[i] = val();
        gate.p[i] = val();
    }
    attend<<<dim3(queries / head, n), dim3(32, 8)>>>(q.p, cache.p, gate.p, ref.p, pos, capacity, kv, false, false);
    attention_rdna2_prefill<false, false><<<dim3(2, 1, splits), dim3(32, 4)>>>(
        q.p, cache.p, partial.p, pos, capacity, n);
    merge_tiles<<<32 * n, head>>>(partial.p, gate.p, got.p, splits);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < n * queries; ++i) {
        if (!std::isfinite(got.p[i]) || std::fabs(got.p[i] - ref.p[i]) > 1e-4f)
            throw std::runtime_error("attention_rdna2_prefill FP16 mismatch at " + std::to_string(i));
    }

    // Verify Q8 cold + Linear recent matches Linear FP16 within Q8 quantization tolerance.
    constexpr int q8_pos = recent + 256 + 13;
    constexpr int q8_ctx = q8_pos + n + 16;
    Managed<half> lin_cache(size_t(2) * q8_ctx * kv);
    const size_t q8_size = size_t(2) * recent_ring * kv + size_t(cold_rows(q8_ctx)) * q8_row_halves;
    Managed<half> q8_cache(q8_size);
    for (int p = 0; p < q8_pos + n; ++p) {
        for (int c = 0; c < kv; ++c) {
            const half kv_k = half(val()), kv_v = half(val());
            lin_cache.p[size_t(p) * kv + c] = kv_k;
            lin_cache.p[size_t(q8_ctx + p) * kv + c] = kv_v;
        }
    }
    CacheMap map{};
    for (int l = 0; l < layers; ++l) {
        map.offsets[l] = 0;
        map.capacities[l] = recent_ring;
    }
    // Feed linear history into recent_ring and compress cold chunks just like Engine::advance_kv.
    for (int p = 0; p < q8_pos + n; ++p) {
        const int rslot = p % recent_ring;
        memcpy(q8_cache.p + size_t(rslot) * kv, lin_cache.p + size_t(p) * kv, kv * sizeof(half));
        memcpy(q8_cache.p + size_t(recent_ring + rslot) * kv, lin_cache.p + size_t(q8_ctx + p) * kv, kv * sizeof(half));
        if (cold_rows(p + 1) != cold_rows(p)) {
            compress_history<<<dim3(2, prefill / 16, 1), 256>>>(q8_cache.p, map, cold_rows(p));
            check(cudaDeviceSynchronize());
        }
    }
    attend<<<dim3(queries / head, n), dim3(32, 8)>>>(q.p, lin_cache.p, gate.p, ref.p, q8_pos, q8_ctx, kv, false, false);
    attention_rdna2_prefill<false, true><<<dim3(2, 1, splits), dim3(32, 4)>>>(
        q.p, q8_cache.p, partial.p, q8_pos, recent_ring, n);
    merge_tiles<<<32 * n, head>>>(partial.p, gate.p, got.p, splits);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < n * queries; ++i) {
        if (!std::isfinite(got.p[i]) || std::fabs(got.p[i] - ref.p[i]) > 2e-3f)
            throw std::runtime_error("attention_rdna2_prefill Q8 mismatch at " + std::to_string(i) +
                                     " got=" + std::to_string(got.p[i]) + " ref=" + std::to_string(ref.p[i]));
    }
}

// Compare the register-tiled prompt kernel with attend. The Q8 reference is a
// full FP16 cache whose cold rows were dequantized on the host, so every mode
// is held to the same rounding error.
template <bool Local, bool Q8 = false> void test_rdna2_prefill(int n, int pos, int splits) {
    constexpr int kv = 256;
    // Neither logical slots past the prompt nor stale ring slots may be read.
    const int capacity = Local ? window + rdna2_prefill : pos + n;
    const int stored = Q8 ? recent_ring_for(rdna2_prefill) : capacity;
    const int cold = Q8 ? cold_rows(pos) : 0;
    const size_t plane = size_t(capacity) * kv, ring = size_t(stored) * kv;
    Managed<half> linear(2 * plane), mixed(2 * ring + size_t(cold) * q8_row_halves);
    Managed<float> q(n * queries), gate(n * queries), expected(n * queries), actual(n * queries);
    // The last block may hold fewer than four tokens.
    const size_t used = size_t(n) * 32 * splits * partial_stride, spare = size_t(3) * 32 * splits * partial_stride;
    Managed<float> partial(used + spare);
    std::mt19937 gen(n * 31 + pos);
    auto value = [&]() { return (int(gen() % 2001) - 1000) * 0.002f; };
    for (size_t i = 0; i < 2 * plane; ++i) linear.p[i] = half(value());
    for (int i = 0; i < n * queries; ++i) {
        q.p[i] = value();
        gate.p[i] = value();
    }
    // Growing keys along one query head make its running maximum rise often.
    for (int p = 0; p < capacity; ++p)
        for (int c = 0; c < 16; ++c) linear.p[size_t(p) * kv + c] = half(p * 2.f / capacity);
    for (int c = 0; c < head; ++c) q.p[c] = c < 16 ? 2.f : 0.f;
    std::fill_n(mixed.p, 2 * ring, half(NAN));
    if constexpr (Q8) {
        CacheMap map{};
        for (int& c : map.capacities) c = stored;
        for (int p = 0; p < cold; p += prefill) {
            for (int side : {0, 1})
                std::copy_n(linear.p + side * plane + size_t(p) * kv, prefill * kv,
                            mixed.p + side * ring + size_t(p % stored) * kv);
            compress_history<<<dim3(2, prefill / 16, 1), 256>>>(mixed.p, map, p);
            check(cudaDeviceSynchronize());
        }
        std::fill_n(mixed.p, 2 * ring, half(NAN));
        const auto* tiles = reinterpret_cast<const Q8Tile*>(mixed.p + 2 * ring);
        for (int side : {0, 1})
            for (int p = 0; p < cold; ++p)
                for (int c = 0; c < kv; ++c) {
                    const auto& src = side ? tiles[p / 16].v : tiles[p / 16].k;
                    linear.p[side * plane + size_t(p) * kv + c] =
                        half((int(src.bytes[p % 16 * kv + c]) - 128) * float(src.scales[p % 16 * 16 + c % 128 / 8]));
                }
    }
    // Leave expired ring slots poisoned. Out-of-window reads then surface as NaN.
    const int first = Local ? std::max(0, pos + 1 - window) : cold;
    for (int side : {0, 1})
        for (int p = first; p < pos + n; ++p)
            std::copy_n(linear.p + side * plane + size_t(p % capacity) * kv, kv,
                        mixed.p + side * ring + size_t(p % stored) * kv);
    std::fill_n(partial.p, used + spare, 123.f);
    attend<<<dim3(32, n), dim3(32, 8)>>>(q.p, linear.p, gate.p, expected.p, pos, capacity, kv, Local, false);
    attention_rdna2_prefill<Local, Q8><<<dim3(2, (n + 3) / 4, splits), dim3(32, 4)>>>(q.p, mixed.p, partial.p, pos,
                                                                                      stored, n);
    merge_tiles<<<32 * n, head>>>(partial.p, gate.p, actual.p, splits);
    check(cudaDeviceSynchronize());
    if (std::any_of(partial.p + used, partial.p + used + spare, [](float x) { return x != 123.f; }))
        throw std::runtime_error("attention_rdna2_prefill wrote past the last token");
    // FP16 weights lose up to 2^-11 each, which only averages out over a long history.
    const float tolerance = pos < 1000 ? 2e-3f : 5e-4f;
    float worst = 0;
    for (int i = 0; i < n * queries; ++i) {
        const float error = std::fabs(actual.p[i] - expected.p[i]);
        if (!(error <= tolerance))
            throw std::runtime_error("attention_rdna2_prefill<" + std::to_string(Local) + "," + std::to_string(Q8) +
                                     "> mismatch: n=" + std::to_string(n) + " pos=" + std::to_string(pos) +
                                     " splits=" + std::to_string(splits) + " at " + std::to_string(i) +
                                     " got=" + std::to_string(actual.p[i]) + " ref=" + std::to_string(expected.p[i]));
        worst = std::max(worst, error);
    }
    std::cout << "rdna2 prefill local=" << Local << " q8=" << Q8 << " n=" << n << " pos=" << pos
              << " splits=" << splits << " max error=" << worst << '\n';
}

// Trees and drafts, with the position read from device memory like a replayed
// graph does. The launch argument is wrong on purpose.
template <bool Local, int Heads = 16> void test_rdna2_verify(int n, int pos, int splits, bool branch) {
    constexpr bool draft = Heads == 4;
    constexpr int kv = 32 / Heads * head, tokens = 64 / Heads;
    const int capacity = Local ? window + rdna2_prefill : pos + n;
    const size_t plane = size_t(capacity) * kv;
    Managed<half> cache(2 * plane);
    Managed<float> q(n * queries), gate(n * queries), expected(n * queries), actual(n * queries);
    Managed<float> partial(size_t(n) * 32 * splits * partial_stride);
    Managed<Paths> paths(1);
    Managed<int> position(1);
    *position.p = pos;
    *paths.p = {};
    std::mt19937 gen(n * 31 + pos + splits);
    auto value = [&]() { return (int(gen() % 2001) - 1000) * 0.002f; };
    for (size_t i = 0; i < 2 * plane; ++i) cache.p[i] = half(value());
    for (int i = 0; i < n * queries; ++i) {
        q.p[i] = value();
        gate.p[i] = value();
    }
    // Random tree: every node extends one of the nodes before it.
    for (int t = 1; t < std::min(n, batch); ++t) {
        const int parent = gen() % t, d = paths.p->depth[t] = paths.p->depth[parent] + 1;
        std::copy_n(paths.p->slot[parent], d, paths.p->slot[t]);
        paths.p->slot[t][d] = t;
    }
    const Paths* tree = branch ? paths.p : nullptr;
    const float* gates = draft ? nullptr : gate.p;
    attend<<<dim3(32, n), dim3(32, 8)>>>(q.p, cache.p, gates, expected.p, pos, capacity, kv, Local, draft, tree);
    attention_rdna2_prefill<Local, false, Heads><<<dim3(32 / Heads, (n + tokens - 1) / tokens, splits), dim3(32, 4)>>>(
        q.p, cache.p, partial.p, pos / 2 + 3, capacity, n, tree, position.p);
    merge_tiles<<<32 * n, head>>>(partial.p, gates, actual.p, splits);
    check(cudaDeviceSynchronize());
    const float tolerance = pos < 1000 ? 2e-3f : 5e-4f;
    for (int i = 0; i < n * queries; ++i)
        if (!(std::fabs(actual.p[i] - expected.p[i]) <= tolerance))
            throw std::runtime_error("RDNA2 verification attention mismatch: local=" + std::to_string(Local) +
                                     " heads=" + std::to_string(Heads) + " n=" + std::to_string(n) + " pos=" +
                                     std::to_string(pos) + " splits=" + std::to_string(splits) + " tree=" +
                                     std::to_string(branch) + " at " + std::to_string(i));
}

void test_rdna2_verify() {
    for (int splits : {1, 16, 64})
        for (int pos : {1, 37, 1031, 2045, 3 * (window + rdna2_prefill) - 5}) {
            for (int n : {1, 3, 6, 8, 16})
                for (bool branch : {false, true}) {
                    test_rdna2_verify<true>(n, pos, splits, branch);
                    test_rdna2_verify<false>(n, pos, splits, branch);
                }
            test_rdna2_verify<true, 4>(batch, pos, splits, false);
        }
}

void test_rdna2_prefill() {
    for (int n : {16, 17, 64, 128, 511, 512}) {
        for (int splits : {1, 4, 8}) {
            // Empty history, a partial window, and wrapped rings.
            for (int pos : {0, 1031, 2040, 3 * (window + rdna2_prefill) - 13})
                test_rdna2_prefill<true>(n, pos, splits);
            for (int pos : {0, 7, 1031, 4096}) test_rdna2_prefill<false>(n, pos, splits);
            // No cold rows, one cold chunk, an unaligned position and a wrap.
            for (int pos : {1031, recent + prefill, recent + 256 + 13, 2 * recent_ring_for(rdna2_prefill) - 2})
                test_rdna2_prefill<false, true>(n, pos, splits);
        }
    }
}
#endif

int main(int argc, char** argv) try {
    test_placement();
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
#ifndef STRATA_USE_HIP
    cudaFuncAttributes attr{};
    check(cudaFuncGetAttributes(&attr, projection<8>));
    if (attr.ptxVersion < 80) return 77;
#endif
    if (argc == 2 && std::string_view(argv[1]) == "--resources") {
        std::cout << "tile_tokens,registers_per_thread,shared_bytes_per_block,max_blocks_per_multiprocessor\n";
        projection_resources<1>();
        projection_resources<8>();
        projection_resources<16>();
        projection_resources<32>();
        projection_resources<64>();
        return 0;
    }
    for (int cols : {256, 4096, width, ffn, taps * width}) test_projection(cols);
    test_window();
    test_device_swa_min_pos_and_graph_replay();
    test_draft_convolution();
#ifdef STRATA_USE_HIP
    test_rms_residual();
    test_swiglu_pack<1>();
    test_swiglu_pack<8>();
    test_swiglu_pack<16>();
    test_swiglu_pack<32>();
    test_swiglu_pack<64>();
    test_paired_attention();
    test_tiled_commit();
    test_q8_history();
    // Cover partially filled tiles, empty splits and every merge width.
    for (int splits = 16; splits <= max_splits; splits *= 2)
        test_attention_tiles<false>(splits, 1031);
    test_attention_tiles<false>(max_splits, max_splits * 16 + 7);
    // Revisit each split many times, with both stable and rising softmax maxima.
    test_attention_tiles<false, 1>(16, 8197);
    test_attention_tiles<false, batch>(32, 1039);
    test_attention_tiles<false, prefill>(64, 4096);
    test_attention_tiles<true>(16, 3 * (window + prefill) - 13);
#endif
    test_feedback();
    test_tree();
    test_winners();
    test_mixed_quants();
    test_joined_norms();
    test_joined_rope();
    test_bf16_batch();
#ifdef STRATA_USE_HIP
    test_rdna2_attention();
    test_rdna2_verify();
    test_rdna2_prefill();
#endif
    std::cout << "Glimmer projections, branch selection, KV compaction and attention passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
