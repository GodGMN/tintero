#ifndef STRATA_USE_HIP

#include "../src/qwen4/pk_moe.hpp"
#include "../src/qwen4/iq_lowbit.cuh"
#include "../src/q4k.cuh"
#include "../src/ik2/ik2_iq_tables.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

void check(cudaError_t status, const char* op = "CUDA call") {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "qwen4_pk_moe_test %s failed: %s\n", op, cudaGetErrorString(status));
        std::exit(1);
    }
}

void require(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "qwen4_pk_moe_test FAILED: %s\n", msg);
        std::exit(1);
    }
}

__device__ const uint32_t kRefIQ3XXSGrid[256] = {IK2_IQ3XXS_GRID};

__device__ __forceinline__ float ref_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__host__ __device__ constexpr int ref_block_bytes(uint32_t q) {
    if (q == qwen4::QUANT_Q4_K) return 144;
    if (q == qwen4::QUANT_IQ3_XXS) return 98;
    if (q == qwen4::QUANT_IQ4_XS) return 136;
    return qwen4::iq_lowbit::block_bytes(q);
}

template <qwen4::Quant Q>
__device__ __forceinline__ void ref_decode8_iq(const uint8_t* blk, int g8,
                                               float& db, int32_t& w0, int32_t& w1, float& delta) {
    if constexpr (qwen4::iq_lowbit::is_type(Q)) {
        qwen4::iq_lowbit::decode8_i8<Q, false>(blk, g8, db, w0, w1, delta);
    } else if constexpr (Q == qwen4::QUANT_IQ4_XS) {
        const int ib32 = g8 >> 2, l = g8 & 3;
        const float d = qwen4::iq_lowbit::ld_half_aligned2(blk);
        const uint32_t sh = qwen4::iq_lowbit::ld_u16_aligned2(blk + 2);
        const int ls = ((blk[4 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 15) | (int((sh >> (2 * ib32)) & 3u) << 4);
        db = d * static_cast<float>(ls - 32);
        const uint32_t shift = (l & 2) ? 4u : 0u;
        const uint8_t* qp = blk + 8 + 16 * ib32 + 8 * (l & 1);
        const uint32_t q0 = (uint32_t(qwen4::iq_lowbit::ld_u16_aligned2(qp)) |
                             (uint32_t(qwen4::iq_lowbit::ld_u16_aligned2(qp + 2)) << 16)) >> shift;
        const uint32_t q1 = (uint32_t(qwen4::iq_lowbit::ld_u16_aligned2(qp + 4)) |
                             (uint32_t(qwen4::iq_lowbit::ld_u16_aligned2(qp + 6)) << 16)) >> shift;
        w0 = qwen4::iq_lowbit::pack_iq4nl_4(q0);
        w1 = qwen4::iq_lowbit::pack_iq4nl_4(q1);
        delta = 0.0f;
    } else {
        static_assert(Q == qwen4::QUANT_IQ3_XXS);
        const int ib32 = g8 >> 2, l = g8 & 3;
        const float d = qwen4::iq_lowbit::ld_half_aligned2(blk);
        const uint16_t* a16 = reinterpret_cast<const uint16_t*>(blk + 66 + 4 * ib32);
        const uint32_t aux = uint32_t(a16[0]) | (uint32_t(a16[1]) << 16);
        db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint32_t s7 = (aux >> (7 * l)) & 127u;
        const uint32_t signs = s7 | (static_cast<uint32_t>(__popc(s7) & 1) << 7);
        const uint32_t qp = qwen4::iq_lowbit::ld_u16_aligned2(blk + 2 + 2 * g8);
        w0 = qwen4::iq_lowbit::sign_u8x4_i8<false>(__ldg(kRefIQ3XXSGrid + (qp & 0xFFu)), signs);
        w1 = qwen4::iq_lowbit::sign_u8x4_i8<false>(__ldg(kRefIQ3XXSGrid + (qp >> 8)), signs >> 4);
        delta = 0.0f;
    }
}

template <qwen4::Quant Q>
__device__ __forceinline__ float ref_dot_q8_1(const uint8_t* w_row,
                                              const int8_t* xq, const __half2* xds,
                                              int K, int lane) {
    if constexpr (Q == qwen4::QUANT_Q4_K) {
        int dummy[1] = {0};
        float out[1];
        tintero::q4k::dot_q4k_q8_1_rows<1, true>(w_row, xq, xds, dummy, 0, K, lane, out);
        return out[0];
    } else {
        float sum = 0.0f;
        const int nb = K >> 8;
        const int ib32 = lane >> 2;
        const int lane_off = lane << 3;
        constexpr int bb = ref_block_bytes(Q);
        for (int b = 0; b < nb; ++b) {
            const int x_off = (b << 8) + lane_off;
            const int sb = (b << 3) + ib32;
            float db, delta;
            int32_t w0, w1;
            ref_decode8_iq<Q>(w_row + size_t(b) * bb, lane, db, w0, w1, delta);
            const int2 xv = *reinterpret_cast<const int2*>(xq + x_off);
            const float dx = __low2float(xds[sb]);
            int acc = __dp4a(w0, xv.x, 0);
            acc = __dp4a(w1, xv.y, acc);
            if constexpr (Q == qwen4::QUANT_IQ1_M) {
                int xs = __dp4a(0x01010101, xv.x, 0);
                xs = __dp4a(0x01010101, xv.y, xs);
                sum = fmaf(db * dx, fmaf(delta, static_cast<float>(xs), static_cast<float>(acc)), sum);
            } else {
                sum = fmaf(db * dx, static_cast<float>(acc), sum);
            }
        }
        return tintero::q4k::warp_reduce_sum(sum);
    }
}

// Reference multi-kernel pipeline matching the exact Q8_1 DP4A arithmetic of gpu_engine.cu.
template <qwen4::Quant TG>
__global__ void ref_gate_up_swiglu_kernel(const uint8_t* gate_exps, size_t g_rb, size_t g_eb,
                                          const uint8_t* up_exps, size_t u_rb, size_t u_eb,
                                          const int8_t* hidden_q8, const __half2* hidden_ds,
                                          const int* exp_ids, const int* slot_of,
                                          float* mid_f32, int K, int ff_dim, int k_used) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int slot = blockIdx.y;
    if (row >= ff_dim) return;
    const int tok = slot / k_used;
    const int e = exp_ids[slot];
    const size_t e_idx = size_t(slot_of ? slot_of[e] : e);
    const int8_t* xq = hidden_q8 + size_t(tok) * K;
    const __half2* xds = hidden_ds + size_t(tok) * (K >> 5);
    const float g = ref_dot_q8_1<TG>(gate_exps + e_idx * g_eb + size_t(row) * g_rb, xq, xds, K, threadIdx.x);
    const float u = ref_dot_q8_1<TG>(up_exps + e_idx * u_eb + size_t(row) * u_rb, xq, xds, K, threadIdx.x);
    if (threadIdx.x == 0) {
        mid_f32[size_t(slot) * ff_dim + row] = (g * ref_sigmoid(g)) * u;
    }
}

template <qwen4::Quant TD>
__global__ void ref_down_combine_kernel(const uint8_t* down_exps, size_t d_rb, size_t d_eb,
                                        const int8_t* mid_q8, const __half2* mid_ds,
                                        const int* exp_ids, const float* exp_w, const int* slot_of,
                                        const float* shexp_out, const float* shexp_logit,
                                        float* out, int ff_dim, int width, int k_used) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int m = blockIdx.y;
    if (row >= width) return;
    float acc = 0.0f;
    for (int j = 0; j < k_used; ++j) {
        const int slot = m * k_used + j;
        const int e = exp_ids[slot];
        const size_t e_idx = size_t(slot_of ? slot_of[e] : e);
        const float v = ref_dot_q8_1<TD>(
            down_exps + e_idx * d_eb + size_t(row) * d_rb,
            mid_q8 + size_t(slot) * ff_dim,
            mid_ds + size_t(slot) * (ff_dim >> 5),
            ff_dim, threadIdx.x);
        if (threadIdx.x == 0) acc = fmaf(v, exp_w[slot], acc);
    }
    if (threadIdx.x == 0) {
        const size_t idx = size_t(m) * width + row;
        if (shexp_out && shexp_logit) {
            out[idx] = fmaf(shexp_out[idx], ref_sigmoid(shexp_logit[m]), acc);
        } else {
            out[idx] = acc;
        }
    }
}

// Fill valid quantized blocks with bounded FP16 scales so outputs stay well-conditioned (no NaN/Inf).
void fill_quant_buffer(std::vector<uint8_t>& buf, qwen4::Quant q, int rows, int width, int n_exp, std::mt19937& rng) {
    const int nb = width / 256;
    const int bb = ref_block_bytes(q);
    const size_t rb = size_t(nb) * bb;
    const size_t eb = size_t(rows) * rb;
    buf.resize(size_t(n_exp) * eb);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (uint8_t& b : buf) b = static_cast<uint8_t>(byte_dist(rng));

    // Set realistic, bounded FP16 scales so gate/up/SwiGLU stay well inside FP16 Q8_1 range.
    std::uniform_real_distribution<float> scale_dist(0.0002f, 0.0015f);
    for (int e = 0; e < n_exp; ++e) {
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = buf.data() + size_t(e) * eb + size_t(r) * rb + size_t(b) * bb;
                const __half d = __float2half_rn(scale_dist(rng));
                if (q == qwen4::QUANT_Q4_K) {
                    const __half dmin = __float2half_rn(scale_dist(rng) * 0.5f);
                    std::memcpy(blk, &d, 2);
                    std::memcpy(blk + 2, &dmin, 2);
                } else if (q == qwen4::QUANT_IQ1_M) {
                    // IQ1_M stores its 16-bit FP16 scale across the high nibbles of scales[1,3,5,7].
                    const uint16_t db = *reinterpret_cast<const uint16_t*>(&d);
                    for (int ib = 0; ib < 4; ++ib) {
                        const uint8_t nib = static_cast<uint8_t>((db >> (4 * ib)) & 0xFu);
                        blk[49 + 2 * ib] = static_cast<uint8_t>((blk[49 + 2 * ib] & 0x0Fu) | (nib << 4));
                    }
                } else {
                    std::memcpy(blk, &d, 2);
                }
            }
        }
    }
}

template <qwen4::Quant TG, qwen4::Quant TD>
void run_pair_case(const char* name, int M, bool use_slot_of, bool fused_gate_up, bool with_shexp,
                   bool test_graph_and_multi) {
    constexpr int K = 2048;
    constexpr int ff_dim = 512;
    constexpr int width = 2048;
    constexpr int k_used = 8;
    constexpr int n_experts = 32;
    constexpr int n_slots_table = 40;

    std::mt19937 rng(1000u + static_cast<unsigned>(TG) * 131u + static_cast<unsigned>(TD) * 17u +
                     static_cast<unsigned>(M) * 7u + (use_slot_of ? 3u : 0u));
    std::normal_distribution<float> fdist(0.0f, 0.5f);

    const size_t g_rb = size_t(K / 256) * ref_block_bytes(TG);
    const size_t d_rb = size_t(ff_dim / 256) * ref_block_bytes(TD);

    std::vector<uint8_t> h_gate, h_up, h_down;
    size_t g_eb = 0, u_eb = 0;
    if (fused_gate_up) {
        fill_quant_buffer(h_gate, TG, 2 * ff_dim, K, n_slots_table, rng);
        g_eb = u_eb = size_t(2 * ff_dim) * g_rb;
    } else {
        fill_quant_buffer(h_gate, TG, ff_dim, K, n_slots_table, rng);
        fill_quant_buffer(h_up, TG, ff_dim, K, n_slots_table, rng);
        g_eb = u_eb = size_t(ff_dim) * g_rb;
    }
    fill_quant_buffer(h_down, TD, width, ff_dim, n_slots_table, rng);
    const size_t d_eb = size_t(width) * d_rb;

    std::vector<float> h_hidden(size_t(M) * K);
    for (float& v : h_hidden) v = fdist(rng);

    std::vector<int> h_ids(size_t(M) * k_used);
    std::vector<float> h_w(size_t(M) * k_used);
    for (int m = 0; m < M; ++m) {
        std::vector<int> perm(n_experts);
        for (int e = 0; e < n_experts; ++e) perm[e] = e;
        std::shuffle(perm.begin(), perm.end(), rng);
        // Bias some experts to overlap across tokens so multi-token grouping is exercised heavily.
        float sum = 0.0f;
        for (int j = 0; j < k_used; ++j) {
            const int chosen = (j < 3) ? (j * 2 + (m & 1)) : perm[j + 4];
            h_ids[m * k_used + j] = chosen;
            h_w[m * k_used + j] = 0.5f + 0.1f * float(j);
            sum += h_w[m * k_used + j];
        }
        // Guarantee distinct experts within each token.
        std::vector<int> uniq;
        for (int j = 0; j < k_used; ++j) {
            int cand = h_ids[m * k_used + j];
            while (std::find(uniq.begin(), uniq.end(), cand) != uniq.end()) cand = (cand + 1) % n_experts;
            uniq.push_back(cand);
            h_ids[m * k_used + j] = cand;
            h_w[m * k_used + j] /= sum;
        }
    }

    std::vector<int> h_slot_of(n_experts);
    for (int e = 0; e < n_experts; ++e) h_slot_of[e] = n_slots_table - 1 - e;

    std::vector<float> h_shexp(size_t(M) * width), h_shlogit(M);
    for (float& v : h_shexp) v = fdist(rng);
    for (float& v : h_shlogit) v = fdist(rng);

    uint8_t *d_gate = nullptr, *d_up = nullptr, *d_down = nullptr;
    float *d_hidden = nullptr, *d_exp_w = nullptr, *d_shexp = nullptr, *d_shlogit = nullptr;
    float *d_ref_mid = nullptr, *d_ref_out = nullptr, *d_pk_out = nullptr, *d_down_parts = nullptr;
    int8_t *d_hidden_q8 = nullptr, *d_mid_q8 = nullptr, *d_ref_mid_q8 = nullptr;
    __half2 *d_hidden_ds = nullptr, *d_mid_ds = nullptr, *d_ref_mid_ds = nullptr;
    int *d_exp_ids = nullptr, *d_slot_of = nullptr;
    uint32_t* d_sync = nullptr;

    check(cudaMalloc(&d_gate, h_gate.size()));
    check(cudaMemcpy(d_gate, h_gate.data(), h_gate.size(), cudaMemcpyHostToDevice));
    if (!fused_gate_up) {
        check(cudaMalloc(&d_up, h_up.size()));
        check(cudaMemcpy(d_up, h_up.data(), h_up.size(), cudaMemcpyHostToDevice));
    }
    check(cudaMalloc(&d_down, h_down.size()));
    check(cudaMemcpy(d_down, h_down.data(), h_down.size(), cudaMemcpyHostToDevice));

    check(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(float)));
    check(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMalloc(&d_exp_ids, h_ids.size() * sizeof(int)));
    check(cudaMemcpy(d_exp_ids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
    check(cudaMalloc(&d_exp_w, h_w.size() * sizeof(float)));
    check(cudaMemcpy(d_exp_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (use_slot_of) {
        check(cudaMalloc(&d_slot_of, h_slot_of.size() * sizeof(int)));
        check(cudaMemcpy(d_slot_of, h_slot_of.data(), h_slot_of.size() * sizeof(int), cudaMemcpyHostToDevice));
    }
    if (with_shexp) {
        check(cudaMalloc(&d_shexp, h_shexp.size() * sizeof(float)));
        check(cudaMemcpy(d_shexp, h_shexp.data(), h_shexp.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMalloc(&d_shlogit, h_shlogit.size() * sizeof(float)));
        check(cudaMemcpy(d_shlogit, h_shlogit.data(), h_shlogit.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    const int h_blks = M * (K >> 5);
    const int m_blks = M * k_used * (ff_dim >> 5);
    check(cudaMalloc(&d_hidden_q8, size_t(M) * K * sizeof(int8_t)));
    check(cudaMalloc(&d_hidden_ds, size_t(h_blks) * sizeof(__half2)));
    check(cudaMalloc(&d_mid_q8, size_t(M) * k_used * ff_dim * sizeof(int8_t)));
    check(cudaMalloc(&d_mid_ds, size_t(m_blks) * sizeof(__half2)));
    check(cudaMalloc(&d_ref_mid, size_t(M) * k_used * ff_dim * sizeof(float)));
    check(cudaMalloc(&d_ref_mid_q8, size_t(M) * k_used * ff_dim * sizeof(int8_t)));
    check(cudaMalloc(&d_ref_mid_ds, size_t(m_blks) * sizeof(__half2)));
    check(cudaMalloc(&d_down_parts, size_t(M) * k_used * width * sizeof(float)));
    check(cudaMalloc(&d_ref_out, size_t(M) * width * sizeof(float)));
    check(cudaMalloc(&d_pk_out, size_t(M) * width * sizeof(float)));
    check(cudaMalloc(&d_sync, size_t(qwen4::kPkMoeSyncWords) * sizeof(uint32_t)));
    check(cudaMemset(d_sync, 0, size_t(qwen4::kPkMoeSyncWords) * sizeof(uint32_t)));

    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream));

    tintero::q4k::quantize_to_q8_1_kernel<float><<<(h_blks + 3) / 4, dim3(32, 4), 0, stream>>>(
        d_hidden, d_hidden_q8, d_hidden_ds, h_blks);

    const uint8_t* up_ptr = fused_gate_up ? (d_gate + size_t(ff_dim) * g_rb) : d_up;
    ref_gate_up_swiglu_kernel<TG><<<dim3((ff_dim + 3) / 4, M * k_used), dim3(32, 4), 0, stream>>>(
        d_gate, g_rb, g_eb, up_ptr, g_rb, u_eb, d_hidden_q8, d_hidden_ds,
        d_exp_ids, d_slot_of, d_ref_mid, K, ff_dim, k_used);
    tintero::q4k::quantize_to_q8_1_kernel<float><<<(m_blks + 3) / 4, dim3(32, 4), 0, stream>>>(
        d_ref_mid, d_ref_mid_q8, d_ref_mid_ds, m_blks);
    ref_down_combine_kernel<TD><<<dim3((width + 3) / 4, M), dim3(32, 4), 0, stream>>>(
        d_down, d_rb, d_eb, d_ref_mid_q8, d_ref_mid_ds, d_exp_ids, d_exp_w, d_slot_of,
        d_shexp, d_shlogit, d_ref_out, ff_dim, width, k_used);

    qwen4::PkMoeArgs args{};
    args.gate_exps = d_gate;
    args.g_row_bytes = g_rb;
    args.g_exp_bytes = g_eb;
    args.up_exps = up_ptr;
    args.u_row_bytes = g_rb;
    args.u_exp_bytes = u_eb;
    args.down_exps = d_down;
    args.d_row_bytes = d_rb;
    args.d_exp_bytes = d_eb;
    args.hidden_q8 = d_hidden_q8;
    args.hidden_ds = d_hidden_ds;
    args.exp_ids = d_exp_ids;
    args.exp_w = d_exp_w;
    args.slot_of = d_slot_of;
    args.shexp_out = d_shexp;
    args.shexp_logit = d_shlogit;
    args.mid_q8 = d_mid_q8;
    args.mid_ds = d_mid_ds;
    args.down_parts = d_down_parts;
    args.block_out = d_pk_out;
    args.sync = d_sync;
    args.K = K;
    args.ff_dim = ff_dim;
    args.width = width;
    args.k_used = k_used;
    args.M = M;
    args.gate_type = TG;
    args.down_type = TD;

    require(qwen4::launch_pk_moe(args, stream), "launch_pk_moe succeeded");
    check(cudaStreamSynchronize(stream), "sync parity pass");

    std::vector<float> h_ref(size_t(M) * width), h_pk(size_t(M) * width);
    check(cudaMemcpy(h_ref.data(), d_ref_out, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(h_pk.data(), d_pk_out, h_pk.size() * sizeof(float), cudaMemcpyDeviceToHost));

    float max_diff = 0.0f;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        if (!std::isfinite(h_pk[i]) || !std::isfinite(h_ref[i])) {
            std::fprintf(stderr, "qwen4_pk_moe_test FAILED (%s M=%d slot=%d fused=%d sh=%d i=%zu): pk=%g ref=%g\n",
                         name, M, int(use_slot_of), int(fused_gate_up), int(with_shexp), i, h_pk[i], h_ref[i]);
            std::exit(1);
        }
        max_diff = std::max(max_diff, std::fabs(h_ref[i] - h_pk[i]));
    }
    if (max_diff > 1e-5f) {
        std::fprintf(stderr, "qwen4_pk_moe_test FAILED (%s M=%d slot=%d fused=%d sh=%d): max_diff=%.3e\n",
                     name, M, int(use_slot_of), int(fused_gate_up), int(with_shexp), max_diff);
        std::exit(1);
    }

    // Verify sync buffer self-reset to all zeros.
    std::vector<uint32_t> h_sync(qwen4::kPkMoeSyncWords);
    check(cudaMemcpy(h_sync.data(), d_sync, h_sync.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    for (uint32_t w : h_sync) require(w == 0u, "sync word self-reset to 0");

    if (test_graph_and_multi) {
        // 40 back-to-back launches reusing the same sync buffer without cudaMemset.
        for (int iter = 0; iter < 40; ++iter) {
            require(qwen4::launch_pk_moe(args, stream), "multi-layer launch_pk_moe");
        }
        check(cudaStreamSynchronize(stream), "sync 40 back-to-back launches");
        check(cudaMemcpy(h_pk.data(), d_pk_out, h_pk.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h_ref.size(); ++i) {
            require(std::fabs(h_ref[i] - h_pk[i]) <= 1e-5f, "40-layer replay parity");
        }

        // Capture into a CUDA Graph and replay 10 times.
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin graph capture");
        require(qwen4::launch_pk_moe(args, stream), "launch_pk_moe inside graph capture");
        check(cudaStreamEndCapture(stream, &graph), "end graph capture");
        check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate graph");
        for (int r = 0; r < 10; ++r) {
            check(cudaGraphLaunch(exec, stream), "replay pk_moe graph");
        }
        check(cudaStreamSynchronize(stream), "sync graph replays");
        check(cudaMemcpy(h_pk.data(), d_pk_out, h_pk.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h_ref.size(); ++i) {
            require(std::fabs(h_ref[i] - h_pk[i]) <= 1e-5f, "CUDA graph replay parity");
        }
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
    }

    cudaStreamDestroy(stream);
    cudaFree(d_gate);
    if (d_up) cudaFree(d_up);
    cudaFree(d_down);
    cudaFree(d_hidden);
    cudaFree(d_exp_ids);
    cudaFree(d_exp_w);
    if (d_slot_of) cudaFree(d_slot_of);
    if (d_shexp) cudaFree(d_shexp);
    if (d_shlogit) cudaFree(d_shlogit);
    cudaFree(d_hidden_q8);
    cudaFree(d_hidden_ds);
    cudaFree(d_mid_q8);
    cudaFree(d_mid_ds);
    cudaFree(d_ref_mid);
    cudaFree(d_ref_mid_q8);
    cudaFree(d_ref_mid_ds);
    cudaFree(d_down_parts);
    cudaFree(d_ref_out);
    cudaFree(d_pk_out);
    cudaFree(d_sync);
}

void test_host_checks() {
    require(qwen4::pk_moe_supported_pair(qwen4::QUANT_Q4_K, qwen4::QUANT_Q4_K), "Q4_K pair supported");
    require(qwen4::pk_moe_supported_pair(qwen4::QUANT_IQ3_XXS, qwen4::QUANT_IQ3_XXS), "IQ3_XXS pair supported");
    require(qwen4::pk_moe_supported_pair(qwen4::QUANT_IQ2_XXS, qwen4::QUANT_IQ4_XS), "IQ2_XXS+IQ4_XS supported");
    require(!qwen4::pk_moe_supported_pair(qwen4::QUANT_F32, qwen4::QUANT_F32), "F32 pair rejected");
    require(qwen4::pk_moe_shapes_ok(2048, 512, 2048, 8, 8), "Qwen4-35B-A3B shape valid");
    require(qwen4::pk_moe_shapes_ok(2048, 512, 2048, 8, 16), "M=16 valid");
    require(!qwen4::pk_moe_shapes_ok(2048, 512, 2048, 8, 17), "M=17 rejected");
    require(!qwen4::pk_moe_shapes_ok(2048, 640, 2048, 8, 8), "non-256 ff_dim rejected");
}

} // namespace

int main() {
    test_host_checks();

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("qwen4_pk_moe_test: host checks OK (no CUDA device, skipping GPU tests)\n");
        return 77;
    }
    int coop = 0, major = 0;
    check(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, 0), "query cooperative launch");
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), "query cc_major");
    if (!coop || major < 7) {
        std::printf("qwen4_pk_moe_test: host checks OK (device lacks cooperative launch / sm_70+, skipping)\n");
        return 77;
    }

    for (int M : {1, 2, 3, 4, 8, 16}) {
        run_pair_case<qwen4::QUANT_Q4_K, qwen4::QUANT_Q4_K>("Q4_K", M, false, false, true, M == 8);
    }
    run_pair_case<qwen4::QUANT_Q4_K, qwen4::QUANT_Q4_K>("Q4_K_fused_slot", 4, true, true, true, false);
    run_pair_case<qwen4::QUANT_Q4_K, qwen4::QUANT_Q4_K>("Q4_K_no_shexp", 2, false, false, false, false);
    run_pair_case<qwen4::QUANT_IQ4_XS, qwen4::QUANT_IQ4_XS>("IQ4_XS", 8, true, false, true, true);
    run_pair_case<qwen4::QUANT_IQ3_XXS, qwen4::QUANT_IQ3_XXS>("IQ3_XXS", 8, false, false, true, false);
    run_pair_case<qwen4::QUANT_IQ3_S, qwen4::QUANT_IQ3_S>("IQ3_S", 4, false, false, true, false);
    run_pair_case<qwen4::QUANT_IQ2_XXS, qwen4::QUANT_IQ2_XXS>("IQ2_XXS", 4, false, false, true, false);
    run_pair_case<qwen4::QUANT_IQ1_M, qwen4::QUANT_IQ1_M>("IQ1_M", 4, false, false, true, false);
    run_pair_case<qwen4::QUANT_IQ3_XXS, qwen4::QUANT_Q4_K>("IQ3_XXS+Q4_K", 8, false, false, true, false);
    run_pair_case<qwen4::QUANT_IQ2_XXS, qwen4::QUANT_IQ4_XS>("IQ2_XXS+IQ4_XS", 16, true, false, true, false);

    std::printf("qwen4_pk_moe_test: OK\n");
    return 0;
}

#else
int main() { return 77; }
#endif
