// Host (AVX2 + FMA) evaluation of routed MoE experts from GGUF blocks. See cpu_experts.hpp.
#include "cpu_experts.hpp"

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

namespace qwen4::cpu {
namespace {

enum : uint32_t { T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_IQ4_XS = 23 };

inline float half_at(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}

inline int block_bytes(uint32_t type) {
    switch (type) {
        case T_Q4_K: return 144;
        case T_Q5_K: return 176;
        case T_Q6_K: return 210;
        case T_IQ4_XS: return 136;
        default: return 0;
    }
}

// One 32-weight sub-block: 32 signed bytes q and w[i] = a(half) * q[i] - b, where a0 scales q[0..15]
// and a1 scales q[16..31].
struct Sub {
    __m256i q;
    float a0, a1, b;
};

struct BlockHead {
    float d = 0.0f, dmin = 0.0f;
};

inline BlockHead head_of(uint32_t type, const uint8_t* blk) {
    switch (type) {
        case T_Q4_K:
        case T_Q5_K: return {half_at(blk), half_at(blk + 2)};
        case T_Q6_K: return {half_at(blk + 208), 0.0f};
        default: return {half_at(blk), 0.0f};   // IQ4_XS
    }
}

inline Sub sub_q4k_q5k(const uint8_t* blk, int g, BlockHead h, bool q5) {
    const uint8_t* sc = blk + 4;
    int s, m;
    if (g < 4) {
        s = sc[g] & 63;
        m = sc[g + 4] & 63;
    } else {
        s = (sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4);
        m = (sc[g + 4] >> 4) | ((sc[g] >> 6) << 4);
    }
    const uint8_t* qs = blk + (q5 ? 48 : 16) + 32 * (g / 2);
    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs));
    if (g & 1) v = _mm256_srli_epi16(v, 4);
    v = _mm256_and_si256(v, _mm256_set1_epi8(0x0F));
    if (q5) {
        const __m256i hb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 16));
        const __m256i bit = _mm256_set1_epi8(static_cast<char>(1 << g));
        const __m256i has = _mm256_cmpeq_epi8(_mm256_and_si256(hb, bit), bit);
        v = _mm256_or_si256(v, _mm256_and_si256(has, _mm256_set1_epi8(16)));
    }
    const float ds = h.d * static_cast<float>(s);
    return {v, ds, ds, h.dmin * static_cast<float>(m)};
}

inline Sub sub_q6k(const uint8_t* blk, int g, BlockHead h) {
    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 64 * (g / 4) + 32 * (g % 2)));
    if ((g % 4) / 2) v = _mm256_srli_epi16(v, 4);
    v = _mm256_and_si256(v, _mm256_set1_epi8(0x0F));
    __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 128 + 32 * (g / 4)));
    hi = _mm256_srl_epi16(hi, _mm_cvtsi32_si128(2 * (g % 4)));
    hi = _mm256_and_si256(hi, _mm256_set1_epi8(0x03));
    v = _mm256_or_si256(v, _mm256_slli_epi16(hi, 4));
    v = _mm256_sub_epi8(v, _mm256_set1_epi8(32));
    const float a0 = h.d * static_cast<float>(static_cast<int8_t>(blk[192 + 2 * g]));
    const float a1 = h.d * static_cast<float>(static_cast<int8_t>(blk[192 + 2 * g + 1]));
    return {v, a0, a1, 0.0f};
}

inline Sub sub_iq4xs(const uint8_t* blk, int ib, BlockHead h) {
    alignas(16) static const int8_t kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                                   1, 13, 25, 38, 53, 69, 89, 113};
    const uint32_t sh = uint32_t(blk[2]) | (uint32_t(blk[3]) << 8);
    const int ls = ((blk[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (int((sh >> (2 * ib)) & 3u) << 4);
    const float dl = h.d * static_cast<float>(ls - 32);
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 8 + 16 * ib));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i table = _mm_load_si128(reinterpret_cast<const __m128i*>(kIQ4NL));
    const __m128i lo = _mm_shuffle_epi8(table, _mm_and_si128(raw, mask));
    const __m128i hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(raw, 4), mask));
    return {_mm256_set_m128i(hi, lo), dl, dl, 0.0f};
}

inline Sub sub_of(uint32_t type, const uint8_t* blk, int g, BlockHead h) {
    switch (type) {
        case T_Q4_K: return sub_q4k_q5k(blk, g, h, false);
        case T_Q5_K: return sub_q4k_q5k(blk, g, h, true);
        case T_Q6_K: return sub_q6k(blk, g, h);
        default: return sub_iq4xs(blk, g, h);
    }
}

inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

inline __m256 bytes8_to_ps(__m128i b) { return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)); }

template <uint32_t TYPE>
void matvec_rows_t(const uint8_t* w, size_t rb, int K, int r0, int r1,
                   const float* const* x, const float* const* xsum32, int nt, float* const* y) {
    const int nb = K / 256;
    const int bb = block_bytes(TYPE);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + size_t(r) * rb;
        __m256 acc[kMaxTokens];
        float off[kMaxTokens];
        for (int t = 0; t < nt; ++t) {
            acc[t] = _mm256_setzero_ps();
            off[t] = 0.0f;
        }
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + size_t(b) * bb;
            const BlockHead h = head_of(TYPE, blk);
            for (int g = 0; g < 8; ++g) {
                const Sub s = sub_of(TYPE, blk, g, h);
                const __m128i lo = _mm256_castsi256_si128(s.q);
                const __m128i hi = _mm256_extracti128_si256(s.q, 1);
                const __m256 q0 = bytes8_to_ps(lo);
                const __m256 q1 = bytes8_to_ps(_mm_srli_si128(lo, 8));
                const __m256 q2 = bytes8_to_ps(hi);
                const __m256 q3 = bytes8_to_ps(_mm_srli_si128(hi, 8));
                const __m256 a0 = _mm256_set1_ps(s.a0);
                const __m256 a1 = _mm256_set1_ps(s.a1);
                const int k0 = b * 256 + g * 32;
                for (int t = 0; t < nt; ++t) {
                    const float* xp = x[t] + k0;
                    __m256 s0 = _mm256_mul_ps(q0, _mm256_loadu_ps(xp));
                    s0 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xp + 8), s0);
                    __m256 s1 = _mm256_mul_ps(q2, _mm256_loadu_ps(xp + 16));
                    s1 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xp + 24), s1);
                    acc[t] = _mm256_fmadd_ps(a0, s0, acc[t]);
                    acc[t] = _mm256_fmadd_ps(a1, s1, acc[t]);
                    if (TYPE == T_Q4_K || TYPE == T_Q5_K) off[t] += s.b * xsum32[t][k0 >> 5];
                }
            }
        }
        for (int t = 0; t < nt; ++t) y[t][r] = hsum(acc[t]) - off[t];
    }
}

// Worker threads that stay awake between calls. A decode step calls run_layer once per MoE layer with
// about 0.3 ms of GPU work in between: threads that sleep in that gap (an OpenMP team with the default
// wait policy) cost more to wake than the experts cost to compute. Workers here spin for `spin_us`
// after the last call and only then block.
class SpinPool {
public:
    ~SpinPool() {
        stop_.store(true);
        wake_.fetch_add(1);
        wake_.notify_all();
        for (auto& t : workers_) t.join();
    }

    void resize(int threads) {
        const int want = std::max(0, threads - 1);   // the caller works too
        if (static_cast<int>(workers_.size()) >= want) return;
        for (int i = static_cast<int>(workers_.size()); i < want; ++i) workers_.emplace_back([this] { loop(); });
    }

    void set_spin_us(int us) { spin_us_.store(us, std::memory_order_relaxed); }

    template <class F>
    void run(int n, F&& f) {
        if (n <= 0) return;
        struct Thunk {
            static void call(void* ctx, int i) { (*static_cast<F*>(ctx))(i); }
        };
        fn_ = &Thunk::call;
        ctx_ = &f;
        finished_.store(0, std::memory_order_relaxed);
        // gen | count | next: a worker claims task `next` with one compare-exchange, so a claim always
        // belongs to the call that published it, and fn_/ctx_ outlive every claimed task.
        const uint64_t gen = (ticket_.load(std::memory_order_relaxed) >> 40) + 1;
        ticket_.store((gen << 40) | (uint64_t(n) << 20), std::memory_order_release);
        wake_.fetch_add(1, std::memory_order_release);
        if (sleepers_.load(std::memory_order_acquire) > 0) wake_.notify_all();
        work();
        while (finished_.load(std::memory_order_acquire) < n) _mm_pause();
    }

private:
    bool work() {
        bool did = false;
        for (;;) {
            uint64_t t = ticket_.load(std::memory_order_acquire);
            const uint32_t next = uint32_t(t & 0xFFFFF), count = uint32_t((t >> 20) & 0xFFFFF);
            if (next >= count) return did;
            if (!ticket_.compare_exchange_weak(t, t + 1, std::memory_order_acq_rel)) continue;
            fn_(ctx_, static_cast<int>(next));
            finished_.fetch_add(1, std::memory_order_release);
            did = true;
        }
    }

    void loop() {
        auto idle_since = std::chrono::steady_clock::now();
        unsigned spins = 0;
        while (!stop_.load(std::memory_order_relaxed)) {
            if (work()) {
                idle_since = std::chrono::steady_clock::now();
                spins = 0;
                continue;
            }
            _mm_pause();
            if ((++spins & 255) != 0) continue;
            if (std::chrono::steady_clock::now() - idle_since < std::chrono::microseconds(spin_us_.load(std::memory_order_relaxed))) continue;
            const uint32_t w = wake_.load(std::memory_order_acquire);
            sleepers_.fetch_add(1, std::memory_order_acq_rel);
            const uint64_t t = ticket_.load(std::memory_order_acquire);
            if ((t & 0xFFFFF) >= ((t >> 20) & 0xFFFFF) && !stop_.load()) wake_.wait(w);
            sleepers_.fetch_sub(1, std::memory_order_acq_rel);
            idle_since = std::chrono::steady_clock::now();
        }
    }

    std::vector<std::thread> workers_;
    std::atomic<uint64_t> ticket_{0};
    std::atomic<int> finished_{0};
    std::atomic<uint32_t> wake_{0};
    std::atomic<int> sleepers_{0};
    std::atomic<bool> stop_{false};
    void (*fn_)(void*, int) = nullptr;
    void* ctx_ = nullptr;
    std::atomic<int> spin_us_{2000};
};

SpinPool& pool() {
    static SpinPool p;
    return p;
}

}  // namespace

bool supported(uint32_t t) { return t == T_Q4_K || t == T_Q5_K || t == T_Q6_K || t == T_IQ4_XS; }

size_t row_bytes(uint32_t t, int K) { return size_t(K / 256) * size_t(block_bytes(t)); }

void dequant_row_scalar(uint32_t type, const uint8_t* row, int K, float* dst) {
    static constexpr int8_t kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + size_t(b) * block_bytes(type);
        if (type == T_Q4_K || type == T_Q5_K) {
            const bool is_q5 = type == T_Q5_K;
            const float d = half_at(blk), dmin = half_at(blk + 2);
            const uint8_t* sc = blk + 4;
            for (int g = 0; g < 8; ++g) {
                int s, m;
                if (g < 4) {
                    s = sc[g] & 63;
                    m = sc[g + 4] & 63;
                } else {
                    s = (sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4);
                    m = (sc[g + 4] >> 4) | ((sc[g] >> 6) << 4);
                }
                const uint8_t* qs = blk + (is_q5 ? 48 : 16) + 32 * (g / 2);
                for (int lane = 0; lane < 32; ++lane) {
                    int q = (qs[lane] >> (4 * (g & 1))) & 15;
                    if (is_q5) q |= ((blk[16 + lane] >> g) & 1) << 4;
                    dst[b * 256 + g * 32 + lane] = d * s * q - dmin * m;
                }
            }
        } else if (type == T_Q6_K) {
            const float d = half_at(blk + 208);
            for (int g = 0; g < 8; ++g) {
                for (int lane = 0; lane < 32; ++lane) {
                    const int packed = blk[64 * (g / 4) + 32 * (g % 2) + lane];
                    const int low = (packed >> (4 * ((g % 4) / 2))) & 15;
                    const int high = (blk[128 + 32 * (g / 4) + lane] >> (2 * (g % 4))) & 3;
                    const int8_t sc = static_cast<int8_t>(blk[192 + 2 * g + lane / 16]);
                    dst[b * 256 + g * 32 + lane] = d * sc * ((low | (high << 4)) - 32);
                }
            }
        } else {
            const float d = half_at(blk);
            const uint32_t sh = uint32_t(blk[2]) | (uint32_t(blk[3]) << 8);
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((blk[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (int((sh >> (2 * ib)) & 3u) << 4);
                const float dl = d * static_cast<float>(ls - 32);
                const uint8_t* qs = blk + 8 + 16 * ib;
                for (int j = 0; j < 16; ++j) {
                    dst[b * 256 + ib * 32 + j] = dl * static_cast<float>(kIQ4NL[qs[j] & 15]);
                    dst[b * 256 + ib * 32 + j + 16] = dl * static_cast<float>(kIQ4NL[qs[j] >> 4]);
                }
            }
        }
    }
}

void matvec_rows(uint32_t type, const uint8_t* w, size_t rb, int K, int r0, int r1,
                 const float* const* x, const float* const* xsum32, int nt, float* const* y) {
    switch (type) {
        case T_Q4_K: matvec_rows_t<T_Q4_K>(w, rb, K, r0, r1, x, xsum32, nt, y); break;
        case T_Q5_K: matvec_rows_t<T_Q5_K>(w, rb, K, r0, r1, x, xsum32, nt, y); break;
        case T_Q6_K: matvec_rows_t<T_Q6_K>(w, rb, K, r0, r1, x, xsum32, nt, y); break;
        default: matvec_rows_t<T_IQ4_XS>(w, rb, K, r0, r1, x, xsum32, nt, y); break;
    }
}

void block_sums32(const float* x, int K, float* out) {
    for (int i = 0; i < K / 32; ++i) {
        __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(x + i * 32), _mm256_loadu_ps(x + i * 32 + 8)),
                                 _mm256_add_ps(_mm256_loadu_ps(x + i * 32 + 16), _mm256_loadu_ps(x + i * 32 + 24)));
        out[i] = hsum(s);
    }
}

void run_layer(const LayerDesc& d, const ExpertJob* jobs, int n_jobs, const float* hidden, int M,
               float* parts, int threads, int spin_us) {
    if (n_jobs <= 0) return;
    const int W = d.width, F = d.ff;
    // The scheduler thread is the only caller, so these scratch buffers can be static.
    static std::vector<float> xsum, g, u, mid, msum;
    xsum.resize(size_t(M) * (W / 32));
    for (int m = 0; m < M; ++m) block_sums32(hidden + size_t(m) * W, W, xsum.data() + size_t(m) * (W / 32));
    const size_t per_job = size_t(kMaxTokens) * F;
    g.resize(size_t(n_jobs) * per_job);
    u.resize(size_t(n_jobs) * per_job);
    mid.resize(size_t(n_jobs) * per_job);
    msum.resize(size_t(n_jobs) * kMaxTokens * (F / 32));

    constexpr int kGateChunk = 64, kDownChunk = 256;
    const int gate_chunks = (F + kGateChunk - 1) / kGateChunk;
    const int down_chunks = (W + kDownChunk - 1) / kDownChunk;
    if (threads <= 0) threads = std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 16);
    SpinPool& P = pool();
    P.set_spin_us(spin_us);
    P.resize(threads);

    // Phase A: gate and up rows of every missed expert.
    P.run(n_jobs * gate_chunks * 2, [&](int task) {
        const int j = task / (gate_chunks * 2);
        const int rem = task % (gate_chunks * 2);
        const bool is_up = rem >= gate_chunks;
        const int c = is_up ? rem - gate_chunks : rem;
        const ExpertJob& job = jobs[j];
        const float* xs[kMaxTokens];
        const float* sums[kMaxTokens];
        float* ys[kMaxTokens];
        float* base = (is_up ? u.data() : g.data()) + size_t(j) * per_job;
        for (int t = 0; t < job.nt; ++t) {
            xs[t] = hidden + size_t(job.token[t]) * W;
            sums[t] = xsum.data() + size_t(job.token[t]) * (W / 32);
            ys[t] = base + size_t(t) * F;
        }
        const int r0 = c * kGateChunk, r1 = std::min(F, r0 + kGateChunk);
        if (is_up) matvec_rows(d.up_type, job.up, d.up_rb, W, r0, r1, xs, sums, job.nt, ys);
        else matvec_rows(d.gate_type, job.gate, d.gate_rb, W, r0, r1, xs, sums, job.nt, ys);
    });
    // SwiGLU, as the GPU kernels: (g * sigmoid(g)) * u.
    for (int j = 0; j < n_jobs; ++j) {
        for (int t = 0; t < jobs[j].nt; ++t) {
            const float* gp = g.data() + size_t(j) * per_job + size_t(t) * F;
            const float* up = u.data() + size_t(j) * per_job + size_t(t) * F;
            float* mp = mid.data() + size_t(j) * per_job + size_t(t) * F;
            for (int i = 0; i < F; ++i) mp[i] = (gp[i] * (1.0f / (1.0f + std::exp(-gp[i])))) * up[i];
            block_sums32(mp, F, msum.data() + (size_t(j) * kMaxTokens + t) * (F / 32));
        }
    }
    // Phase B: down rows, written straight into each routed slot's down_parts row.
    P.run(n_jobs * down_chunks, [&](int task) {
        const int j = task / down_chunks;
        const int c = task % down_chunks;
        const ExpertJob& job = jobs[j];
        const float* xs[kMaxTokens];
        const float* sums[kMaxTokens];
        float* ys[kMaxTokens];
        for (int t = 0; t < job.nt; ++t) {
            xs[t] = mid.data() + size_t(j) * per_job + size_t(t) * F;
            sums[t] = msum.data() + (size_t(j) * kMaxTokens + t) * (F / 32);
            ys[t] = parts + size_t(job.slot[t]) * W;
        }
        const int r0 = c * kDownChunk, r1 = std::min(W, r0 + kDownChunk);
        matvec_rows(d.down_type, job.down, d.down_rb, F, r0, r1, xs, sums, job.nt, ys);
    });
}

double self_check(uint32_t type, const uint8_t* w, size_t rb, int K, int rows) {
    std::vector<float> x(K), sums(K / 32), ref(K), y(rows);
    uint32_t seed = 12345u;
    for (int i = 0; i < K; ++i) {
        seed = seed * 1664525u + 1013904223u;
        x[i] = (static_cast<float>(seed >> 8) / 8388608.0f) - 1.0f;
    }
    block_sums32(x.data(), K, sums.data());
    const float* xs[1] = {x.data()};
    const float* ss[1] = {sums.data()};
    float* ys[1] = {y.data()};
    matvec_rows(type, w, rb, K, 0, rows, xs, ss, 1, ys);
    double worst = 0.0;
    for (int r = 0; r < rows; ++r) {
        dequant_row_scalar(type, w + size_t(r) * rb, K, ref.data());
        double acc = 0.0;
        for (int i = 0; i < K; ++i) acc += double(ref[i]) * double(x[i]);
        worst = std::max(worst, std::fabs(double(y[r]) - acc) / (std::fabs(acc) + 1e-3));
    }
    return worst;
}

}  // namespace qwen4::cpu
