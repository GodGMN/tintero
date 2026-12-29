// Single-device, single-engine study. All timers and checks run on a
// separate calibration prompt, before the held-out end-to-end trials.
#pragma once
#include "iq_tiles.cuh"
#include <fstream>
#include <array>
#include <cmath>

namespace nemo::iq_trial {
constexpr int methods = 10, exact_count = 6, rounds = 4;
struct Stats { float mismatch, error, norm, bad; };

__global__ void compare(const float* a, const float* b, int n, Stats* out) {
    float mismatch = 0, error = 0, norm = 0, bad = 0;
    for (int i = blockIdx.x*256 + threadIdx.x; i < n; i += gridDim.x*256) {
        const float u = a[i], v = b[i], d = u-v;
        mismatch += __float_as_uint(u) != __float_as_uint(v);
        bad += !isfinite(u) || !isfinite(v);
        error += d*d;
        norm += u*u;
    }
    const Stats s{sum_block(mismatch), sum_block(error), sum_block(norm), sum_block(bad)};
    if (!threadIdx.x) out[blockIdx.x] = s;
}

inline void ok(hipError_t err) {
    if (err != hipSuccess) throw std::runtime_error(hipGetErrorString(err));
}
constexpr int blocks = 1024;
struct Scratch {
    int8_t* packed = nullptr;
    half* ds = nullptr;
    float* reference = nullptr;
    Stats* stats = nullptr;
    hipEvent_t start{}, stop{};
    std::ofstream log;
    void allocate() {
        constexpr size_t routes = 2048*selected;
        constexpr size_t bytes = (routes+experts*15)*hidden;
        ok(hipMalloc(&packed, bytes));
        ok(hipMalloc(&ds, bytes/32*sizeof(half)));
        ok(hipMalloc(&reference, routes*hidden*sizeof(float)));
        ok(hipMalloc(&stats, blocks*sizeof(Stats)));
        ok(hipEventCreate(&start));
        ok(hipEventCreate(&stop));
        log.open("iq.csv");
        log << "batch,layer,dir,type,groups,short,work,variant,changed,rel_l2,t0,t1,t2,t3\n";
        log.precision(9);
    }
    void release() {
        ok(hipFree(packed)); ok(hipFree(ds)); ok(hipFree(stats));
        ok(hipEventDestroy(start)); ok(hipEventDestroy(stop));
        log.close();
        if (!log) throw std::runtime_error("IQ CSV write failed");
    }
} scratch;

struct Score {
    double ms[methods]{};
    int strict = 0, fast = 0;
} scores[2][2][3];
char arm = 'A';
int calls = 0;

void begin(char mode) {
    if (arm == 'T' || arm == 'U') {
        if (calls != 56) throw std::runtime_error("unexpected IQ projection count");
        for (auto& dir : scores[arm=='U']) for (auto& s : dir) {
            for (int i = 1; i < methods; ++i) {
                if (i < exact_count && s.ms[i] < s.ms[s.strict]) s.strict = i;
                if (s.ms[i] < s.ms[s.fast]) s.fast = i;
            }
            if (s.ms[s.strict] >= .98*s.ms[0]) s.strict = 0;
            if (s.ms[s.fast] >= .98*s.ms[0]) s.fast = 0;
        }
        if (arm == 'U') { ok(hipFree(scratch.reference)); scratch.reference = nullptr; }
    }
    if (mode == 'T') scratch.allocate();
    calls = 0;
    arm = mode;
}

void finish() { scratch.release(); }

template<int Type, int Cols>
void dispatch(const Projections& mv, float* y, int count,
              const uint8_t* const* routes, const int* groups, int id) {
    constexpr int rows = Cols == latent ? hidden : latent;
    const int tiles = std::min(count, (count+experts*15)/16);
    if (!id) {
        mv.project_routes<16,Cols>(Type, y, count, routes, groups);
        return;
    }
    auto launch = [&]<int Waves, bool Packed, bool Loop, bool Merge = false>() {
        // The production weight arena aliases w.up and cannot hold this.
        auto* buf = scratch.packed;
        auto* ds = scratch.ds;
        if constexpr (Packed) {
            gather<Cols><<<dim3(Cols/256,tiles),dim3(32,16),0,mv.stream>>>(
                groups, mv.q, mv.scales, buf, ds);
        }
        if constexpr (Waves == 1) {
            full_dot<Type,Cols,Packed><<<dim3(rows/16,tiles),32,0,mv.stream>>>(
                groups, routes, Packed ? buf : mv.q, Packed ? ds : mv.scales, y);
        } else {
            const dim3 grid(rows/16, Loop ? std::min(256, tiles) : tiles);
            partials<Type,Cols,Waves,Packed,Loop,Merge><<<grid,dim3(32,Waves),0,mv.stream>>>(
                groups, routes, mv.q, mv.scales, y, buf, ds);
        }
    };
    switch (id) {
        case 1: launch.template operator()<4,false,false>(); break;
        case 2: launch.template operator()<4,false,true>(); break;
        case 3: launch.template operator()<4,true,false>(); break;
        case 4: launch.template operator()<8,false,false>(); break;
        case 5: launch.template operator()<8,true,false>(); break;
        case 6: launch.template operator()<1,false,false>(); break;
        case 7: launch.template operator()<1,true,false>(); break;
        case 8: launch.template operator()<4,false,false,true>(); break;
        case 9: launch.template operator()<4,true,false,true>(); break;
        default: throw std::runtime_error("IQ method");
    }
}

template<int Cols>
void project(const Projections& mv, int type, float* y, int count,
             const uint8_t* const* routes, const int* groups) {
    constexpr int rows = Cols == latent ? hidden : latent;
    constexpr bool down = Cols == hidden;
    const int batch = count/selected;
    const int n = rows*count;
    if (type < 16 || type > 18) throw std::runtime_error("unexpected IQ type");
    auto& score = scores[batch==2048][down][type-16];
    auto run = [&](int id, float* dst) {
        if (type == 16) dispatch<16,Cols>(mv, dst, count, routes, groups, id);
        if (type == 17) dispatch<17,Cols>(mv, dst, count, routes, groups, id);
        if (type == 18) dispatch<18,Cols>(mv, dst, count, routes, groups, id);
    };
    if (arm != 'T' && arm != 'U') {
        const bool fast = arm == 'I' || arm == 'J', strict = arm == 'E' || arm == 'F';
        const bool calibrated = batch == 512 || batch == 2048;
        run(!calibrated ? 0 : fast ? score.fast : strict ? score.strict : 0, y);
        return;
    }
    if (batch != (arm=='U' ? 2048 : 512) || calls%2 != int(down))
        throw std::runtime_error("incorrect calibration order");
    const int layer = calls++/2;
    std::vector<int> schedule(1+count+experts*15);
    ok(hipMemcpyAsync(schedule.data(), groups, schedule.size()*sizeof(int), hipMemcpyDeviceToHost, mv.stream));
    ok(hipStreamSynchronize(mv.stream));
    const int tiles = schedule[0];
    if (tiles <= 0 || tiles*16 > count+experts*15) throw std::runtime_error("tile count");
    std::vector<int> hits(count);
    int tails = 0, work = 0;
    for (int g = 0; g < tiles; ++g) {
        int live = 0;
        for (int j = 0; j < 16; ++j) {
            const int slot = schedule[1+g*16+j];
            if (slot == -1) continue;
            if (slot < 0 || slot >= count || ++hits[slot] != 1 || j != live++)
                throw std::runtime_error("invalid route or padding");
        }
        if (!live) throw std::runtime_error("empty tile");
        tails += live <= 4;
        work += live <= 2 ? live : live <= 4 ? 4 : 16;
    }
    if (std::count(hits.begin(), hits.end(), 1) != count) throw std::runtime_error("missing route");
    auto& w = scratch;
    run(0, w.reference);
    long long changed[methods]{};
    double rel[methods]{};
    float times[methods][rounds];
    for (int i = 0; i < methods; ++i) {
        ok(hipMemsetAsync(y, 255, n*sizeof(float), mv.stream));
        run(i, y);
        compare<<<blocks,256,0,mv.stream>>>(w.reference, y, n, w.stats);
        std::array<Stats, blocks> host;
        ok(hipMemcpyAsync(host.data(), w.stats, sizeof(host), hipMemcpyDeviceToHost, mv.stream));
        ok(hipStreamSynchronize(mv.stream));
        double err = 0, norm = 0;
        for (auto s : host) {
            changed[i] += static_cast<long long>(s.mismatch);
            if (s.bad) throw std::runtime_error("nonfinite IQ output");
            err += s.error; norm += s.norm;
        }
        rel[i] = std::sqrt(err/norm);
        if ((i < exact_count && changed[i]) || !(rel[i] < 1e-5)) {
            std::fprintf(stderr, "IQ failed layer %d method %d changes %lld rel %.8g\n",
                         layer, i, changed[i], rel[i]);
            throw std::runtime_error("IQ parity");
        }
    }
    for (int r = 0; r < rounds; ++r) for (int k = 0; k < methods; ++k) {
        const int i = (layer + (r/2)*5 + (r%2 ? methods-1-k : k)) % methods;
        ok(hipEventRecord(w.start, mv.stream));
        run(i, y);
        ok(hipEventRecord(w.stop, mv.stream));
        ok(hipEventSynchronize(w.stop));
        ok(hipEventElapsedTime(&times[i][r], w.start, w.stop));
    }
    for (int i = 0; i < methods; ++i) {
        w.log << batch << ',' << layer << ',' << (down ? "down" : "up") << ',' << type
              << ',' << tiles << ',' << tails << ',' << work << ',' << i << ','
              << changed[i] << ',' << rel[i];
        for (float t : times[i]) w.log << ',' << t;
        w.log << '\n';
        std::sort(times[i], times[i]+rounds);
        score.ms[i] += .5*(times[i][1]+times[i][2]);
    }
    w.log.flush();
    // Only the native result advances the calibration sequence.
    ok(hipMemcpyAsync(y, w.reference, n*sizeof(float), hipMemcpyDeviceToDevice, mv.stream));
}
} // namespace nemo::iq_trial
