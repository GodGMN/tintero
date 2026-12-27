// Called from the staged HIP engine, with its active stream and live inputs.
#pragma once
#include "tiles_kernels.cuh"
#include <chrono>
#include <thread>
#include <map>
#include <set>
#include <tuple>

namespace nemo::tiles {
using iq_trial::ok;
constexpr int probe_flag = 512, k_flag = 64, score_flag = 128, select_flag = 256;
constexpr int rounds = 6;
using Key = std::tuple<int,int,int,int>; // family, batch, K or bucket, rows
std::map<Key,std::vector<double>> costs;
std::map<Key,int> plan;
std::set<std::pair<int,int>> sampled;
std::ofstream log;
hipEvent_t start, stop;
void* reference = nullptr;
unsigned* errors = nullptr;
constexpr int capacity = 2048*40960;

void setup(bool replay) {
    if (replay) {
        std::ifstream f("plan.txt");
        int kind, batch, k, rows, id;
        while (f >> kind >> batch >> k >> rows >> id) plan[{kind,batch,k,rows}] = id;
        if (!f.eof() || plan.empty()) throw std::runtime_error("invalid tile plan");
        return;
    }
    ok(hipMalloc(&reference, size_t(capacity)*4));
    ok(hipMalloc(&errors, 4));
    ok(hipEventCreate(&start));
    ok(hipEventCreate(&stop));
    log.open("probe.csv");
    log.precision(10);
    log << "kind,batch,k,rows,pos,stride,n,items,id,mismatch,t0,t1,t2,t3,t4,t5\n";
}

void freeze() {
    ok(hipDeviceSynchronize());
    ok(hipFree(reference)); ok(hipFree(errors));
    ok(hipEventDestroy(start)); ok(hipEventDestroy(stop));
    log.close();
    std::ofstream out("plan.txt");
    for (const auto& [key, ms] : costs) {
        int best = int(std::min_element(ms.begin(),ms.end()) - ms.begin());
        if (ms[best] >= .98*ms[0]) best = 0;
        plan[key] = best;
        const auto [kind,batch,k,rows] = key;
        out << kind << ' ' << batch << ' ' << k << ' ' << rows << ' ' << best << '\n';
    }
    out.close();
    if (!log || !out || plan.empty()) throw std::runtime_error("missing calibration");
}

__global__ void compare(const unsigned* a, const unsigned* b, int n, unsigned* changed) {
    unsigned local = 0;
    for (int i = blockIdx.x*256+threadIdx.x; i < n; i += gridDim.x*256)
        local += a[i]!=b[i];
    if (local) atomicAdd(changed, local);
}

template<int M, class T, class Launch>
void probe(Key key, int pos, int stride, int n, int items, T* dst, hipStream_t stream, Launch launch) {
    static_assert(sizeof(T)==4);
    if (items <= 0 || items > capacity) throw std::runtime_error("probe capacity");
    const auto [kind,batch,k,rows] = key;
    auto& totals = costs[key];
    if (totals.empty()) totals.resize(M);
    const size_t bytes = size_t(items)*4;
    // Keep causal padding identical for sparse scores. Poison all other outputs.
    ok(hipMemsetAsync(reference, 0xff, bytes, stream));
    launch(0, static_cast<T*>(reference));
    unsigned changes[M]{};
    for (int i=0; i<M; ++i) {
        ok(hipMemsetAsync(dst, kind==1 ? 0xff : 0xa5, bytes, stream));
        launch(i,dst);
        ok(hipMemsetAsync(errors,0,4,stream));
        compare<<<1024,256,0,stream>>>(static_cast<unsigned*>(reference),
            reinterpret_cast<unsigned*>(dst),items,errors);
        ok(hipMemcpyAsync(&changes[i],errors,4,hipMemcpyDeviceToHost,stream));
        ok(hipStreamSynchronize(stream));
        // Break up sustained repeats of the same high-load kernel.
        // All waits are outside the HIP event intervals and the real trials.
        std::this_thread::sleep_for(std::chrono::milliseconds(6));
        if (changes[i] && !i) throw std::runtime_error("unstable control");
    }
    float ms[M][rounds];
    for (int r=0; r<rounds; ++r) for (int j=0; j<M; ++j) {
        const int i = ((r/2)*(M/3+1)+(r%2 ? M-1-j : j))%M;
        ok(hipEventRecord(start,stream));
        launch(i,dst);
        ok(hipEventRecord(stop,stream));
        ok(hipEventSynchronize(stop));
        ok(hipEventElapsedTime(&ms[i][r],start,stop));
        if (j%3==2 || j==M-1) std::this_thread::sleep_for(std::chrono::milliseconds(kind==1 ? 12 : 4));
    }
    for (int i=0; i<M; ++i) {
        log << kind << ',' << batch << ',' << k << ',' << rows << ',' << pos << ',' << stride
            << ',' << n << ',' << items << ',' << i << ',' << changes[i];
        for (auto v:ms[i]) log << ',' << v;
        log << '\n';
        std::sort(ms[i],ms[i]+rounds);
        totals[i] += changes[i] ? INFINITY : (double(ms[i][2])+ms[i][3])*.5;
    }
    log.flush();
    // Only the unmodified output may propagate into later layers.
    ok(hipMemcpyAsync(dst,reference,bytes,hipMemcpyDeviceToDevice,stream));
}

void dense(const uint8_t* w, int cols, int rows, const int8_t* x, const half* scales,
           float* y, int n, const float2* f, hipStream_t stream) {
    const Key key{0,n,cols,rows};
    auto launch = [&](int id, float* dst) {
        auto tile = [&]<int X,int Y,int U,bool Flip=false,int K=0,int Step=256>() {
            if (n%(X*16) || rows%(Y*16) || (K && K!=cols))
                throw std::runtime_error("incomplete wave");
            const int a = (n+32*X-1)/(32*X), b = (rows+32*Y-1)/(32*Y);
            k16_shape<X,Y,U,Flip,K,Step><<<dim3(Flip?b:a,Flip?a:b),dim3(32,4),0,stream>>>(
                w,cols,rows,x,scales,dst,n,f);
        };
        switch (id) {
        case 0:
            q6_unroll<4><<<dim3((n+63)/64,(rows+63)/64),dim3(32,4),0,stream>>>(
                w,cols,rows,x,scales,dst,n,f);
            break;
        case 1: tile.template operator()<2,2,4>(); break;
        case 2: tile.template operator()<2,2,4,true>(); break;
        case 3: tile.template operator()<2,2,8>(); break;
        case 4: tile.template operator()<1,2,4>(); break;
        case 5: tile.template operator()<2,1,4>(); break;
        case 6: tile.template operator()<1,4,4>(); break;
        case 7: tile.template operator()<4,1,4>(); break;
        case 8: tile.template operator()<2,4,2>(); break;
        case 9: tile.template operator()<4,2,2>(); break;
        case 10: tile.template operator()<2,4,4>(); break;
        case 11: tile.template operator()<4,2,4>(); break;
        case 12: tile.template operator()<2,2,4,false,0,128>(); break;
        case 13: tile.template operator()<2,4,4,false,0,128>(); break;
        case 14: tile.template operator()<2,2,4,false,3072>(); break;
        case 15: tile.template operator()<2,2,4,false,3072,128>(); break;
        default: throw std::runtime_error("K16 variant");
        }
    };
    if ((profile_mask & probe_flag) && !costs.contains(key) && (n==2048 || n==512)
        && rows%64==0 && size_t(n)*rows<=capacity) {
        if (cols==3072) probe<16>(key,0,0,n,n*rows,y,stream,launch);
        else probe<14>(key,0,0,n,n*rows,y,stream,launch);
    } else launch((profile_mask & k_flag) && plan.contains(key) ? plan.at(key) : 0,y);
}

void sparse(const float* q, const float* weights, const half* kv, float* scores, int* indices,
            int pos, int visible, int count, int batch, hipStream_t stream) {
    const int bucket = visible<=16384 ? 1 : visible<=40960 ? 2 : 3;
    const Key scoring{1,batch,bucket,0}, picking{2,batch,bucket,0};
    const bool sample = (profile_mask & probe_flag) &&
        (visible==8192 || visible==16384 || visible==24576 || visible==38912 ||
         visible==49152 || visible==61440 || visible==61952) &&
        sampled.emplace(visible,pos).second;
    auto score = [&](int id, float* dst) {
        auto run = [&]<int Tile, int Layout, int Threads=64>() {
            auto* view = reinterpret_cast<half*>(iq_trial::scratch.packed);
            if constexpr (Layout!=0) {
                keys_view<Layout==2><<<dim3((visible+31)/32,4),dim3(32,8),0,stream>>>(kv,view,visible);
            }
            const dim3 grid((pos+count+Threads-1)/Threads,(count+Tile-1)/Tile);
            index_tile<Tile,Layout><<<grid,Threads,0,stream>>>(
                q,weights,Layout ? view : kv,dst,pos,visible,count);
        };
        switch (id) {
        case 0: score_index_tile(q,weights,kv,dst,pos,visible,count,stream); break;
        case 1: run.template operator()<4,0>(); break;
        case 2: run.template operator()<6,0>(); break;
        case 3: run.template operator()<8,0>(); break;
        case 4: run.template operator()<12,0>(); break;
        case 5: run.template operator()<6,1>(); break;
        case 6: run.template operator()<4,2>(); break;
        case 7: run.template operator()<6,2>(); break;
        case 8: run.template operator()<8,2>(); break;
        case 9: run.template operator()<12,2>(); break;
        case 10: run.template operator()<8,2,128>(); break;
        case 11: run.template operator()<8,0,128>(); break;
        default: throw std::runtime_error("score variant");
        }
    };
    if (sample) probe<12>(scoring,pos,visible,count,count*visible,scores,stream,score);
    else score((profile_mask & score_flag) ? plan.at(scoring) : 0,scores);
    auto pick = [&](int id, int* dst) {
        switch (id) {
        case 0: select_keys(scores,dst,pos,visible,count,stream); break;
        case 1: index_radix<1><<<count,1024,0,stream>>>(scores,dst,pos,visible); break;
        case 2: index_radix<2><<<count,1024,0,stream>>>(scores,dst,pos,visible); break;
        case 3: index_radix<4><<<count,1024,0,stream>>>(scores,dst,pos,visible); break;
        default: throw std::runtime_error("selection variant");
        }
    };
    if (sample) probe<4>(picking,pos,visible,count,count*index_limit,indices,stream,pick);
    else pick((profile_mask & select_flag) ? plan.at(picking) : 0,indices);
}
} // namespace nemo::tiles

namespace nemo::tiles {
// Independent CPU oracles. Ties straddle the 2,048th position, both
// within and across 16k compaction passes. Rows have different lengths.
void test_ties() {
    constexpr int stride = 65536, count = 4;
    std::vector<float> scores(stride*count);
    for (int j = 0; j < stride; ++j) {
        scores[stride+j] = float((j*13)%7-3);
        scores[2*stride+j] = j%32==0 ? 1.f : -1.f;
        scores[3*stride+j] = float((j*47)%13331)/8192.f-1.f;
    }
    int* dst = reinterpret_cast<int*>(iq_trial::scratch.packed);
    std::vector<int> got(count*index_limit);
    ok(hipMemcpy(reference,scores.data(),scores.size()*4,hipMemcpyHostToDevice));
    for (const int pos: {2048, 16383, 32767, stride-count}) {
        std::vector<int> expected;
        for (int r = 0; r < count; ++r) {
            std::vector<int> ids(pos+r+1);
            for (int j = 0; j <= pos+r; ++j) ids[j] = j;
            std::stable_sort(ids.begin(),ids.end(),[&](int a, int b) {
                return scores[r*stride+a]>scores[r*stride+b];
            });
            ids.resize(index_limit);
            std::sort(ids.begin(),ids.end());
            expected.insert(expected.end(),ids.begin(),ids.end());
        }
        auto test = [&]<int N>() {
            ok(hipMemset(dst,255,got.size()*4));
            if constexpr (!N) select_keys(static_cast<float*>(reference),dst,pos,stride,count);
            else index_radix<N><<<count,1024>>>(static_cast<float*>(reference),dst,pos,stride);
            ok(hipMemcpy(got.data(),dst,got.size()*4,hipMemcpyDeviceToHost));
            if (got!=expected) throw std::runtime_error("tie or position mismatch");
        };
        test.template operator()<0>();
        test.template operator()<1>();
        test.template operator()<2>();
        test.template operator()<4>();
    }
    std::fprintf(stderr,"64 selection tests matched stable CPU ranking\n");
}
} // namespace nemo::tiles
