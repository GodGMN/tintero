// Test the extracted IQ3 packing, reuse and scatter with real GGUF weights,
// deterministic synthetic activations and an independent scalar reference.
// No GPU. The two-pass wave model only emulates the integer WMMA operation.
#include "ik2/gguf_reader.hpp"
#include "ik2/ik2_iq_tables.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>

namespace {
constexpr int hidden = 4096, latent = 768, experts = 512;
template<int Type> constexpr int expert_block = 98;
using half = _Float16;
using WmmaBytes = std::array<int,2>;
using WmmaDots = std::array<int,8>;
constexpr uint32_t grid3[]{IK2_IQ3XXS_GRID};
struct Index { int x, y; } threadIdx, blockIdx;
int cursor;
int exclusive_count(int size) { int i = cursor; cursor += size; return i; }
float __half2float(half x) { return x; }
uint32_t load4(const uint8_t* p) { uint32_t v; std::memcpy(&v,p,4); return v; }
uint32_t permute(uint32_t hi, uint32_t lo, uint32_t selectors) {
    const uint64_t bytes = (uint64_t(hi)<<32) | lo;
    uint32_t out = 0;
    for (int i=0; i<4; ++i)
        out |= uint32_t((bytes>>(8*((selectors>>(8*i))&7)))&255) << (8*i);
    return out;
}
namespace iq {
float ld_half_aligned2(const uint8_t* p) { half v; std::memcpy(&v,p,2); return v; }
template<int, bool> void decode8_i8(const uint8_t*,int,float&,int32_t&,int32_t&,float&);
}

struct Fragment { std::array<int8_t,8> x, w; };
std::array<std::array<Fragment,32>,4*hidden/16> wave;
int pass, step;
WmmaDots wmma(bool, WmmaBytes x, bool, WmmaBytes w, WmmaDots dots, bool) {
    const int lane = threadIdx.x;
    auto& lanes = wave.at(step++);
    if (!pass) {
        lanes[lane] = std::bit_cast<Fragment>(std::array{x,w});
        return dots;
    }
    for (int t=0; t<8; ++t)
        for (int h : {0,16})
            for (int j=0; j<8; ++j)
                dots[t] += lanes[h+8*(lane/16)+t].x[j] * lanes[h+lane%16].w[j];
    return dots;
}
#define QWEN4_DEVICE_PASS 0
#define QWEN4_DEVICE_RDNA4_WMMA 1
#include "iq3_wave.inc"

constexpr int stride = hidden/256*98;
float scalar(const uint8_t* w, const int8_t* x, const half* scale) {
    float sum = 0;
    for (int b=0; b<hidden/256; ++b, w+=98) {
        const float base = iq::ld_half_aligned2(w);
        for (int j=0; j<8; ++j) {
            uint32_t aux = load4(w+66+4*j);
            int dot = 0;
            for (int i=0; i<32; ++i) {
                unsigned signs = (aux>>(7*(i/8)))&127;
                const int neg = i%8 == 7 ? std::popcount(signs)%2 : (signs>>(i%8))&1;
                const int mag = (grid3[w[2+8*j+i/4]]>>(8*(i%4)))&255;
                dot += int(x[256*b+32*j+i])*(neg ? -mag : mag);
            }
            const float factor = base*(2*(aux>>28)+1)*.25f;
            sum += float(scale[8*b+j]) * (factor*dot);
        }
    }
    return sum;
}

constexpr int counts[]{1,15,16,17,31,32,33,47,48,49,63,64,65};
constexpr int count = std::accumulate(std::begin(counts),std::end(counts),0);
void verify(const uint8_t* weights, int layer) {
    std::mt19937 rng(12345+layer);
    std::vector<int> order(count), groups(1+count+experts*15,-1);
    std::iota(order.begin(),order.end(),0);
    std::shuffle(order.begin(),order.end(),rng);
    std::vector<int8_t> x(count*hidden), packed((groups.size()-1)*hidden);
    std::vector<half> scales(count*hidden/32), ds(packed.size()/32);
    for (auto& v:x) v = int(rng()%255)-127;
    for (auto& v:scales) v = half((1+rng()%1023)/65536.f);
    std::vector<const uint8_t*> routes(count);
    std::vector<float> expected(count*latent,-12345.f);
    const int row = ((layer*13)%48)*16;
    int first = 0, pos = 0;
    for (int e=0; e<int(std::size(counts)); ++e) {
        const auto* p = weights + size_t((e*37+layer)%experts)*latent*stride;
        for (int r=0; r<counts[e]; ++r) {
            const int slot = order[pos++], tile = first+r/16, lane = r%16;
            groups[1+16*tile+lane] = slot;
            routes[slot] = p;
            for (int k=0; k<hidden; ++k)
                packed[(tile*hidden+k/16*16)*16+(k%16/8*16+lane)*8+k%8] = x[slot*hidden+k];
            for (int k=0; k<hidden/32; ++k)
                ds[(tile*(hidden/32)+k)*16+lane] = scales[slot*(hidden/32)+k];
            for (int j=row; j<row+16; ++j)
                expected[slot*latent+j] = scalar(p+j*stride,&x[slot*hidden],&scales[slot*(hidden/32)]);
        }
        first += (counts[e]+15)/16;
    }
    groups[0] = first;
    auto trial = [&]<int Width, int U>() {
        std::vector<int> jobs(first+1);
        cursor = 0;
        int tile = 0;
        for (int e=0; e<experts; ++e) {
            const int n = (e<int(std::size(counts)) ? counts[e]+15 : 0)/16;
            reuse::emit_jobs<Width>(jobs.data(),tile,n,e);
            tile += n;
        }
        std::vector<float> output(count*latent,-12345.f);
        for (int job=0; job<jobs[0]; ++job) {
            blockIdx = {row/16,job};
            for (pass=0; pass<2; ++pass)
                for (threadIdx.x=0; threadIdx.x<32; ++threadIdx.x) {
                    step = 0;
                    reuse::shared_dot<18,hidden,Width,U>(groups.data(),routes.data(),packed.data(),
                                                        ds.data(),output.data(),jobs.data());
                    if (step != (jobs[job+1]&7)*hidden/16) throw std::runtime_error("WMMA count");
                }
        }
        if (std::memcmp(expected.data(),output.data(),output.size()*sizeof(float)))
            throw std::runtime_error("IQ3 scalar mismatch");
    };
    trial.template operator()<2,1>(); trial.template operator()<2,2>(); trial.template operator()<2,4>();
    trial.template operator()<4,1>(); trial.template operator()<4,2>(); trial.template operator()<4,4>();
}
} // namespace

int main(int argc, char** argv) {
    if (argc!=2) return 1;
    strata::GgufFile f(argv[1]);
    int layers = 0;
    for (int i=0; i<40; ++i) {
        const auto* t = f.find("blk."+std::to_string(i)+".ffn_down_exps.weight");
        if (!t || t->type!=18) continue;
        if ((t->shape!=std::vector<uint64_t>{hidden,latent,experts} &&
             t->shape!=std::vector<uint64_t>{hidden,latent,experts,1}) ||
            t->offset+size_t(stride)*latent*experts>f.file_size()-f.data_start()) return 2;
        verify(f.tensor_data(*t),i);
        std::cout << i << ',' << count << ',' << count*16*6 << '\n';
        ++layers;
    }
    return layers==10 ? 0 : 3;
}
