// Private prefill experiments. K, V and Q are immutable until GDP finishes.
#pragma once
namespace nemo {

// Each tile reads its own three-element halo. Only tile 0 touches the
// persistent history, so a later block cannot overwrite another's input.
__global__ void conv_parallel(float* history, const float* q, const float* k, const float* v,
                              const float* filter, float* mixed, int n) {
    constexpr int tile = 16;
    const int c = blockIdx.x * blockDim.x + threadIdx.x, first = blockIdx.y * tile;
    const float* src = c < width ? q+c : c < 4*width ? k+(c-width) : v+(c-4*width);
    const int stride = c < width ? width : c < 4*width ? 9216 : 4608;
    const float4 w = reinterpret_cast<const float4*>(filter)[c];
    float a = first ? src[(first-3)*stride] : history[c];
    float b = first ? src[(first-2)*stride] : history[channels+c];
    float d = first ? src[(first-1)*stride] : history[2*channels+c];
    #pragma unroll
    for (int j = 0; j < tile; ++j) {
        const float f = src[(first+j)*stride];
        const float s = w.x*a + w.y*b + w.z*d + w.w*f;
        mixed[(first+j)*channels+c] = s * sigmoid(s);
        a = b; b = d; d = f;
    }
    if (!first) {
        #pragma unroll
        for (int i = 0; i < 3; ++i) history[i*channels+c] = src[(n-3+i)*stride];
    }
}

// These input projections are dead after recurrent(). The 64 output
// columns of a head share decay and the three sigmoid factors.
__global__ void gates_once(float* alpha, float* beta, const float* bias, const float* decay) {
    const int h = threadIdx.x, t = blockIdx.x;
    const float a = alpha[t*heads+h] + bias[h];
    alpha[t*heads+h] = expf(decay[h] * (fmaxf(a, 0.f) + log1pf(expf(-fabsf(a)))));
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int j = (3*t+i)*heads+h;
        beta[j] = sigmoid(beta[j]);
    }
}

template<bool Precomputed>
__global__ void recurrent_pp(float* __restrict__ state, const float* __restrict__ mixed,
                             const float* __restrict__ alpha, const float* __restrict__ beta,
                             const float* __restrict__ bias, const float* __restrict__ decay,
                             const float* __restrict__ gate, float* __restrict__ out, int n) {
    const int lane = threadIdx.x, h = blockIdx.x, idx = h*64 + blockIdx.y*4 + threadIdx.y;
    float s[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = state[idx*128+i*32+lane];
    for (int base = 0; base < n; base += 2) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int t = base+j;
            const float* q = mixed+t*channels+h*128;
            float g = alpha[t*heads+h];
            if constexpr (!Precomputed) {
                const float a = g + bias[h];
                g = expf(decay[h] * (fmaxf(a, 0.f) + log1pf(expf(-fabsf(a)))));
            }
            #pragma unroll
            for (int step = 0; step < 3; ++step) {
                const float* k = q + (step+1)*width;
                float dot = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) dot += s[i]*k[i*32+lane];
                const float v = mixed[t*channels + 4*width + step*1536 + idx];
                const float factor = step == 0 ? g : 1.f;
                const float b = beta[(3*t+step)*heads+h];
                const float delta = (v - factor*sum_warp(dot)) * (Precomputed ? b : sigmoid(b));
                #pragma unroll
                for (int i = 0; i < 4; ++i) s[i] = factor*s[i] + delta*k[i*32+lane];
            }
            float dot = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot += s[i]*q[i*32+lane];
            const float value = sum_warp(dot)*0.08838834764831845f;
            if (!lane) {
                const float z = gate[t*1536+idx];
                out[t*1536+idx] = value*z*sigmoid(z);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) state[idx*128+i*32+lane] = s[i];
}
} // namespace nemo
