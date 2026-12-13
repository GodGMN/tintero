#include "../src/qwen4/allocation_retry.hpp"
#include <cstdlib>
#include "../src/qwen4/elastic_vmm.hpp"

#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <vector>

using namespace qwen4;

static void check(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

__global__ void fill_pattern_kernel(uint32_t* dst, size_t count, uint32_t seed) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = seed ^ static_cast<uint32_t>(i * 2654435761u);
}

static void test_reclaim(size_t chunk) {
    int attempts = 0;
    size_t spare = chunk;
    auto fail = [&] {
        ++attempts;
        throw GpuAllocationFailure(2 * chunk);
    };
    auto shrink = [&](size_t bytes) {
        if (bytes > spare) throw std::logic_error("crossed pool floor");
        spare -= bytes;
    };
    for (int expected : {2, 1}) {
        attempts = 0;
        try {
            allocate_with_reclaim(fail, [&] { return spare; }, shrink, chunk);
            throw std::logic_error("lost allocation failure");
        } catch (const GpuAllocationFailure&) {
            if (attempts != expected || spare) throw std::logic_error("incorrect retry count");
        }
    }

    // Only saturate a dedicated test GPU.
    if (!std::getenv("TINTERO_TEST_VRAM_PRESSURE")) return;
    const size_t request = std::max(chunk, size_t(256) << 20);
    ElasticBuf pool;
    pool.reserve_vmm(3 * request, chunk);
    if (!pool.ensure_mapped(3 * request)) throw std::runtime_error("cannot seed pool");
    check(cudaMemset(pool.ptr, 42, 1));
    size_t free_b, total;
    check(cudaMemGetInfo(&free_b, &total));
    if (free_b < request) throw std::runtime_error("insufficient test VRAM");
    void* ballast = nullptr;
    check(cudaMalloc(&ballast, free_b - request / 2));
    void* scratch = nullptr;
    attempts = 0;
    allocate_with_reclaim([&] {
        ++attempts;
        auto err = cudaMalloc(&scratch, request);
        if (err == cudaErrorMemoryAllocation) throw GpuAllocationFailure(request);
        check(err);
    }, [&] { return pool.mapped - request; },
       [&](size_t bytes) { pool.resize(pool.mapped - bytes); }, request);
    unsigned char first = 0;
    check(cudaMemcpy(&first, pool.ptr, 1, cudaMemcpyDeviceToHost));
    check(cudaFree(scratch));
    check(cudaFree(ballast));
    if (attempts != 2 || pool.mapped != request || first != 42)
        throw std::logic_error("expected one retry and preserved floor");
    std::puts("cudaMalloc OOM recovered after VMM reclaim, floor preserved");
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    check(cudaFree(nullptr));

    if (!ElasticBuf::supported()) {
        std::puts("CUDA VMM unsupported on this device; skipping");
        return 77;
    }

    const size_t gran = ElasticBuf::min_granularity();
    const size_t chunk = std::max(gran, size_t(2) << 20);
    const size_t max_bytes = chunk * 8;

    size_t free_before = 0, total_b = 0;
    check(cudaMemGetInfo(&free_before, &total_b));

    {
        ElasticBuf buf;
        buf.reserve_vmm(max_bytes, chunk);
        if (!buf.vmm || !buf.ptr || buf.mapped != 0 || buf.reserved < max_bytes) return 1;
        void* const base_ptr = buf.ptr;

        // Grow to 2 chunks and write a known pattern to chunk 0 and chunk 1.
        if (!buf.ensure_mapped(chunk * 2) || buf.mapped != chunk * 2) return 2;
        const size_t n_words_2 = (chunk * 2) / sizeof(uint32_t);
        fill_pattern_kernel<<<static_cast<unsigned>((n_words_2 + 255) / 256), 256>>>(
            buf.as<uint32_t>(), n_words_2, 0x12345678u);
        check(cudaDeviceSynchronize());

        // Grow to 5 chunks: base pointer must not move and lower 2 chunks must remain intact.
        if (!buf.ensure_mapped(chunk * 5) || buf.mapped != chunk * 5 || buf.ptr != base_ptr) return 3;
        std::vector<uint32_t> sample(4096);
        check(cudaMemcpy(sample.data(), buf.as<uint32_t>(), sample.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < sample.size(); ++i) {
            if (sample[i] != (0x12345678u ^ static_cast<uint32_t>(i * 2654435761u))) return 4;
        }

        // Shrink back to 1 chunk: chunk 0 must still hold its data and physical VRAM drops.
        if (!buf.resize(chunk) || buf.mapped != chunk || buf.ptr != base_ptr) return 5;
        check(cudaMemcpy(sample.data(), buf.as<uint32_t>(), sample.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < sample.size(); ++i) {
            if (sample[i] != (0x12345678u ^ static_cast<uint32_t>(i * 2654435761u))) return 6;
        }

        // Verify short_of calculation.
        if (buf.short_of(chunk) != 0 || buf.short_of(chunk * 3) != chunk * 2) return 7;

        // Release frees all handles cleanly.
        buf.release();
        if (buf.ptr != nullptr || buf.mapped != 0 || !buf.handles.empty()) return 8;
    }

    // Verify static fallback mode.
    {
        ElasticBuf sbuf;
        sbuf.alloc_static(4096);
        if (sbuf.vmm || !sbuf.ptr || sbuf.mapped != 4096 || sbuf.short_of(4096) != 0) return 9;
        if (!sbuf.ensure_mapped(4096) || sbuf.ensure_mapped(8192)) return 10;
    }

    test_reclaim(chunk);
    size_t free_after = 0;
    check(cudaMemGetInfo(&free_after, &total_b));
    std::printf("elastic_vmm: gran=%zu MiB, grow/shrink/preserve/release passed (free delta=%+lld MiB)\n",
                gran >> 20, static_cast<long long>((int64_t(free_after) - int64_t(free_before)) / (1 << 20)));
    return 0;
}
