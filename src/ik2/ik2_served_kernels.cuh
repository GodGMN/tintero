#pragma once

__global__ void copy_served_experts(const int* picks, const uint8_t* const* table, const uint8_t* cold,
                                    const uint8_t* const* reserve, size_t bytes, int* records) {
    int k = blockIdx.y, e = picks[k];
    bool miss = table[e] == cold + e * bytes;
    if (!blockIdx.x && !threadIdx.x) records[k] = miss ? ~e : e;
    if (!miss) return;
    auto src = reinterpret_cast<const uint4*>(table[e]);
    auto dst = reinterpret_cast<uint4*>(const_cast<uint8_t*>(reserve[k]));
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < bytes / 16; i += gridDim.x * blockDim.x)
        dst[i] = src[i];
}

__global__ void publish_served_experts(const int* records, int K, const uint8_t** table,
                                      const uint8_t* const* reserve, const uint8_t** selected) {
    int k = threadIdx.x;
    if (k >= K) return;
    int record = records[k];
    if (record < 0) selected[k] = table[~record] = reserve[k];
}

// The overlapped form: which picks are in VRAM (records, the hit and miss blob lists) and the table published at
// once. The misses' blobs are copied by copy_served_records on a second stream while the hits compute.
__global__ void split_served_picks(const int* picks, const uint8_t** table, const uint8_t* cold, size_t bytes,
                                   const uint8_t* const* reserve, int* records, const uint8_t** hit,
                                   const uint8_t** miss, const uint8_t** all) {
    const int k = threadIdx.x;
    const int e = picks[k];
    const bool m = table[e] == cold + e * bytes;
    records[k] = m ? ~e : e;
    hit[k] = m ? nullptr : table[e];
    miss[k] = m ? reserve[k] : nullptr;
    all[k] = m ? reserve[k] : table[e];
    if (m) table[e] = reserve[k];
}

__global__ void copy_served_records(const int* records, const uint8_t* cold, const uint8_t* const* reserve,
                                    size_t bytes) {
    const int k = blockIdx.y;
    const int r = records[k];
    if (r >= 0) return;
    auto src = reinterpret_cast<const uint4*>(cold + size_t(~r) * bytes);
    auto dst = reinterpret_cast<uint4*>(const_cast<uint8_t*>(reserve[k]));
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < bytes / 16; i += gridDim.x * blockDim.x)
        dst[i] = src[i];
}
