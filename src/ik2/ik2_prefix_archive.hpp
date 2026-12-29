#pragma once

#include "../prefix_archive.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>

namespace ik2::engine {

// On looped Mini the default gfx1201 profile has produced different logits
// across processes. This restriction applies only to disk checkpoints.
inline bool prefix_replay_compatible(std::string_view arch, const char* blas) {
    return (arch != "gfx1201" && !arch.starts_with("gfx1201:")) || (blas && std::string_view(blas) == "0");
}

// The common fingerprint already covers the binary, shards and IK2 settings.
// Keep this extra arithmetic identity local to Mini's segmented archive.
inline std::string prefix_archive_layout(const std::string& layout, const std::string& device,
                                        int coda_type, bool dense_q8) {
    std::string identity = layout + "/points-v1/" + device;
    // The same settings can resolve to different weights as free VRAM changes.
    // Zero means the coda was left in its original on-disk format.
    identity += "/coda=" + std::to_string(coda_type) + "/dense-q8=" + std::to_string(dense_q8);
    for (const char* key : {"ROCBLAS_USE_HIPBLASLT", "ROCBLAS_USE_HIPBLASLT_BATCHED",
                            "ROCBLAS_DEFAULT_ATOMICS_MODE", "HIPBLASLT_TUNING_OVERRIDE_FILE",
                            "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE"}) {
        if (const char* value = std::getenv(key)) {
            identity += '\0';
            identity += key;
            identity += '=';
            identity += value;
        }
    }
    identity += '\0';
    return identity;
}

struct PromptSnap {
    int pos = -1;
    std::vector<float*> h;   // device, indexed by visit * 4 + convolution
    std::vector<std::vector<uint8_t>> kv_k, kv_v;  // host, oldest to newest
    std::vector<float> logits;
    std::vector<float> draft_rnn;

    // Call only for an unused slot after its stream has finished.
    void discard_windows() {
        pos = -1;
        logits.clear();
        for (auto* rows : {&kv_k, &kv_v})
            for (auto& bytes : *rows) std::vector<uint8_t>().swap(bytes);
    }
};

// Only write positions whose global rows are immutable, including complete
// pages for paged KV. A ring may already have wrapped again when the prompt
// finishes. Its bytes and the conv histories must come from the SAME snap.
class PrefixRows {
    using Archive = tintero::PrefixArchive;
    struct Piece { uint8_t* device; size_t stride; };
    struct Window { size_t visit, bytes; };
    std::vector<Piece> pieces;
    std::vector<Window> windows;
    std::vector<size_t> histories;
    size_t state = 0, stride = 0;

public:
    void add_visit(void* k, void* v, size_t row, size_t window, size_t kd, size_t width) {
        if (window) {
            windows.push_back({histories.size() / 4, window * row});
            state += 2 * window * row;
        } else {
            for (auto* ptr : {k, v}) pieces.push_back({static_cast<uint8_t*>(ptr), row});
            stride += 2 * row;
        }
        for (auto n : {kd, kd, width, width}) {
            histories.push_back(3 * n * sizeof(float));
            state += histories.back();
        }
    }

    size_t state_bytes() const { return state; }

    std::vector<size_t> operator()(size_t n) const {
        std::vector<size_t> sizes;
        for (const auto& p : pieces) sizes.push_back(n * p.stride);
        return sizes;
    }

    template<class Download, class Sync>
    Archive::Rows capture(const PromptSnap& snap, size_t from, size_t to, bool last,
                          Download download, Sync sync) const {
        Archive::Rows out;
        out.rows.resize((to - from) * stride);
        if (last) {
            if (size_t(snap.pos) != to) throw std::runtime_error("wrong Inkling checkpoint");
            out.state.resize(state);
            uint8_t* dst = out.state.data();
            for (const auto& w : windows) {
                for (auto* src : {&snap.kv_k[w.visit], &snap.kv_v[w.visit]}) {
                    if (src->size() < w.bytes) throw std::runtime_error("short Inkling window");
                    std::memcpy(dst, src->data(), w.bytes);
                    dst += w.bytes;
                }
            }
            for (size_t i = 0; i < histories.size(); ++i) {
                download(dst, reinterpret_cast<const uint8_t*>(snap.h[i]), histories[i]);
                dst += histories[i];
            }
        }
        auto* dst = out.rows.data();
        for (const auto& p : pieces) {
            const size_t n = (to - from) * p.stride;
            download(dst, p.device + from * p.stride, n);
            dst += n;
        }
        sync();
        return out;
    }

    // Archive has verified the IDs, segment sizes and checksums. Allocate all
    // host buffers before queueing any upload, so a failed allocation is a miss.
    template<class Upload, class Sync>
    bool restore(PromptSnap& snap, const Archive::Hit& hit, Upload upload, Sync sync) const {
        if (!hit.length || hit.data.size() != state + stride * hit.length) return false;
        // Reserve both sides of every ring first. A failed allocation must
        // not expose a half-restored pair or pin its RAM until the next hit.
        try {
            for (const auto& w : windows) {
                snap.kv_k[w.visit].reserve(w.bytes);
                snap.kv_v[w.visit].reserve(w.bytes);
            }
        } catch (const std::bad_alloc&) {
            snap.discard_windows();
            return false;
        }
        const auto* src = hit.data.data();
        for (const auto& w : windows) {
            for (auto* dst : {&snap.kv_k[w.visit], &snap.kv_v[w.visit]}) {
                dst->assign(src, src + w.bytes);
                src += w.bytes;
            }
        }
        for (size_t i = 0; i < histories.size(); ++i) {
            upload(reinterpret_cast<uint8_t*>(snap.h[i]), src, histories[i]);
            src += histories[i];
        }
        for (const auto& p : pieces) {
            const size_t n = hit.length * p.stride;
            upload(p.device, src, n);
            src += n;
        }
        sync();
        snap.pos = int(hit.length);
        snap.logits.clear();
        return true;
    }
};

} // namespace ik2::engine
