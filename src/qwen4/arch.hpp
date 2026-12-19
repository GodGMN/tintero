#pragma once

#include <string>

namespace qwen4 {

// What a checkpoint's blocks are made of. Both families share the gated attention, the
// GatedDeltaNet layers, the KV cache and the sampling; they differ in what surrounds them.
struct Arch {
    // general.architecture, which is also the prefix of the model's metadata keys.
    std::string name;
    // Parallel residual streams read and written through low-rank mixers. Without them
    // the residual is one stream and every sublayer reads it through a weighted RMSNorm.
    bool hyper_connections = false;
    // Routed experts beside a shared expert. Without them the feed-forward is one SwiGLU.
    bool moe = false;
    // Hashed n-gram embeddings added to the residual of one block.
    bool ple = false;
    // Sparse attention over pooled keys. Without it every position is visible.
    bool qsa = false;
    // The gate on a GatedDeltaNet layer's output: SiLU of its projection where set, sigmoid
    // otherwise. No metadata records it; it follows the family.
    bool silu_recurrent_gate = false;

    std::string key(const std::string& field) const { return name + "." + field; }
    bool dense() const { return !hyper_connections && !moe; }
};

} // namespace qwen4
