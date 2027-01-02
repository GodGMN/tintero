#pragma once
// src/mongrelkv.hpp - Mindfall MongrelKV (MKKV v1/v2 sparse global-only KV,
// MHSP v1/v2 Qwen4 hybrid recurrent/QSA/PLE state, and CHSP v1/v2 fail-closed validation) for Tintero.
//
// Consumes the canonical single-header `<mongrelkv.h>` library directly (zero duplicated wire codec code).
// Pure C++20, zero GPU dependency in this library; GPU engines (tintero Qwen4 + tintero-glimmer) consume
// verified hydrated planes and snapshots directly.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace glimmer {
struct PromptKey;
}

namespace tintero::mongrelkv {

enum class Status : int {
    Ok = 0,
    Disabled = 1,
    InvalidRequest = 2,
    SecurityViolation = 3,
    UnsupportedArchitecture = 4,
    CapacityExceeded = 5,
    IoError = 6,
};

const char* status_name(Status st) noexcept;

enum class Format : int {
    Unknown = 0,
    Mkkv = 1,   // Sparse global-only KV (Muse-Glimmer 1.5 / Gemma4 SWA+Global / dense global)
    Mhsp = 2,   // Qwen4 hybrid state (GDN recurrent + conv + PLE conv + QSA KV + indexer + MTP)
    Chsp = 3,   // Cascade / Mamba-2 hybrid state (validated fail-closed UnsupportedArchitecture in Tintero)
};

// Fail-closed security policy per MongrelKV spec/SECURITY.md.
// Default-constructed policy is DISABLED (zero overhead on standard requests).
struct Policy {
    std::vector<std::string> allowed_dirs;
    bool allow_inline_pages = false;
    size_t max_inline_bytes = 256u * 1024u * 1024u;
    size_t max_page_bytes = 256u * 1024u * 1024u;

    std::string hmac_key;
    bool require_hmac = false;

    std::string expected_system_prompt_sha256;
    bool require_system_prompt_sha256 = false;

    std::string expected_base_fingerprint;   // 64-hex vo_basis_sha256
    bool require_base_fingerprint = false;

    bool check_is_oscar_rv_folded = false;
    bool expected_is_oscar_rv_folded = false;

    std::string expected_model_fingerprint;      // 64-hex (or string for MKKV manifest)
    std::string expected_tokenizer_fingerprint;  // 64-hex
    std::string expected_adapter_fingerprint;    // 64-hex

    bool enabled() const noexcept {
        return !allowed_dirs.empty() || allow_inline_pages;
    }

    bool manifest_required() const noexcept {
        return require_hmac || !hmac_key.empty() || require_system_prompt_sha256 ||
               !expected_system_prompt_sha256.empty() || require_base_fingerprint ||
               !expected_base_fingerprint.empty() || check_is_oscar_rv_folded;
    }
};

struct LoadRequest {
    bool is_inline = false;
    std::string page_path;                  // Relative path inside allowed_dirs
    std::vector<uint8_t> inline_bytes;      // Raw bytes when is_inline == true
    int64_t pos_offset = 0;                 // Target position offset (must be 0 for MHSP/CHSP or local SWA)
    std::string tenant_id = "default";
    bool check_crc32 = false;
    uint32_t expected_crc32 = 0;
    std::string expected_sha256;            // Optional 64-hex pin
};

struct LoadedPage {
    Format format = Format::Unknown;
    std::vector<uint8_t> wire_bytes;
    std::string sha256_hex;
    uint32_t crc32 = 0;
    std::string observed_system_prompt_sha256;
    std::string observed_vo_basis_sha256;
    bool has_observed_oscar_rv_folded = false;
    bool observed_oscar_rv_folded = false;
    bool has_captured_token_origin = false;
    uint32_t captured_token_origin = 0;
    std::string isolation_salt;             // "mongrelkv:<64-hex>"
    uint64_t isolation_tag = 0;             // Non-zero 64-bit tag derived from isolation_salt
};

// Load authoritative mindfall_base_fingerprint.json ONLY from the trusted serving model directory
// (never from untrusted page directories; per spec/SECURITY.md section 2.2).
Status apply_model_dir_base_fingerprint(const std::string& model_dir,
                                        Policy& policy,
                                        std::string& err);

// Load HMAC key material from a local regular file (O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, S_ISREG,
// rejects group/other readable permissions on POSIX, trims trailing CR/LF, rejects empty key).
bool load_hmac_key_file(const std::string& path,
                        std::string& out_key,
                        std::string& err);

// Bounded base64 decoder for `--serve` GEN `mongrel_kv_b64=...` payloads.
bool base64_decode(const std::string& b64, size_t max_bytes,
                   std::vector<uint8_t>& out, std::string& err);

// Runtime-dispatched hardware-accelerated FIPS 180-4 SHA-256 (x86_64 SHA-NI / ARM64 SHA2 / scalar fallback).
void sha256(const uint8_t* data, size_t len, uint8_t out_digest[32]) noexcept;

// Portable scalar FIPS 180-4 SHA-256 (always available; used for parity checks and non-HW hosts).
void sha256_scalar(const uint8_t* data, size_t len, uint8_t out_digest[32]) noexcept;

// True when runtime CPU feature detection selected hardware SHA-256 acceleration on this host.
bool sha256_hw_accelerated() noexcept;

// Table-driven slicing-by-8 IEEE 802.3 CRC32 (strictly aliasing- and alignment-safe).
uint32_t crc32_update(uint32_t crc, const uint8_t* data, size_t len) noexcept;
uint32_t crc32(const uint8_t* data, size_t len) noexcept;

// Cryptographic cache-isolation salt per spec/SECURITY.md section 5 ("mongrelkv:<64-hex>").
std::string compute_cache_salt(const std::string& tenant_id,
                               int64_t pos_offset,
                               const std::string& system_prompt_sha256,
                               const std::string& vo_basis_sha256,
                               const std::vector<std::string>& page_sha256_list);

// Derive a non-zero 64-bit isolation tag from a canonical isolation salt.
uint64_t isolation_tag(const std::string& isolation_salt) noexcept;

// Standard callers attempting to forge a `mongrelkv:` prefix on cache_salt are deterministically escaped.
std::string escape_standard_salt(const std::string& caller_salt);

// Load, confine (openat O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC + fstat S_ISREG), verify manifest/HMAC/.raw/provenance,
// and return verified wire bytes + cryptographic isolation salt.
Status load_and_verify(const Policy& policy,
                       const LoadRequest& req,
                       LoadedPage& out,
                       std::string& err);

// Validate CHSP v1/v2 structurally + envelope fingerprints first, then fail closed with UnsupportedArchitecture
// (Tintero does not implement Mamba-2 / Nemotron-H / Cascade 3 SSM).
Status validate_chsp_fail_closed(const uint8_t* wire,
                                 size_t wire_len,
                                 const Policy& policy,
                                 std::string& err);

// Validate MKKV v1/v2 structurally first, then fail closed with UnsupportedArchitecture when submitted to
// an engine whose architecture does not support sparse attention-only KV hydration (e.g. Qwen4 GDN/PLE or NemoChonk).
Status validate_mkkv_fail_closed(const uint8_t* wire,
                                 size_t wire_len,
                                 std::string& err);

// Validate MHSP v1/v2 structurally + fingerprints first, then fail closed with UnsupportedArchitecture when
// submitted to a non-Qwen4 engine (e.g. Glimmer, IK2, NemoChonk).
Status validate_mhsp_fail_closed(const uint8_t* wire,
                                 size_t wire_len,
                                 const Policy& policy,
                                 std::string& err);

// ---- Sparse global-only MKKV v1/v2 hydration + FP64 RoPE rebasing + empty-SWA semantics ----

enum class RopeStyle : int {
    None = 0,               // Pure NoPE (e.g. Tintero Muse-Glimmer 1.5 global attention layers)
    Norm = 1,               // Interleaved pairs (2k, 2k+1)
    Neox = 2,               // Split halves (i, i + rot/2)
    Gemma4Proportional = 3, // Proportional frequency stride with bit-exact unrotated tail
};

struct RopeConfig {
    RopeStyle style = RopeStyle::Gemma4Proportional;
    uint32_t head_dim = 0;
    uint32_t rot_dim = 0;
    double freq_base = 1000000.0;
    double freq_scale = 1.0;
    double yarn_ext_factor = 0.0;     // Non-zero -> fail-closed UnsupportedArchitecture on rebase
    bool post_rope_k_norm = false;    // True -> fail-closed UnsupportedArchitecture on rebase
};

struct SparseLayerConfig {
    uint16_t layer_id = 0;
    bool is_global = true;
    uint16_t n_kv_heads = 0;
    uint16_t head_dim = 0;
    uint32_t swa_window = 0;
};

struct SwaSkipSpan {
    int64_t begin = 0;
    int64_t end = 0;                  // Exclusive; SWA layers have NO valid KV in [begin, end)
};

struct SparseKvLayerBuffer {
    SparseLayerConfig cfg;
    std::vector<float> k;             // [max_tokens, n_kv_heads * head_dim]
    std::vector<float> v;             // [max_tokens, n_kv_heads * head_dim]
    std::vector<uint8_t> populated;   // [max_tokens]: 1 if populated, 0 otherwise
};

class SparseGlobalKvCache {
public:
    SparseGlobalKvCache(std::vector<SparseLayerConfig> layers, uint32_t max_tokens);

    uint32_t max_tokens() const noexcept { return max_tokens_; }
    uint32_t seq_len() const noexcept { return seq_len_; }
    const std::string& isolation_salt() const noexcept { return isolation_salt_; }
    uint64_t isolation_tag_value() const noexcept { return isolation_tag_; }
    const std::vector<SwaSkipSpan>& swa_skip_spans() const noexcept { return swa_skips_; }
    const std::vector<SparseKvLayerBuffer>& layers() const noexcept { return layers_; }
    std::vector<SparseKvLayerBuffer>& mutable_layers() noexcept { return layers_; }

    void clear();
    bool append_token_kv(uint16_t layer_id, const float* k_row, const float* v_row, size_t elems);
    void advance_seq_len(uint32_t new_len);

    // Two-phase atomic MKKV v1/v2 hydration + FP64 RoPE rebasing + prior-tenant SWA scrubbing
    // + skipped-span masking (zero softmax denominator dilution) + optional Glimmer PromptKey isolation.
    Status hydrate_mkkv(const uint8_t* wire,
                        size_t wire_len,
                        int64_t pos_offset,
                        int64_t captured_token_origin,
                        const RopeConfig& rope,
                        const std::string& isolation_salt,
                        bool strict_bolt_geometry,
                        std::string& err,
                        glimmer::PromptKey* glimmer_prompt_key = nullptr);

    std::vector<int64_t> visible_positions(uint16_t layer_id, int64_t query_pos) const;
    bool attend_head(uint16_t layer_id, uint16_t kv_head, int64_t query_pos,
                     const float* q_vec, std::vector<float>& out_vec, std::string& err) const;

private:
    const SparseKvLayerBuffer* find_layer(uint16_t layer_id) const;
    SparseKvLayerBuffer* find_layer_mut(uint16_t layer_id);

    std::vector<SparseKvLayerBuffer> layers_;
    uint32_t max_tokens_ = 0;
    uint32_t seq_len_ = 0;
    std::string isolation_salt_;
    uint64_t isolation_tag_ = 0;
    std::vector<SwaSkipSpan> swa_skips_;
};

// Hydrated FP16 global-layer KV planes ready for direct H2D upload into Tintero `tintero-glimmer`
// (`layers = 52`, global layers `i % 4 == 3`, `kv_heads = 2`, `head_dim = 128`, NoPE global).
struct GlimmerGlobalLayerFp16 {
    uint16_t layer_id = 0;
    std::vector<uint16_t> k_f16;      // [n_tokens, kv_heads * head_dim] IEEE FP16
    std::vector<uint16_t> v_f16;      // [n_tokens, kv_heads * head_dim] IEEE FP16
};

struct GlimmerMkkvHydration {
    uint32_t n_tokens = 0;
    int64_t pos_offset = 0;
    int64_t swa_min_pos = 0;          // Local SWA layers mask out positions < swa_min_pos
    std::string isolation_salt;
    uint64_t isolation_tag = 0;
    std::vector<GlimmerGlobalLayerFp16> global_layers;
};

// Parallel direct MKKV v1/v2 -> IEEE FP16 planes hydration without full-layer FP32 heap buffers.
// Applies chunked FP64 RoPE rebasing to K only when delta_pos != 0 && rope.style != RopeStyle::None && rope.rot_dim > 0.
Status hydrate_mkkv_fp16_planes(const uint8_t* wire,
                                size_t wire_len,
                                int64_t pos_offset,
                                int64_t captured_token_origin,
                                const RopeConfig& rope,
                                const std::string& isolation_salt,
                                bool strict_bolt_geometry,
                                GlimmerMkkvHydration& out,
                                std::string& err);

// Two-phase atomic MKKV v1/v2 -> Tintero Glimmer FP16 global planes (checks geometry, finite FP16, no overflow).
Status hydrate_glimmer_mkkv_fp16(const uint8_t* wire,
                                 size_t wire_len,
                                 int64_t pos_offset,
                                 uint32_t n_layers,
                                 uint32_t kv_heads,
                                 uint32_t head_dim,
                                 const std::string& isolation_salt,
                                 GlimmerMkkvHydration& out,
                                 std::string& err,
                                 int64_t captured_token_origin = 0);

// ---- Native MHSP v1/v2 <-> Tintero Qwen4 hybrid state & `GpuModel::PrefixSnapshot` packing ----

struct Qwen4Geometry {
    uint32_t n_layers = 0;
    uint32_t n_gdn = 0;
    uint32_t n_qsa = 0;
    uint32_t qsa_interval = 4;
    uint32_t hidden = 0;
    uint32_t hc = 4;
    uint32_t gdn_nk = 16;
    uint32_t gdn_nv = 0;
    uint32_t gdn_dk = 128;
    uint32_t gdn_dv = 128;
    uint32_t gdn_dconv = 4;
    uint32_t n_kv_heads = 2;
    uint32_t head_dim = 256;
    uint32_t idx_hd = 128;
    uint32_t idx_kpool = 4;
    uint32_t ple_index = 1;
    uint32_t ple_conv_k = 10;
    uint32_t ple_ngram = 3;
    uint32_t vocab = 248320;
    int64_t ple_eos = 0;
};

struct Qwen4MhspOptions {
    bool has_ple = true;
    bool has_mtp = false;
    bool has_dflash = false;                // Fail-closed when true (DFlash2 ring lacks MHSP state)
    bool verify_prefix_token_sha256 = true; // Verify envelope.prefix_token_sha256 == SHA256(le32(tok_hist))
    int target_kv_mode = 0;                 // 0 = Tintero KvMode::F16, 1 = Tintero KvMode::Q8 (32-elem groups); others fail closed
    bool has_recent_kv_ring = false;        // Fail-closed when true
};

struct Qwen4GdnLayerState {
    uint16_t layer_id = 0;
    std::vector<float> ssm_state;           // [gdn_nv, gdn_dv, gdn_dk] canonical FP32
    std::vector<float> conv_state;          // [gdn_dconv - 1, channels] FP32
};

struct Qwen4QsaLayerState {
    uint16_t layer_id = 0;
    int kv_mode = 0;                        // 0 = F16, 1 = Q8 (32-elem groups)
    std::vector<uint8_t> k_data;            // Linear [n_pos, kv_heads, head_dim] F16 or int8
    std::vector<uint8_t> v_data;            // Linear [n_pos, kv_heads, head_dim] F16 or int8
    std::vector<uint16_t> k_scales;         // Empty for F16; [n_pos, kv_heads, head_dim/32] FP16 for Q8
    std::vector<uint16_t> v_scales;         // Empty for F16; [n_pos, kv_heads, head_dim/32] FP16 for Q8
    std::vector<uint16_t> pooled_keys_f16;  // [n_pos / idx_kpool, idx_hd] FP16
    std::vector<float> pool_sum;            // [idx_hd] FP32 partial-block sum of unpooled tail
    std::vector<float> indexer_ring;        // [64, idx_hd] FP32 raw ring preserved for lossless round-trip
};

struct Qwen4MhspState {
    uint32_t n_pos = 0;
    uint32_t kv_type = 0;                   // Wire kv_type (0 = F16, 1 = Q8_0)
    uint32_t recurrent_quant = 0;           // 0 = FP32, 1 = Int8Group32, 2 = BF16
    bool mongrel_kv_isolated = true;
    std::string isolation_salt;
    uint64_t isolation_tag = 0;
    std::vector<int32_t> tok_hist;          // [n_pos]
    std::vector<int64_t> ple_prev;          // [max(1, ple_ngram - 1)] previous tokens for PLE n-gram hashing
    std::vector<float> ple_hist;            // [ple_conv_k - 1, hc * hidden] FP32
    std::vector<float> mtp_h;               // [hc * hidden] FP32
    std::vector<Qwen4GdnLayerState> gdn_layers;
    std::vector<Qwen4QsaLayerState> qsa_layers;
    bool has_mtp_layer = false;
    std::vector<uint8_t> mtp_k_bytes;
    std::vector<uint8_t> mtp_v_bytes;
};

// Two-phase atomic MHSP v1/v2 decode -> Tintero Qwen4 state (target untouched on any failure).
Status hydrate_qwen4_mhsp(const uint8_t* wire,
                          size_t wire_len,
                          const Qwen4Geometry& geom,
                          const Qwen4MhspOptions& opts,
                          int64_t pos_offset,
                          const Policy& policy,
                          const std::string& isolation_salt,
                          Qwen4MhspState& out,
                          std::string& err);

// Pack a hydrated `Qwen4MhspState` into the exact flat byte buffer expected by `qwen4::GpuModel::import_prefix()`.
Status pack_qwen4_gpu_snapshot(const Qwen4MhspState& state,
                               const Qwen4Geometry& geom,
                               const Qwen4MhspOptions& opts,
                               std::vector<uint8_t>& out_snapshot_bytes,
                               std::string& err);

// Export a `Qwen4MhspState` back into canonical MHSP v1/v2 wire bytes (for round-trip / export).
Status export_qwen4_mhsp(const Qwen4MhspState& state,
                         const Qwen4Geometry& geom,
                         uint8_t kv_type,
                         int recurrent_quant,
                         const uint8_t model_fp[32],
                         const uint8_t tokenizer_fp[32],
                         const uint8_t adapter_fp[32],
                         std::vector<uint8_t>& out_mhsp,
                         std::string& err);

}  // namespace tintero::mongrelkv
