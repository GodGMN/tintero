#pragma once
// src/mongrelkv.hpp - Mindfall MongrelKV (MKKV v1/v2 sparse global-only KV,
// MHSP v1/v2 Qwen4 hybrid recurrent/QSA/PLE state, and CHSP v1/v2 fail-closed validation) for Tintero.
//
// Consumes the canonical single-header `<mongrelkv.h>` library directly (zero duplicated wire codec code).
// Pure C++20, zero GPU dependency in this library; GPU engines (tintero Qwen4 + tintero-glimmer) consume
// verified hydrated planes and snapshots directly.

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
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

    // Opt-in immutable disk page cache (disabled by default for TOCTOU safety).
    // When enabled, verified disk bundles are cached by (allowed_dirs, page_path) up to
    // max_path_cache_entries / max_path_cache_bytes and invalidated via
    // invalidate_immutable_path_cache().
    bool immutable_page_cache = false;
    size_t max_path_cache_entries = 64u;
    size_t max_path_cache_bytes = 512u * 1024u * 1024u;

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

struct PageCacheStats {
    uint64_t digest_cache_hits = 0;
    uint64_t digest_cache_misses = 0;
    uint64_t path_cache_hits = 0;
    uint64_t path_cache_misses = 0;
    uint64_t path_cache_invalidations = 0;
    size_t path_cache_entries = 0;
    size_t path_cache_bytes = 0;
};

PageCacheStats get_page_cache_stats() noexcept;
void invalidate_immutable_path_cache(const std::string& page_path = {});
void clear_validation_caches();

// Zero-dequant metadata summary for MHSP/CHSP v1/v2 pages (no FP32 tensor unpacking).
struct HybridHeaderSummary {
    Format format = Format::Unknown;
    uint32_t version = 0;
    uint32_t recurrent_quant = 0;
    uint32_t n_pos = 0;
    uint32_t tmax = 0;
    uint32_t n_layers = 0;
    uint32_t n_recurrent = 0;  // n_gdn (MHSP) or n_mamba (CHSP)
    uint32_t n_attn = 0;       // n_qsa (MHSP) or n_attn (CHSP)
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint8_t kv_type = 0;
    bool enable_thinking = false;
    std::array<uint8_t, 32> model_fingerprint{};
    std::array<uint8_t, 32> tokenizer_fingerprint{};
    std::array<uint8_t, 32> adapter_fingerprint{};
    std::array<uint8_t, 32> prefix_token_sha256{};
};

// Zero-dequant MHSP v1/v2 metadata validator (envelope + header + row table + exact wire/expanded bounds
// + tok_hist vocab & prefix_token_sha256 without decoding GDN/PLE/KV to FP32).
// When `validate_numeric` is true, also performs in-place zero-alloc wire finiteness checks across
// KV, indexer, GDN conv/SSM, PLE, and last_h_nextn without allocating or expanding tensors to FP32.
Status validate_mhsp_headers(const uint8_t* wire,
                             size_t wire_len,
                             HybridHeaderSummary& out,
                             std::string& err,
                             bool validate_numeric = false);

// Zero-dequant CHSP v1/v2 metadata validator (envelope + header + layer pattern + exact wire/expanded bounds
// without decoding Mamba-2 SSM/conv/attention tensors to FP32).
// When `validate_numeric` is true, also performs in-place zero-alloc wire finiteness checks across
// Mamba conv/SSM, attention KV, and last_hidden without allocating or expanding tensors to FP32.
Status validate_chsp_headers(const uint8_t* wire,
                             size_t wire_len,
                             HybridHeaderSummary& out,
                             std::string& err,
                             bool validate_numeric = false);

// Validate CHSP v1/v2 structurally + envelope fingerprints first (zero-dequant), then fail closed with
// UnsupportedArchitecture (Tintero does not implement Mamba-2 / Nemotron-H / Cascade 3 SSM).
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

// ---- Zero-CPU-GDN-dequant MHSP raw-wire plan for direct GPU hydration ----
// Validates all wire bytes in-place (zero FP32 GDN expansion on CPU), packs the small conv/PLE rings,
// and retains zero-copy byte offsets into the wire buffer for GDN recurrent states (FP32 / INT8_G32 / BF16)
// and matching-format F16 QSA KV planes so the GPU streams compact bytes via a bounded pinned ring and
// fuses GDN dequantization + GGUF head-tiling on device.
struct Qwen4MhspRawGdnLayer {
    uint16_t layer_id = 0;
    std::vector<float> conv_ring;       // [gdn_dconv, channels] GGUF-reordered ring ready for H2D
    size_t raw_ssm_offset = 0;          // Byte offset into caller's wire buffer
    size_t raw_ssm_bytes = 0;           // Compact wire byte length (FP32 / INT8_G32 / BF16)
    size_t ssm_elements = 0;            // gdn_nv * gdn_dk * gdn_dv
};

struct Qwen4MhspRawQsaLayer {
    uint16_t layer_id = 0;
    int kv_mode = 0;                    // 0 = F16, 1 = Q8
    bool direct_wire_kv = false;        // True when wire F16 maps 1:1 to target F16 (zero CPU copy)
    size_t raw_k_offset = 0;
    size_t raw_v_offset = 0;
    size_t raw_kv_bytes = 0;
    std::vector<uint8_t> k_data;        // Used when format conversion / Q8 de-interleaving is needed
    std::vector<uint8_t> v_data;
    std::vector<uint16_t> k_scales;
    std::vector<uint16_t> v_scales;
    std::vector<uint16_t> pooled_keys_f16;
    std::vector<float> pool_sum;
};

struct Qwen4MhspRawPlan {
    uint32_t n_pos = 0;
    uint32_t kv_type = 0;               // Wire kv_type (0 = F16, 1 = Q8_0)
    uint32_t recurrent_quant = 0;       // 0 = FP32, 1 = Int8Group32, 2 = BF16
    bool mongrel_kv_isolated = true;
    std::string isolation_salt;
    uint64_t isolation_tag = 0;
    std::vector<int32_t> tok_hist;
    std::vector<int64_t> ple_prev;
    std::vector<float> ple_ring;        // [(ple_conv_k - 1) * ple_ngram + 1, hc * hidden]
    std::vector<Qwen4MhspRawGdnLayer> gdn_layers;
    std::vector<Qwen4MhspRawQsaLayer> qsa_layers;
};

Status parse_qwen4_mhsp_raw(const uint8_t* wire,
                            size_t wire_len,
                            const Qwen4Geometry& geom,
                            const Qwen4MhspOptions& opts,
                            int64_t pos_offset,
                            const Policy& policy,
                            const std::string& isolation_salt,
                            Qwen4MhspRawPlan& out,
                            std::string& err);

// ---- Bounded reusable pinned staging ring chunk planner ----
inline constexpr size_t kDefaultPinnedRingSlots = 2u;
inline constexpr size_t kDefaultPinnedRingSlotBytes = 8u * 1024u * 1024u; // 8 MiB/slot -> 16 MiB fixed cap

struct PinnedRingChunk {
    size_t offset = 0;
    size_t bytes = 0;
    size_t slot = 0;
};

std::vector<PinnedRingChunk> plan_pinned_ring_chunks(size_t total_bytes,
                                                     size_t slot_bytes = kDefaultPinnedRingSlotBytes,
                                                     size_t num_slots = kDefaultPinnedRingSlots,
                                                     size_t start_slot = 0);

// ---- Bounded tenant-isolated GPU hydrated cache admission & LRU controller ----
// Manages tenant-isolated keys, byte/entry limits, LRU eviction, and VRAM headroom gating.
struct HydratedCacheKey {
    std::string tenant_id;
    std::string sha256_hex;
    uint32_t crc32 = 0;
    int64_t pos_offset = 0;
    int64_t captured_token_origin = 0;
    std::string isolation_salt;
    std::string geometry_tag;

    bool operator==(const HydratedCacheKey& o) const noexcept {
        return crc32 == o.crc32 && pos_offset == o.pos_offset &&
               captured_token_origin == o.captured_token_origin &&
               tenant_id == o.tenant_id && sha256_hex == o.sha256_hex &&
               isolation_salt == o.isolation_salt && geometry_tag == o.geometry_tag;
    }
};

struct HydratedCacheKeyHash {
    size_t operator()(const HydratedCacheKey& k) const noexcept {
        size_t h = std::hash<std::string>{}(k.tenant_id);
        auto mix = [&](size_t v) { h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); };
        mix(std::hash<std::string>{}(k.sha256_hex));
        mix(static_cast<size_t>(k.crc32));
        mix(static_cast<size_t>(k.pos_offset));
        mix(static_cast<size_t>(k.captured_token_origin));
        mix(std::hash<std::string>{}(k.isolation_salt));
        mix(std::hash<std::string>{}(k.geometry_tag));
        return h;
    }
};

struct HydratedCacheConfig {
    size_t max_entries = 8u;
    size_t max_bytes = 256u * 1024u * 1024u;
    size_t min_free_vram_bytes = 512u * 1024u * 1024u;
};

struct HydratedCacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t skipped_vram_headroom = 0;
    size_t entries = 0;
    size_t bytes = 0;
};

template <typename Payload>
class TenantHydratedCache {
public:
    explicit TenantHydratedCache(HydratedCacheConfig cfg = {}) : cfg_(cfg) {}

    void configure(HydratedCacheConfig cfg) {
        std::lock_guard<std::mutex> lk(mu_);
        cfg_ = cfg;
        evict_to_fit_locked(0u);
    }

    const HydratedCacheConfig& config() const noexcept { return cfg_; }

    bool contains(const HydratedCacheKey& key) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (cfg_.max_entries == 0u || cfg_.max_bytes == 0u) return false;
        return index_.find(key) != index_.end();
    }

    // Look up by strict tenant-isolated key; promotes hit to MRU.
    Payload* get(const HydratedCacheKey& key) {
        std::lock_guard<std::mutex> lk(mu_);
        if (cfg_.max_entries == 0u || cfg_.max_bytes == 0u) {
            ++stats_.misses;
            return nullptr;
        }
        auto it = index_.find(key);
        if (it == index_.end()) {
            ++stats_.misses;
            return nullptr;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        ++stats_.hits;
        return &it->second->payload;
    }

    // Reserve capacity against entry/byte budgets AND live VRAM headroom (`free_vram_fn()`).
    // Evicts LRU entries (destroying their Payloads to free VRAM) before re-checking headroom.
    // Returns false if entry_bytes exceeds budget or VRAM headroom cannot be satisfied.
    template <typename FreeVramFn>
    bool prepare_insert(size_t entry_bytes, FreeVramFn&& free_vram_fn) {
        std::lock_guard<std::mutex> lk(mu_);
        if (cfg_.max_entries == 0u || cfg_.max_bytes == 0u || entry_bytes == 0u ||
            entry_bytes > cfg_.max_bytes) {
            ++stats_.skipped_vram_headroom;
            return false;
        }
        evict_to_fit_locked(entry_bytes);
        while (true) {
            const size_t free_vram = free_vram_fn();
            if (free_vram >= cfg_.min_free_vram_bytes &&
                free_vram - cfg_.min_free_vram_bytes >= entry_bytes) {
                return true;
            }
            if (lru_.empty()) {
                ++stats_.skipped_vram_headroom;
                return false;
            }
            evict_one_locked();
        }
    }

    void put(const HydratedCacheKey& key, size_t entry_bytes, Payload&& payload) {
        std::lock_guard<std::mutex> lk(mu_);
        if (cfg_.max_entries == 0u || cfg_.max_bytes == 0u || entry_bytes > cfg_.max_bytes) return;
        auto existing = index_.find(key);
        if (existing != index_.end()) {
            stats_.bytes -= existing->second->bytes;
            lru_.erase(existing->second);
            index_.erase(existing);
            stats_.entries = lru_.size();
        }
        evict_to_fit_locked(entry_bytes);
        lru_.push_front(Entry{key, entry_bytes, std::move(payload)});
        index_[key] = lru_.begin();
        stats_.bytes += entry_bytes;
        stats_.entries = lru_.size();
    }

    size_t invalidate_tenant(const std::string& tenant_id) {
        std::lock_guard<std::mutex> lk(mu_);
        size_t removed = 0;
        for (auto it = lru_.begin(); it != lru_.end();) {
            if (it->key.tenant_id == tenant_id) {
                stats_.bytes -= it->bytes;
                index_.erase(it->key);
                it = lru_.erase(it);
                ++removed;
            } else {
                ++it;
            }
        }
        stats_.entries = lru_.size();
        return removed;
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        index_.clear();
        lru_.clear();
        stats_.bytes = 0;
        stats_.entries = 0;
    }

    HydratedCacheStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

private:
    struct Entry {
        HydratedCacheKey key;
        size_t bytes = 0;
        Payload payload;
    };

    void evict_one_locked() {
        if (lru_.empty()) return;
        const Entry& back = lru_.back();
        stats_.bytes -= back.bytes;
        index_.erase(back.key);
        lru_.pop_back();
        stats_.entries = lru_.size();
        ++stats_.evictions;
    }

    void evict_to_fit_locked(size_t need_bytes) {
        while (!lru_.empty() &&
               (lru_.size() >= cfg_.max_entries || stats_.bytes + need_bytes > cfg_.max_bytes)) {
            evict_one_locked();
        }
    }

    mutable std::mutex mu_;
    HydratedCacheConfig cfg_;
    std::list<Entry> lru_;
    std::unordered_map<HydratedCacheKey, typename std::list<Entry>::iterator, HydratedCacheKeyHash> index_;
    HydratedCacheStats stats_;
};

// Reusable Phase-2 rollback guard executing a noexcept cleanup callback on scope exit unless disarmed.
struct Phase2RollbackGuard {
    std::function<void()> on_rollback;
    bool armed = false;
    explicit Phase2RollbackGuard(std::function<void()> fn) : on_rollback(std::move(fn)), armed(true) {}
    void disarm() noexcept { armed = false; }
    void trigger_now() noexcept {
        if (!armed) return;
        armed = false;
        if (on_rollback) {
            try {
                on_rollback();
            } catch (...) {
            }
        }
    }
    ~Phase2RollbackGuard() noexcept { trigger_now(); }
    Phase2RollbackGuard(const Phase2RollbackGuard&) = delete;
    Phase2RollbackGuard& operator=(const Phase2RollbackGuard&) = delete;
};

}  // namespace tintero::mongrelkv
