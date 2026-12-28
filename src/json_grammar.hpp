#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tintero::json_grammar {

// Raised when a JSON Schema is malformed, uses unsupported keywords, has
// cyclic/invalid $ref pointers, or exceeds compilation safety limits.
// The HTTP layer maps this to a 400 Bad Request error.
struct SchemaError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

// Deterministic SplitMix64 seed derived from (base_seed, position) used only
// when lazy rejection sampling must redraw after an illegal GPU token.
// Because the primary request RNG is never touched on the happy path, outputs
// stay bit-identical to unconstrained decoding whenever no rejection occurs.
inline uint64_t rejection_rng_seed(uint64_t base_seed, uint64_t pos) noexcept {
    uint64_t x = base_seed ^ (pos * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Decode a lowercase/uppercase hex-encoded UTF-8 schema string from the engine
// wire protocol (e.g. `json_schema=<hex>`). Throws SchemaError on bad hex.
std::string hex_decode_schema(std::string_view hex);

// Encode a UTF-8 schema string as lowercase hex for wire transport.
std::string hex_encode_schema(std::string_view text);

// Decode a single GGUF GPT-2 byte-level BPE token spelling into raw UTF-8 bytes.
std::string decode_gpt2_token(std::string_view token);

// Decode a single GGUF SentencePiece ("llama") token spelling into raw UTF-8 bytes.
std::string decode_spm_token(std::string_view token);

// Pre-indexed token vocabulary with a byte-level prefix trie and string-safety
// metadata for fast mask computation on the cold rejection path.
class Vocab {
public:
    Vocab();
    ~Vocab();
    Vocab(Vocab&&) noexcept;
    Vocab& operator=(Vocab&&) noexcept;
    Vocab(const Vocab&) = delete;
    Vocab& operator=(const Vocab&) = delete;

    // Build from already-decoded raw byte pieces (useful for host tests and byte tokenizers).
    static Vocab from_raw_pieces(const std::vector<std::string>& pieces,
                                 const std::vector<bool>& is_special = {});

    // Build directly from GGUF metadata:
    //   tokens: tokenizer.ggml.tokens
    //   token_types: tokenizer.ggml.token_type (optional; 3=CONTROL, 4=USER_DEFINED, 5=UNUSED, 6=BYTE)
    //   tokenizer_model: tokenizer.ggml.model ("gpt2", "llama", etc.)
    static Vocab from_gguf(const std::vector<std::string>& tokens,
                           const std::vector<int32_t>& token_types,
                           std::string_view tokenizer_model);

    size_t size() const noexcept;
    bool empty() const noexcept { return size() == 0; }
    std::string_view piece(int token_id) const noexcept;
    bool is_special(int token_id) const noexcept;
    int find_token_id(std::string_view exact_piece) const noexcept;

    struct Impl;
    const Impl* impl() const noexcept { return impl_.get(); }

private:
    explicit Vocab(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// Immutable compiled representation of a JSON Schema. Thread-safe to share
// across concurrent requests.
class CompiledSchema {
public:
    CompiledSchema();
    ~CompiledSchema();
    CompiledSchema(const CompiledSchema&);
    CompiledSchema& operator=(const CompiledSchema&);
    CompiledSchema(CompiledSchema&&) noexcept;
    CompiledSchema& operator=(CompiledSchema&&) noexcept;

    // Compile a JSON Schema string into the internal byte/token automaton IR.
    // Throws SchemaError on invalid JSON, unsupported keywords, bad/cyclic $ref,
    // or exceeded node/depth limits.
    static CompiledSchema compile(std::string_view schema_json, bool strict_object_root = false);

    // Built-in schema for {"type":"object"} (response_format: json_object).
    static CompiledSchema json_object();

    // Built-in schema accepting any valid RFC 8259 JSON value.
    static CompiledSchema any_json();

    struct Impl;
    const Impl* impl() const noexcept { return impl_.get(); }

private:
    explicit CompiledSchema(std::shared_ptr<const Impl> impl);
    std::shared_ptr<const Impl> impl_;
};

enum class ThinkMode : uint8_t {
    Disabled = 0, // JSON starts immediately.
    InThink = 1,  // Prompt already opened <think>; wait for </think> (or think_end_id) then JSON.
    Optional = 2, // Model may optionally emit <think>...</think> before JSON.
};

struct ThinkConfig {
    ThinkMode mode = ThinkMode::Disabled;
    int think_start_id = -1;
    int think_end_id = -1;
    std::string start_tag = "<think>";
    std::string end_tag = "</think>";
};

struct LazySampleStats {
    uint64_t checked = 0;
    uint64_t rejected = 0;
    uint64_t logit_syncs = 0;
};

// Stateful incremental byte/token grammar runner for one active generation.
// Supports fast token validation (<1 us), trie-accelerated full-vocab mask
// construction on rejection, thinking blocks, and O(1) snapshot/rollback for
// speculative verification.
class GrammarSession {
public:
    GrammarSession(const CompiledSchema& schema,
                   const Vocab& vocab,
                   std::vector<int> stop_ids,
                   ThinkConfig think = {});
    ~GrammarSession();
    GrammarSession(const GrammarSession&);
    GrammarSession& operator=(const GrammarSession&);
    GrammarSession(GrammarSession&&) noexcept;
    GrammarSession& operator=(GrammarSession&&) noexcept;

    // Opaque, copyable snapshot for clean rollback under speculative decoding.
    struct Snapshot {
        struct Impl;
        std::shared_ptr<const Impl> impl;
    };

    Snapshot snapshot() const;
    void restore(const Snapshot& snap);

    // Fast path: check if `token_id` is legal from the current state without mutating it.
    bool is_token_allowed(int token_id) const;

    // Advance the state by `token_id`. Returns false (leaving state unchanged) if illegal.
    bool accept_token(int token_id);

    // Byte-level helpers (useful for tests and streaming diagnostics).
    bool can_accept_byte(uint8_t byte) const;
    bool accept_byte(uint8_t byte);
    bool accept_bytes(std::string_view bytes);

    // True when the JSON document is complete and a stop/EOS token is valid.
    bool is_complete() const;

    // True while currently inside a <think>...</think> reasoning block.
    bool in_think() const;

    // Cold path: fill `mask` (sized to vocab.size()) with 1 for allowed tokens and 0 for forbidden.
    void compute_allowed_mask(std::vector<uint8_t>& mask) const;

    size_t vocab_size() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Lazy rejection sampling hook:
// 1. Checks `session.is_token_allowed(proposed_token)` without touching GPU logits.
// 2. If legal: advances `session` and returns `proposed_token` with zero overhead.
// 3. If illegal: calls `fetch_full_logits()` to synchronize the full logit row to CPU,
//    computes the grammar mask, sets forbidden logits to -inf, redraws using a
//    deterministic RNG seeded from rejection_rng_seed(base_seed, pos), advances
//    `session`, and returns the redrawn token.
int lazy_reject_or_accept(
    GrammarSession& session,
    int proposed_token,
    uint64_t base_seed,
    uint64_t pos,
    const std::function<const float*()>& fetch_full_logits,
    const std::function<int(const float* masked_logits, int vocab_size, std::mt19937_64& rng)>& masked_sample,
    LazySampleStats* stats = nullptr);

// Convenience helper for verifying without mutating the session: returns the legal token
// (either proposed_token on the fast path, or a deterministic masked redraw on rejection)
// WITHOUT advancing `session` (caller calls `session.accept_token(tok)` once committed).
int lazy_check_and_redraw(
    const GrammarSession& session,
    int proposed_token,
    uint64_t base_seed,
    uint64_t pos,
    const std::function<const float*()>& fetch_full_logits,
    const std::function<int(const float* masked_logits, int vocab_size, std::mt19937_64& rng)>& masked_sample,
    LazySampleStats* stats = nullptr);

}  // namespace tintero::json_grammar
