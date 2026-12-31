#pragma once

// Backend-agnostic implementation of the System One ``SETSCORE`` command (contract v1).
//
// A SETSCORE engine evaluates each packed set in one independent forward pass over
// prefix + suffix with set attention (see docs/systemone/CONTRACT.md section 7).  The
// engine interface receives exact token ids, the state length, q_lens, absolute slot
// positions and candidate token ids; it returns raw FP32 tied-head candidate logits
// for every slot.  No state is shared between sets or requests.

#include <cstddef>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace systemone {

struct SetLimits {
    int max_questions = 16;    // maximum questions (q_lens entries) per set
    int max_slots = 256;       // maximum slots per set
    int max_candidates = 1024; // maximum candidate ids per slot
    int max_sets = 512;        // maximum set= entries per request
    int max_tokens = 128000;   // provisional engine limit for prefix + suffix tokens per set
};

inline constexpr SetLimits kDefaultSetLimits{};

struct SetRowRequest {
    std::vector<int> q_lens;                       // positive spans partitioning suffix_ids
    std::vector<int> slots;                        // absolute positions in prefix + suffix, increasing
    std::vector<std::vector<int>> candidate_ids;   // one non-empty list per slot
    std::vector<int> suffix_ids;                   // tokens after the shared prefix
};

struct SetScoreRequest {
    std::string rid;
    std::vector<int> prefix_ids;
    std::vector<SetRowRequest> sets;
};

// Abstract engine driven by the SETSCORE session.
//
// ``score_set`` must run one clean, independent pass over ``tokens`` (length
// ``tokens.size()``, positions 0..T-1, state_len scope-0 tokens followed by one
// contiguous scope per q_lens entry) and return candidate logits for every slot
// (``logits_out[slot][candidate]``) obtained from the full FP32 tied output head.
// It must not reuse state between calls.
class SetScoreEngine {
public:
    virtual ~SetScoreEngine() = default;
    virtual void score_set(const std::string& rid, int set_index,
                           const std::vector<int>& tokens, int state_len,
                           const std::vector<int>& q_lens,
                           const std::vector<int>& slots,
                           const std::vector<std::vector<int>>& candidate_ids,
                           int vocab,
                           std::vector<std::vector<float>>& logits_out) = 0;
};

struct SetScoreResult {
    int sets = 0;
    int prefix_tokens = 0;
    int set_tokens = 0;
    double prefill_ms = 0.0;
    double sets_ms = 0.0;
    // logits[set][slot_index][candidate_index]
    std::vector<std::vector<std::vector<float>>> logits;
};

// The rid to use in a SERR line for a malformed or disabled request.
std::string setscore_error_rid(std::string_view line);

// Parse and validate one SETSCORE request line (v=1, rid digits). Throws
// ScoreError (`invalid_request` or `too_long`). `rid_out` receives the parsed
// rid on success or setscore_error_rid(line) on failure.
SetScoreRequest parse_set_score_line(std::string_view line, int vocab, int context,
                                     const SetLimits& limits,
                                     std::string* rid_out = nullptr);

// Run a validated request against `engine`. Throws ScoreError or std::exception.
SetScoreResult run_set_score(const SetScoreRequest& request, SetScoreEngine& engine,
                             int vocab, int context);

std::string format_set_sl_line(const std::string& rid, int set_index, int slot_index,
                               const std::vector<float>& values);
std::string format_set_sdone_line(const std::string& rid, const SetScoreResult& result);

// Parse, run and emit one complete response (SL* + SDONE, or one SERR).
// Returns true on success.
bool handle_set_score_line(std::string_view line, int vocab, int context,
                           const SetLimits& limits, SetScoreEngine& engine,
                           const std::function<void(const std::string&)>& emit_line);

} // namespace systemone
