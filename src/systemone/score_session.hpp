#pragma once

// Backend-agnostic implementation of the System One ``SCORE`` command (contract v2).
//
// This module has no CUDA/HIP/SYCL headers: a backend supplies a ScoreEngine
// (reset, prefill, full float32 logits of the last position, and snapshot
// save/restore), and ScoreSession parses/validates the wire line, drives the
// engine with causal prefix snapshots, gathers candidate logits and formats
// SL / SDONE / SERR exactly as serve/systemone/wire.py specifies.

#include <cstddef>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace systemone {

struct ScoreLimits {
    int max_rows = 512;        // maximum row= entries in one request
    int max_slots = 4096;      // maximum total (row, slot) pairs in one request
    int max_candidates = 1024; // maximum candidate ids in any one slot
};

inline constexpr ScoreLimits kDefaultScoreLimits{};

struct ScoreRowRequest {
    std::vector<int> suffix_ids;
    std::vector<int> slots;                       // absolute positions in prefix + suffix
    std::vector<std::vector<int>> candidate_ids;  // one non-empty list per slot
};

struct ScoreRequest {
    std::string rid;
    std::vector<int> prefix_ids;
    std::vector<ScoreRowRequest> rows;
};

struct ScoreError {
    std::string code;     // invalid_request | too_long | engine_error
    std::string message;
};

// Abstract engine driven by ScoreSession.
//
// A sequence is evaluated from a clean ``reset()`` state by feeding tokens in
// order with ``prefill()``.  When ``want_logits`` is true, ``read_logits()``
// returns the full float32 output-head distribution of the last token of that
// call (the model output at that token's position).  No sampling, temperature,
// grammar, MTP/draft or top-k shortcut is ever used.
//
// With ``supports_snapshot() == true`` the caller prefills the shared prefix
// once, calls ``save_state()`` at the end of the prefix, and each row calls
// ``restore_state()`` before prefilling its suffix (split at slot boundaries).
// With ``supports_snapshot() == false`` each row is recomputed from
// ``reset()`` (accepted for SYCL in phase 1).
class ScoreEngine {
public:
    virtual ~ScoreEngine() = default;
    virtual bool supports_snapshot() const = 0;
    virtual void reset() = 0;
    virtual void prefill(const int* tokens, int count, bool want_logits) = 0;
    virtual const std::vector<float>& read_logits() const = 0;
    virtual void save_state() = 0;
    virtual void restore_state() = 0;
    // Called only when TINTERO_SCORE_PROFILE=1 is set, after each timed phase,
    // to attribute device work to the phase that launched it.
    virtual void profile_sync() {}
};

struct ScoreResult {
    int rows = 0;
    int prefix_tokens = 0; // length of the shared prefix in the request
    int row_tokens = 0;    // sum of all row suffix lengths in the request
    double prefill_ms = 0.0;
    double rows_ms = 0.0;
    // logits[row][slot_index][candidate_index]
    std::vector<std::vector<std::vector<float>>> logits;
};

// The rid to use in a SERR line for a malformed or disabled request: the
// single rid= value when it matches [0-9]{1,18}, else "0".
std::string score_error_rid(std::string_view line);

// Parse and validate one SCORE request line (v2, rid digits).  Throws
// ScoreError with code invalid_request or too_long.  ``rid_out`` always
// receives a wire-valid rid (the parsed rid on success, or
// ``score_error_rid(line)`` on failure).
ScoreRequest parse_score_line(std::string_view line, int vocab, int context, const ScoreLimits& limits,
                              std::string* rid_out = nullptr);

// Run a validated request against ``engine``.  Throws ScoreError (too_long
// should already be rejected by parse) or std::exception from the engine.
ScoreResult run_score(const ScoreRequest& request, ScoreEngine& engine, int vocab, int context);

// Wire formatting helpers.  Logits are IEEE float32 values written as C99
// ``%a`` of the value promoted to double.
std::string format_logit(float value);
std::string format_sl_line(const std::string& rid, int row, int slot_index, const std::vector<float>& values);
std::string format_sdone_line(const std::string& rid, const ScoreResult& result);
std::string format_serr_line(const std::string& rid, const std::string& code, const std::string& message);

// Parse, run and emit one complete response (SL* + SDONE, or one SERR).
// Returns true on success.  Request errors and engine exceptions are turned
// into SERR lines; this helper does not isolate/couple GEN state (the
// protocol dispatcher owns that around run_score).
bool handle_score_line(std::string_view line, int vocab, int context, const ScoreLimits& limits,
                       ScoreEngine& engine, const std::function<void(const std::string&)>& emit_line);

} // namespace systemone
