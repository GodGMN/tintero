#include "score_session.hpp"
#include "score_profile.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace systemone {
namespace {

using Clock = std::chrono::steady_clock;

[[noreturn]] void fail(const char* code, const std::string& message) {
    throw ScoreError{code, message};
}

bool valid_rid(std::string_view rid) {
    if (rid.empty() || rid.size() > 18) return false;
    for (char ch : rid) {
        if (ch < '0' || ch > '9') return false;
    }
    return true;
}

std::vector<std::string_view> split_ws(std::string_view line) {
    std::vector<std::string_view> out;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r' || line[i] == '\n')) ++i;
        if (i >= line.size()) break;
        const size_t start = i;
        while (i < line.size() && line[i] != ' ' && line[i] != '\t' && line[i] != '\r' && line[i] != '\n') ++i;
        out.push_back(line.substr(start, i - start));
    }
    return out;
}

std::vector<std::string_view> split_char(std::string_view text, char sep) {
    std::vector<std::string_view> out;
    size_t start = 0;
    for (;;) {
        const size_t pos = text.find(sep, start);
        if (pos == std::string_view::npos) {
            out.push_back(text.substr(start));
            return out;
        }
        out.push_back(text.substr(start, pos - start));
        start = pos + 1;
    }
}

long long parse_decimal(std::string_view text, const std::string& what) {
    if (text.empty()) fail("invalid_request", what + ": empty integer");
    for (char ch : text) {
        if (ch < '0' || ch > '9') fail("invalid_request", what + ": invalid integer '" + std::string(text) + "'");
    }
    long long value = 0;
    const auto res = std::from_chars(text.data(), text.data() + text.size(), value);
    if (res.ec != std::errc{} || res.ptr != text.data() + text.size())
        fail("invalid_request", what + ": invalid integer '" + std::string(text) + "'");
    return value;
}

std::vector<int> parse_ids(std::string_view csv, bool allow_dash, int vocab, const std::string& what) {
    std::vector<int> ids;
    if (csv == "-") {
        if (!allow_dash) fail("invalid_request", what + ": '-' is not a valid list here");
        return ids;
    }
    if (csv.empty()) fail("invalid_request", what + ": empty list");
    const auto parts = split_char(csv, ',');
    ids.reserve(parts.size());
    for (const auto part : parts) {
        if (part.empty()) fail("invalid_request", what + ": empty token id");
        const long long value = parse_decimal(part, what);
        if (value < 0 || value >= vocab)
            fail("invalid_request", what + ": token id " + std::to_string(value) + " outside 0.." +
                                        std::to_string(vocab - 1));
        ids.push_back(static_cast<int>(value));
    }
    return ids;
}

std::vector<int> parse_slots(std::string_view csv, const std::string& what) {
    if (csv.empty()) fail("invalid_request", what + ": empty slot list");
    if (csv == "-") fail("invalid_request", what + ": empty slot list");
    const auto parts = split_char(csv, ',');
    std::vector<int> slots;
    slots.reserve(parts.size());
    for (const auto part : parts) {
        if (part.empty()) fail("invalid_request", what + ": empty slot");
        const long long value = parse_decimal(part, what);
        if (value < 0 || value > std::numeric_limits<int>::max())
            fail("invalid_request", what + ": slot " + std::to_string(value) + " out of range");
        slots.push_back(static_cast<int>(value));
    }
    return slots;
}

std::vector<std::vector<int>> parse_candidates(std::string_view text, int vocab, const ScoreLimits& limits,
                                               const std::string& what) {
    if (text.empty()) fail("invalid_request", what + ": empty candidate lists");
    const auto lists = split_char(text, ';');
    std::vector<std::vector<int>> out;
    out.reserve(lists.size());
    for (size_t i = 0; i < lists.size(); ++i) {
        if (lists[i].empty())
            fail("invalid_request", what + ": empty candidate list " + std::to_string(i));
        auto ids = parse_ids(lists[i], false, vocab,
                             what + " candidate list " + std::to_string(i));
        if (static_cast<int>(ids.size()) > limits.max_candidates)
            fail("invalid_request", what + ": candidate list " + std::to_string(i) + " has " +
                                        std::to_string(ids.size()) + " ids, limit is " +
                                        std::to_string(limits.max_candidates));
        out.push_back(std::move(ids));
    }
    return out;
}

std::string sanitize_message(std::string_view message, const std::string& fallback) {
    std::string out;
    out.reserve(message.size());
    for (char ch : message) {
        const unsigned char uch = static_cast<unsigned char>(ch);
        if (ch == '\n' || ch == '\r' || ch == '\t')
            out.push_back(' ');
        else if (uch < 32)
            out.push_back(' ');
        else
            out.push_back(ch);
    }
    if (out.empty()) out = fallback;
    return out;
}

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Scope the profiling request id to the active SCORE call: restore whatever
// thread-local id was active before on every exit (success or error).
class RequestIdGuard {
public:
    explicit RequestIdGuard(uint64_t id) : previous_(profile::current_request_id()) {
        profile::current_request_id() = id;
    }
    ~RequestIdGuard() { profile::current_request_id() = previous_; }
    RequestIdGuard(const RequestIdGuard&) = delete;
    RequestIdGuard& operator=(const RequestIdGuard&) = delete;

private:
    uint64_t previous_;
};

template <class Fn>
void timed_phase(ScoreEngine& engine, bool prof, const char* name, int tokens, int logits, Fn&& fn) {
    if (!prof) {
        fn();
        return;
    }
    profile::Range range(name);
    const double t0 = profile::now_us();
    try {
        fn();
    } catch (...) {
        const double t1 = profile::now_us();
        profile::log_line("phase req=%llu name=%s status=error host_us=%.1f tokens=%d logits=%d",
                          static_cast<unsigned long long>(profile::current_request_id()), name, t1 - t0,
                          tokens, logits);
        throw;
    }
    const double t1 = profile::now_us();
    engine.profile_sync();
    const double t2 = profile::now_us();
    profile::log_line("phase req=%llu name=%s status=ok host_us=%.1f sync_us=%.1f total_us=%.1f "
                      "tokens=%d logits=%d start_us=%.1f end_us=%.1f",
                      static_cast<unsigned long long>(profile::current_request_id()), name, t1 - t0,
                      t2 - t1, t2 - t0, tokens, logits, t0, t2);
}

// Fill one result slot from the last-position full logits row.
void fill_slot(const std::vector<float>& full, int vocab, const ScoreRowRequest& row, int slot_index,
               std::vector<float>& out, int row_index) {
    if (full.size() < static_cast<size_t>(vocab))
        fail("engine_error", "engine returned " + std::to_string(full.size()) + " logits for vocabulary " +
                                 std::to_string(vocab));
    const auto& cands = row.candidate_ids[static_cast<size_t>(slot_index)];
    out.resize(cands.size());
    for (size_t k = 0; k < cands.size(); ++k) {
        const int id = cands[k];
        if (id < 0 || id >= vocab)
            fail("engine_error", "candidate id out of range");  // already validated by parse
        const float value = full[static_cast<size_t>(id)];
        if (!std::isfinite(value))
            fail("engine_error", "row " + std::to_string(row_index) + " slot " +
                                     std::to_string(slot_index) + ": non-finite logit");
        out[k] = value;
    }
}

} // namespace

std::string score_error_rid(std::string_view line) {
    std::string found;
    int count = 0;
    for (const auto token : split_ws(line)) {
        if (!token.starts_with("rid=")) continue;
        ++count;
        const auto value = token.substr(4);
        if (valid_rid(value)) found = std::string(value);
    }
    return count == 1 && !found.empty() ? found : std::string("0");
}

ScoreRequest parse_score_line(std::string_view line, int vocab, int context, const ScoreLimits& limits,
                              std::string* rid_out) {
    const std::string fallback_rid = score_error_rid(line);
    if (rid_out) *rid_out = fallback_rid;
    if (vocab <= 0 || context <= 0) fail("engine_error", "engine vocabulary/context must be positive");

    const auto tokens = split_ws(line);
    if (tokens.empty() || tokens[0] != "SCORE") fail("invalid_request", "expected SCORE line");
    if (tokens.size() < 2) fail("invalid_request", "missing SCORE arguments");

    std::string rid;
    bool have_rid = false, have_v = false, have_prefix = false;
    std::string_view version_value, prefix_value;
    std::vector<std::string_view> row_values;

    for (size_t i = 1; i < tokens.size(); ++i) {
        const auto token = tokens[i];
        const size_t eq = token.find('=');
        if (eq == std::string_view::npos || eq == 0)
            fail("invalid_request", "expected key=value in SCORE line");
        const auto key = token.substr(0, eq);
        const auto value = token.substr(eq + 1);
        if (value.empty()) fail("invalid_request", std::string(key) + " has an empty value");
        if (key == "rid") {
            if (have_rid) fail("invalid_request", "duplicate key 'rid'");
            if (!valid_rid(value))
                fail("invalid_request", "rid must match [0-9]{1,18}");
            rid = std::string(value);
            have_rid = true;
        } else if (key == "v") {
            if (have_v) fail("invalid_request", "duplicate key 'v'");
            version_value = value;
            have_v = true;
        } else if (key == "prefix") {
            if (have_prefix) fail("invalid_request", "duplicate key 'prefix'");
            prefix_value = value;
            have_prefix = true;
        } else if (key == "row") {
            row_values.push_back(value);
        } else {
            fail("invalid_request", "unknown field '" + std::string(key) + "'");
        }
    }
    if (!have_rid) fail("invalid_request", "missing rid");
    if (!have_v) fail("invalid_request", "missing v");
    if (!have_prefix) fail("invalid_request", "missing prefix");
    if (row_values.empty()) fail("invalid_request", "a SCORE request needs at least one row");
    if (version_value != "2")
        fail("invalid_request", "unsupported SCORE version '" + std::string(version_value) + "'");
    if (rid_out) *rid_out = rid;

    if (static_cast<long long>(row_values.size()) > limits.max_rows)
        fail("invalid_request", "too many rows: " + std::to_string(row_values.size()) + ", limit is " +
                                    std::to_string(limits.max_rows));

    ScoreRequest request;
    request.rid = rid;
    request.prefix_ids = parse_ids(prefix_value, true, vocab, "prefix");
    const long long prefix_len = static_cast<long long>(request.prefix_ids.size());

    long long total_slots = 0;
    request.rows.reserve(row_values.size());
    for (size_t r = 0; r < row_values.size(); ++r) {
        const std::string what = "row " + std::to_string(r);
        const auto fields = split_char(row_values[r], '/');
        if (fields.size() != 3)
            fail("invalid_request", what + ": expected <slots>/<candidates>/<suffix>");
        ScoreRowRequest row;
        row.slots = parse_slots(fields[0], what + " slots");
        row.candidate_ids = parse_candidates(fields[1], vocab, limits, what);
        row.suffix_ids = parse_ids(fields[2], true, vocab, what + " suffix");
        if (row.slots.size() != row.candidate_ids.size())
            fail("invalid_request", what + ": " + std::to_string(row.slots.size()) + " slots but " +
                                        std::to_string(row.candidate_ids.size()) + " candidate lists");
        for (size_t s = 1; s < row.slots.size(); ++s) {
            if (row.slots[s] <= row.slots[s - 1])
                fail("invalid_request", what + ": slots must be strictly increasing");
        }
        total_slots += static_cast<long long>(row.slots.size());
        if (total_slots > limits.max_slots)
            fail("invalid_request", "too many slots: " + std::to_string(total_slots) + ", limit is " +
                                        std::to_string(limits.max_slots));
        const long long total = prefix_len + static_cast<long long>(row.suffix_ids.size());
        for (size_t s = 0; s < row.slots.size(); ++s) {
            const long long slot = row.slots[s];
            if (slot < 0 || slot >= total)
                fail("invalid_request", what + ": slot " + std::to_string(slot) + " outside 0.." +
                                            std::to_string(total - 1));
        }
        request.rows.push_back(std::move(row));
    }

    for (size_t r = 0; r < request.rows.size(); ++r) {
        const long long total = prefix_len + static_cast<long long>(request.rows[r].suffix_ids.size());
        if (total > context)
            fail("too_long", "row " + std::to_string(r) + " has " + std::to_string(total) +
                                 " tokens, exceeding engine context " + std::to_string(context));
    }
    return request;
}

ScoreResult run_score(const ScoreRequest& request, ScoreEngine& engine, int vocab, int context) {
    if (request.rows.empty()) fail("invalid_request", "a SCORE request needs at least one row");
    if (request.rid.empty()) fail("invalid_request", "missing rid");

    profile::Range request_range("score_request");
    const bool prof = profile::enabled();
    const double request_start_us = prof ? profile::now_us() : 0.0;
    std::optional<RequestIdGuard> request_id_guard;
    if (prof) {
        const uint64_t req_id = profile::next_request_id();
        request_id_guard.emplace(req_id);
        profile::log_line("req_begin req=%llu rid=%s rows=%zu prefix_tokens=%zu snapshot=%d start_us=%.1f",
                          static_cast<unsigned long long>(req_id), request.rid.c_str(),
                          request.rows.size(), request.prefix_ids.size(),
                          engine.supports_snapshot() ? 1 : 0, request_start_us);
    }
    auto finish_request = [&](const char* path) {
        if (!prof) return;
        const double end_us = profile::now_us();
        profile::log_line("req_end req=%llu path=%s total_us=%.1f start_us=%.1f end_us=%.1f",
                          static_cast<unsigned long long>(profile::current_request_id()), path,
                          end_us - request_start_us, request_start_us, end_us);
    };

    try {
    const int prefix_len = static_cast<int>(request.prefix_ids.size());
    ScoreResult result;
    result.rows = static_cast<int>(request.rows.size());
    result.prefix_tokens = prefix_len;
    result.row_tokens = 0;
    result.logits.resize(request.rows.size());
    for (size_t r = 0; r < request.rows.size(); ++r) {
        const auto& row = request.rows[r];
        result.row_tokens += static_cast<int>(row.suffix_ids.size());
        result.logits[r].resize(row.slots.size());
    }

    if (engine.supports_snapshot()) {
        // Group every slot that lies inside the shared prefix.  Those logits
        // depend only on prefix tokens, so they are captured once while the
        // prefix is prefilled (split at the requested positions).
        std::map<int, std::vector<std::pair<int, int>>> prefix_need;
        for (size_t r = 0; r < request.rows.size(); ++r) {
            const auto& row = request.rows[r];
            for (size_t s = 0; s < row.slots.size(); ++s) {
                const int slot = row.slots[s];
                if (slot < prefix_len)
                    prefix_need[slot].emplace_back(static_cast<int>(r), static_cast<int>(s));
            }
        }

        const auto prefill_start = Clock::now();
        if (prefix_len > 0) {
            timed_phase(engine, prof, "reset", 0, 0, [&] { engine.reset(); });
            int off = 0;
            for (const auto& [slot, needs] : prefix_need) {
                const int end = slot + 1;
                if (end > off) {
                    const int segment = end - off;
                    timed_phase(engine, prof, "prefill_prefix_chunk", segment, 1, [&] {
                        engine.prefill(request.prefix_ids.data() + off, segment, true);
                        const auto& full = engine.read_logits();
                        for (const auto& [r, s] : needs) {
                            const auto& row = request.rows[static_cast<size_t>(r)];
                            fill_slot(full, vocab, row, s,
                                      result.logits[static_cast<size_t>(r)][static_cast<size_t>(s)], r);
                        }
                    });
                    off = end;
                } else {
                    // A duplicate slot position would have been grouped in the same map entry.
                    throw std::logic_error("SCORE: overlapping prefix slot segments");
                }
            }
            if (off < prefix_len) {
                const int segment = prefix_len - off;
                timed_phase(engine, prof, "prefill_prefix_chunk", segment, 0, [&] {
                    engine.prefill(request.prefix_ids.data() + off, segment, false);
                });
            }
            timed_phase(engine, prof, "save_state", 0, 0, [&] { engine.save_state(); });
        }
        result.prefill_ms = elapsed_ms(prefill_start);

        const auto rows_start = Clock::now();
        for (size_t r = 0; r < request.rows.size(); ++r) {
            const auto& row = request.rows[r];
            if (prefix_len > 0) {
                timed_phase(engine, prof, "restore_state", 0, 0, [&] { engine.restore_state(); });
            } else {
                timed_phase(engine, prof, "reset", 0, 0, [&] { engine.reset(); });
            }

            // Slots at or after the prefix need the restored prefix + suffix
            // prefilled up to each requested position.
            std::map<int, std::vector<int>> suffix_need;
            for (size_t s = 0; s < row.slots.size(); ++s) {
                const int slot = row.slots[s];
                if (slot >= prefix_len) suffix_need[slot].push_back(static_cast<int>(s));
            }
            int off = 0;
            for (const auto& [slot, indices] : suffix_need) {
                const int end = slot - prefix_len + 1;
                if (end < off || end > static_cast<int>(row.suffix_ids.size()))
                    throw std::logic_error("SCORE: invalid suffix segment");
                if (end > off) {
                    const int segment = end - off;
                    timed_phase(engine, prof, "prefill_suffix_chunk", segment, 1, [&] {
                        engine.prefill(row.suffix_ids.data() + off, segment, true);
                        const auto& full = engine.read_logits();
                        for (int s : indices) {
                            fill_slot(full, vocab, row, s,
                                      result.logits[r][static_cast<size_t>(s)], static_cast<int>(r));
                        }
                    });
                    off = end;
                }
            }
        }
        result.rows_ms = elapsed_ms(rows_start);
        finish_request("snapshot");
        return result;
    }

    // Recompute path (no snapshots, e.g. SYCL phase 1): each row is evaluated
    // from a clean state over the full sequence prefix + suffix.
    result.prefill_ms = 0.0;
    const auto rows_start = Clock::now();
    std::vector<int> full_row;
    for (size_t r = 0; r < request.rows.size(); ++r) {
        const auto& row = request.rows[r];
        timed_phase(engine, prof, "reset", 0, 0, [&] { engine.reset(); });
        full_row.clear();
        full_row.reserve(request.prefix_ids.size() + row.suffix_ids.size());
        full_row.insert(full_row.end(), request.prefix_ids.begin(), request.prefix_ids.end());
        full_row.insert(full_row.end(), row.suffix_ids.begin(), row.suffix_ids.end());

        std::map<int, std::vector<int>> need;
        for (size_t s = 0; s < row.slots.size(); ++s) need[row.slots[s]].push_back(static_cast<int>(s));
        int off = 0;
        for (const auto& [slot, indices] : need) {
            const int end = slot + 1;
            if (end < off || end > static_cast<int>(full_row.size()))
                throw std::logic_error("SCORE: invalid row segment");
            if (end > off) {
                const int segment = end - off;
                timed_phase(engine, prof, "prefill_row_chunk", segment, 1, [&] {
                    engine.prefill(full_row.data() + off, segment, true);
                    const auto& full = engine.read_logits();
                    for (int s : indices) {
                        fill_slot(full, vocab, row, s, result.logits[r][static_cast<size_t>(s)],
                                  static_cast<int>(r));
                    }
                });
                off = end;
            }
        }
    }
    result.rows_ms = elapsed_ms(rows_start);
    finish_request("recompute");
    return result;
    } catch (...) {
        finish_request("error");
        throw;
    }
}

std::string format_logit(float value) {
    if (!std::isfinite(value)) throw std::invalid_argument("cannot format non-finite logit");
    char buffer[64];
    const int n = std::snprintf(buffer, sizeof(buffer), "%a", static_cast<double>(value));
    if (n <= 0 || static_cast<size_t>(n) >= sizeof(buffer))
        throw std::runtime_error("failed to format logit");
    return std::string(buffer, static_cast<size_t>(n));
}

std::string format_sl_line(const std::string& rid, int row, int slot_index, const std::vector<float>& values) {
    std::string out = "SL " + rid + " " + std::to_string(row) + " " + std::to_string(slot_index) + " ";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) out.push_back(',');
        out += format_logit(values[i]);
    }
    return out;
}

std::string format_sdone_line(const std::string& rid, const ScoreResult& result) {
    char buffer[320];
    const int n = std::snprintf(buffer, sizeof(buffer),
                                "SDONE %s rows=%d prefix_tokens=%d row_tokens=%d prefill_ms=%.3f rows_ms=%.3f",
                                rid.c_str(), result.rows, result.prefix_tokens, result.row_tokens,
                                result.prefill_ms, result.rows_ms);
    if (n <= 0 || static_cast<size_t>(n) >= sizeof(buffer))
        throw std::runtime_error("failed to format SDONE");
    return std::string(buffer, static_cast<size_t>(n));
}

std::string format_serr_line(const std::string& rid, const std::string& code, const std::string& message) {
    const std::string safe_rid = valid_rid(rid) ? rid : std::string("0");
    const std::string safe_code = code.empty() ? std::string("engine_error") : code;
    std::string out = "SERR " + safe_rid + " " + safe_code + " ";
    out += sanitize_message(message, safe_code);
    return out;
}

bool handle_score_line(std::string_view line, int vocab, int context, const ScoreLimits& limits,
                       ScoreEngine& engine, const std::function<void(const std::string&)>& emit_line) {
    std::string rid = score_error_rid(line);
    try {
        ScoreRequest request = parse_score_line(line, vocab, context, limits, &rid);
        ScoreResult result = run_score(request, engine, vocab, context);
        for (size_t r = 0; r < result.logits.size(); ++r) {
            for (size_t s = 0; s < result.logits[r].size(); ++s) {
                emit_line(format_sl_line(request.rid, static_cast<int>(r), static_cast<int>(s),
                                         result.logits[r][s]));
            }
        }
        emit_line(format_sdone_line(request.rid, result));
        return true;
    } catch (const ScoreError& e) {
        emit_line(format_serr_line(rid, e.code, e.message));
        return false;
    } catch (const std::exception& e) {
        emit_line(format_serr_line(rid, "engine_error", e.what()));
        return false;
    }
}

} // namespace systemone
