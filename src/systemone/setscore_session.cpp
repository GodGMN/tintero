#include "setscore_session.hpp"
#include "score_session.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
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

std::vector<int> parse_positive_list(std::string_view csv, const std::string& what) {
    if (csv.empty()) fail("invalid_request", what + ": empty list");
    if (csv == "-") fail("invalid_request", what + ": empty list");
    const auto parts = split_char(csv, ',');
    std::vector<int> out;
    out.reserve(parts.size());
    for (const auto part : parts) {
        if (part.empty()) fail("invalid_request", what + ": empty entry");
        const long long value = parse_decimal(part, what);
        if (value < 1 || value > std::numeric_limits<int>::max())
            fail("invalid_request", what + ": entries must be positive integers");
        out.push_back(static_cast<int>(value));
    }
    return out;
}

std::vector<int> parse_slots(std::string_view csv, const std::string& what) {
    if (csv.empty() || csv == "-") fail("invalid_request", what + ": empty slot list");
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

std::vector<std::vector<int>> parse_candidates(std::string_view text, int vocab, const SetLimits& limits,
                                               const std::string& what) {
    if (text.empty()) fail("invalid_request", what + ": empty candidate lists");
    const auto lists = split_char(text, ';');
    std::vector<std::vector<int>> out;
    out.reserve(lists.size());
    for (size_t i = 0; i < lists.size(); ++i) {
        if (lists[i].empty())
            fail("invalid_request", what + ": empty candidate list " + std::to_string(i));
        auto ids = parse_ids(lists[i], false, vocab, what + " candidate list " + std::to_string(i));
        if (static_cast<int>(ids.size()) > limits.max_candidates)
            fail("invalid_request", what + ": candidate list " + std::to_string(i) + " has " +
                                        std::to_string(ids.size()) + " ids, limit is " +
                                        std::to_string(limits.max_candidates));
        out.push_back(std::move(ids));
    }
    return out;
}

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void fill_slot(const std::vector<float>& slot_logits, const std::vector<int>& candidates,
               std::vector<float>& out, int row_index) {
    if (slot_logits.size() != candidates.size())
        throw std::runtime_error("SETSCORE engine returned wrong candidate count for set " +
                                 std::to_string(row_index));
    out.resize(candidates.size());
    for (size_t k = 0; k < candidates.size(); ++k) {
        const float value = slot_logits[k];
        if (!std::isfinite(value))
            throw std::runtime_error("set " + std::to_string(row_index) + " candidate " +
                                     std::to_string(k) + ": non-finite logit");
        out[k] = value;
    }
}

} // namespace

std::string setscore_error_rid(std::string_view line) {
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

SetScoreRequest parse_set_score_line(std::string_view line, int vocab, int context,
                                     const SetLimits& limits, std::string* rid_out) {
    const std::string fallback_rid = setscore_error_rid(line);
    if (rid_out) *rid_out = fallback_rid;
    if (vocab <= 0 || context <= 0) fail("engine_error", "engine vocabulary/context must be positive");

    const auto tokens = split_ws(line);
    if (tokens.empty() || tokens[0] != "SETSCORE") fail("invalid_request", "expected SETSCORE line");
    if (tokens.size() < 2) fail("invalid_request", "missing SETSCORE arguments");

    std::string rid;
    bool have_rid = false, have_v = false, have_prefix = false;
    std::string_view version_value, prefix_value;
    std::vector<std::string_view> set_values;

    for (size_t i = 1; i < tokens.size(); ++i) {
        const auto token = tokens[i];
        const size_t eq = token.find('=');
        if (eq == std::string_view::npos || eq == 0)
            fail("invalid_request", "expected key=value in SETSCORE line");
        const auto key = token.substr(0, eq);
        const auto value = token.substr(eq + 1);
        if (value.empty()) fail("invalid_request", std::string(key) + " has an empty value");
        if (key == "rid") {
            if (have_rid) fail("invalid_request", "duplicate key 'rid'");
            if (!valid_rid(value)) fail("invalid_request", "rid must match [0-9]{1,18}");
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
        } else if (key == "set") {
            set_values.push_back(value);
        } else {
            fail("invalid_request", "unknown field '" + std::string(key) + "'");
        }
    }
    if (!have_rid) fail("invalid_request", "missing rid");
    if (!have_v) fail("invalid_request", "missing v");
    if (!have_prefix) fail("invalid_request", "missing prefix");
    if (set_values.empty()) fail("invalid_request", "a SETSCORE request needs at least one set");
    if (version_value != "1")
        fail("invalid_request", "unsupported SETSCORE version '" + std::string(version_value) + "'");
    if (rid_out) *rid_out = rid;
    if (static_cast<long long>(set_values.size()) > limits.max_sets)
        fail("invalid_request", "too many sets: " + std::to_string(set_values.size()) + ", limit is " +
                                    std::to_string(limits.max_sets));

    SetScoreRequest request;
    request.rid = rid;
    request.prefix_ids = parse_ids(prefix_value, true, vocab, "prefix");
    if (request.prefix_ids.empty())
        fail("invalid_request", "prefix must not be empty");
    const long long prefix_len = static_cast<long long>(request.prefix_ids.size());
    if (prefix_len > context)
        fail("too_long", "prefix has " + std::to_string(prefix_len) + " tokens, exceeding engine context " +
                             std::to_string(context));

    request.sets.reserve(set_values.size());
    for (size_t s = 0; s < set_values.size(); ++s) {
        const std::string what = "set " + std::to_string(s);
        const auto fields = split_char(set_values[s], '/');
        if (fields.size() != 4)
            fail("invalid_request", what + ": expected <q_lens>/<slots>/<candidates>/<suffix>");
        SetRowRequest row;
        row.q_lens = parse_positive_list(fields[0], what + " q_lens");
        row.slots = parse_slots(fields[1], what + " slots");
        row.candidate_ids = parse_candidates(fields[2], vocab, limits, what);
        row.suffix_ids = parse_ids(fields[3], true, vocab, what + " suffix");

        if (static_cast<long long>(row.q_lens.size()) > limits.max_questions)
            fail("invalid_request", what + ": too many questions: " + std::to_string(row.q_lens.size()) +
                                        ", limit is " + std::to_string(limits.max_questions));
        if (static_cast<long long>(row.slots.size()) > limits.max_slots)
            fail("invalid_request", what + ": too many slots: " + std::to_string(row.slots.size()) +
                                        ", limit is " + std::to_string(limits.max_slots));
        if (row.slots.size() != row.candidate_ids.size())
            fail("invalid_request", what + ": " + std::to_string(row.slots.size()) + " slots but " +
                                        std::to_string(row.candidate_ids.size()) + " candidate lists");
        long long q_sum = 0;
        for (int q : row.q_lens) q_sum += q;
        if (q_sum != static_cast<long long>(row.suffix_ids.size()))
            fail("invalid_request", what + ": q_lens sum " + std::to_string(q_sum) +
                                        " does not match suffix length " +
                                        std::to_string(row.suffix_ids.size()));
        const long long total = prefix_len + static_cast<long long>(row.suffix_ids.size());
        if (total > context)
            fail("too_long", what + " has " + std::to_string(total) +
                                 " tokens, exceeding engine context " + std::to_string(context));
        if (total > limits.max_tokens)
            fail("too_long", what + " has " + std::to_string(total) +
                                 " tokens, exceeding setscore_max_tokens " +
                                 std::to_string(limits.max_tokens));
        for (size_t k = 0; k < row.slots.size(); ++k) {
            const long long slot = row.slots[k];
            if (slot < prefix_len || slot >= total)
                fail("invalid_request", what + ": slot " + std::to_string(slot) + " outside " +
                                            std::to_string(prefix_len) + ".." + std::to_string(total - 1));
            if (k && row.slots[k] <= row.slots[k - 1])
                fail("invalid_request", what + ": slots must be strictly increasing");
        }
        long long cursor = prefix_len;
        size_t slot_index = 0;
        for (size_t q = 0; q < row.q_lens.size(); ++q) {
            const long long end = cursor + row.q_lens[q] - 1;
            if (slot_index >= row.slots.size() || row.slots[slot_index] > end)
                fail("invalid_request", what + ": question " + std::to_string(q) +
                                            " has no answer slot in its span");
            long long last = -1;
            while (slot_index < row.slots.size() && row.slots[slot_index] <= end) {
                if (row.slots[slot_index] < cursor)
                    fail("invalid_request", what + ": slot " + std::to_string(row.slots[slot_index]) +
                                                " outside question " + std::to_string(q) + " span");
                last = row.slots[slot_index];
                ++slot_index;
            }
            if (last != end)
                fail("invalid_request", what + ": question " + std::to_string(q) + " last slot " +
                                            std::to_string(last) + " must end at its last token " +
                                            std::to_string(end));
            cursor = end + 1;
        }
        if (slot_index != row.slots.size())
            fail("invalid_request", what + ": slot outside question spans");
        request.sets.push_back(std::move(row));
    }
    return request;
}

SetScoreResult run_set_score(const SetScoreRequest& request, SetScoreEngine& engine,
                             int vocab, int context) {
    if (request.sets.empty()) fail("invalid_request", "a SETSCORE request needs at least one set");
    if (request.rid.empty()) fail("invalid_request", "missing rid");
    SetScoreResult result;
    result.sets = static_cast<int>(request.sets.size());
    result.prefix_tokens = static_cast<int>(request.prefix_ids.size());
    result.set_tokens = 0;
    result.prefill_ms = 0.0;
    result.logits.resize(request.sets.size());

    const auto start = Clock::now();
    std::vector<int> tokens;
    for (size_t s = 0; s < request.sets.size(); ++s) {
        const auto& row = request.sets[s];
        const long long total = static_cast<long long>(request.prefix_ids.size()) +
                                static_cast<long long>(row.suffix_ids.size());
        if (total > context)
            fail("too_long", "set " + std::to_string(s) + " exceeds engine context");
        result.set_tokens += static_cast<int>(row.suffix_ids.size());
        tokens.clear();
        tokens.reserve(static_cast<size_t>(total));
        tokens.insert(tokens.end(), request.prefix_ids.begin(), request.prefix_ids.end());
        tokens.insert(tokens.end(), row.suffix_ids.begin(), row.suffix_ids.end());

        std::vector<std::vector<float>> raw;
        engine.score_set(request.rid, static_cast<int>(s), tokens,
                         static_cast<int>(request.prefix_ids.size()), row.q_lens,
                         row.slots, row.candidate_ids, vocab, raw);
        if (raw.size() != row.slots.size())
            throw std::runtime_error("SETSCORE engine returned " + std::to_string(raw.size()) +
                                     " slots, expected " + std::to_string(row.slots.size()));
        result.logits[s].resize(row.slots.size());
        for (size_t k = 0; k < row.slots.size(); ++k)
            fill_slot(raw[k], row.candidate_ids[k], result.logits[s][k], static_cast<int>(s));
    }
    result.sets_ms = elapsed_ms(start);
    return result;
}

std::string format_set_sl_line(const std::string& rid, int set_index, int slot_index,
                               const std::vector<float>& values) {
    std::string out = "SL " + rid + " " + std::to_string(set_index) + " " +
                      std::to_string(slot_index) + " ";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) out.push_back(',');
        out += format_logit(values[i]);
    }
    return out;
}

std::string format_set_sdone_line(const std::string& rid, const SetScoreResult& result) {
    char buffer[320];
    const int n = std::snprintf(buffer, sizeof(buffer),
                                "SDONE %s sets=%d prefix_tokens=%d set_tokens=%d prefill_ms=%.3f sets_ms=%.3f",
                                rid.c_str(), result.sets, result.prefix_tokens, result.set_tokens,
                                result.prefill_ms, result.sets_ms);
    if (n <= 0 || static_cast<size_t>(n) >= sizeof(buffer))
        throw std::runtime_error("failed to format SDONE");
    return std::string(buffer, static_cast<size_t>(n));
}

bool handle_set_score_line(std::string_view line, int vocab, int context,
                           const SetLimits& limits, SetScoreEngine& engine,
                           const std::function<void(const std::string&)>& emit_line) {
    std::string rid = setscore_error_rid(line);
    try {
        SetScoreRequest request = parse_set_score_line(line, vocab, context, limits, &rid);
        SetScoreResult result = run_set_score(request, engine, vocab, context);
        for (size_t s = 0; s < result.logits.size(); ++s) {
            for (size_t k = 0; k < result.logits[s].size(); ++k) {
                emit_line(format_set_sl_line(request.rid, static_cast<int>(s), static_cast<int>(k),
                                             result.logits[s][k]));
            }
        }
        emit_line(format_set_sdone_line(request.rid, result));
        return true;
    } catch (const ScoreError& error) {
        emit_line(format_serr_line(rid, error.code, error.message));
        return false;
    } catch (const std::exception& error) {
        emit_line(format_serr_line(rid, "engine_error", error.what()));
        return false;
    } catch (...) {
        emit_line(format_serr_line(rid, "engine_error", "unknown SETSCORE failure"));
        return false;
    }
}

} // namespace systemone
