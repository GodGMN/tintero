#include "../src/systemone/score_profile.hpp"
#include "../src/systemone/score_session.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

class FakeEngine final : public systemone::ScoreEngine {
public:
    FakeEngine(int vocab, bool snapshot) : vocab_(vocab), snapshot_(snapshot) {}
    bool supports_snapshot() const override { return snapshot_; }
    void reset() override {
        ++resets_;
        pos_ = 0;
        seen_.clear();
        last_.clear();
        saved_valid_ = false;
    }
    void prefill(const int* tokens, int count, bool want_logits) override {
        if (fail_) throw std::runtime_error("injected engine failure");
        for (int i = 0; i < count; ++i) {
            seen_.push_back(tokens[i]);
            ++pos_;
        }
        if (want_logits) {
            long long sum = 0;
            for (int t : seen_) sum += t;
            last_.resize(static_cast<size_t>(vocab_));
            for (int i = 0; i < vocab_; ++i)
                last_[static_cast<size_t>(i)] =
                    static_cast<float>(sum) * 0.25f + static_cast<float>(i) * 0.5f +
                    static_cast<float>(pos_) * 0.125f;
            ++reads_;
        }
    }
    const std::vector<float>& read_logits() const override { return last_; }
    void save_state() override {
        if (!snapshot_) throw std::logic_error("no snapshots");
        saved_seen_ = seen_;
        saved_pos_ = pos_;
        saved_valid_ = true;
        ++saves_;
    }
    void restore_state() override {
        if (!snapshot_) throw std::logic_error("no snapshots");
        if (!saved_valid_) throw std::logic_error("restore before save");
        seen_ = saved_seen_;
        pos_ = saved_pos_;
        ++restores_;
    }

    int resets_ = 0, saves_ = 0, restores_ = 0, reads_ = 0;
    bool fail_ = false;

private:
    int vocab_;
    bool snapshot_;
    int pos_ = 0;
    std::vector<int> seen_, saved_seen_;
    int saved_pos_ = 0;
    bool saved_valid_ = false;
    std::vector<float> last_;
};

float expected_value(const std::vector<int>& prefix, const std::vector<int>& suffix, int slot, int candidate) {
    long long sum = 0;
    for (int i = 0; i <= slot; ++i) sum += (i < static_cast<int>(prefix.size()) ? prefix[i] : suffix[i - prefix.size()]);
    return static_cast<float>(sum) * 0.25f + static_cast<float>(candidate) * 0.5f +
           static_cast<float>(slot + 1) * 0.125f;
}

std::vector<std::string> run_request(FakeEngine& engine) {
    const std::string line =
        "SCORE rid=7 v=2 prefix=1,2,3,4 "
        "row=0,2,6/0,1;2,3,4;5/5,6,7 "
        "row=3,5/0,1,2;6,7/8,9";
    std::vector<std::string> out;
    const bool ok = systemone::handle_score_line(
        line, 12, 32, systemone::kDefaultScoreLimits, engine,
        [&](const std::string& l) { out.push_back(l); });
    check(ok, "handle_score_line failed");
    return out;
}

void test_snapshot_and_recompute() {
    for (bool snapshot : {true, false}) {
        FakeEngine engine(12, snapshot);
        const auto lines = run_request(engine);
        check(lines.size() == 6, "expected 5 SL + SDONE");
        const std::vector<int> prefix{1, 2, 3, 4};
        struct Slot { int row, k, slot; std::vector<int> cands; std::vector<int> suffix; };
        const std::vector<Slot> slots{
            {0, 0, 0, {0, 1}, {5, 6, 7}},
            {0, 1, 2, {2, 3, 4}, {5, 6, 7}},
            {0, 2, 6, {5}, {5, 6, 7}},
            {1, 0, 3, {0, 1, 2}, {8, 9}},
            {1, 1, 5, {6, 7}, {8, 9}},
        };
        for (size_t i = 0; i < slots.size(); ++i) {
            const auto& s = slots[i];
            std::string expected = "SL 7 " + std::to_string(s.row) + " " + std::to_string(s.k) + " ";
            for (size_t j = 0; j < s.cands.size(); ++j) {
                if (j) expected += ",";
                expected += systemone::format_logit(expected_value(prefix, s.suffix, s.slot, s.cands[j]));
            }
            check(lines[i] == expected, "SL line value/order mismatch");
        }
        check(lines[5].rfind("SDONE 7 rows=2 prefix_tokens=4 row_tokens=5 ", 0) == 0, "SDONE mismatch");
        if (snapshot) {
            check(engine.saves_ == 1 && engine.restores_ == 2 && engine.resets_ == 1,
                  "snapshot engine usage");
        } else {
            check(engine.saves_ == 0 && engine.restores_ == 0 && engine.resets_ == 2,
                  "recompute engine usage");
        }
    }
}

void test_errors() {
    FakeEngine engine(8, false);
    std::vector<std::string> out;
    auto run = [&](const char* line) {
        out.clear();
        return systemone::handle_score_line(line, 8, 4, systemone::kDefaultScoreLimits, engine,
                                            [&](const std::string& l) { out.push_back(l); });
    };
    check(!run("SCORE rid=1 v=1 prefix=- row=0/1/1"), "v=1 should fail");
    check(out.size() == 1 && out[0].rfind("SERR 1 invalid_request ", 0) == 0, "disarmed SERR rid/code");
    check(!run("SCORE v=2 prefix=- row=0/1/1"), "missing rid should fail");
    check(out.size() == 1 && out[0].rfind("SERR 0 invalid_request ", 0) == 0, "missing rid -> 0");
    check(!run("SCORE rid=2 v=2 prefix=- row=0/1/1,1,1,1,1"), "too_long should fail");
    check(out.size() == 1 && out[0].rfind("SERR 2 too_long ", 0) == 0, "too_long code");
    check(!run("SCORE rid=3 v=2 v=2 prefix=- row=0/1/1"), "duplicate key should fail");
    check(out.size() == 1 && out[0].rfind("SERR 3 invalid_request ", 0) == 0, "duplicate key");
    check(!run("SCORE rid=4 v=2 prefix=1 row=0,0/1;1/1,2"), "non-increasing slots should fail");
    check(out.size() == 1 && out[0].rfind("SERR 4 invalid_request ", 0) == 0, "slot order");
    engine.fail_ = true;
    check(!run("SCORE rid=5 v=2 prefix=1 row=0/0,1/2"), "engine exception should fail");
    check(out.size() == 1 && out[0].rfind("SERR 5 engine_error injected engine failure", 0) == 0,
          "engine_error SERR");
}

void test_profiling_request_id_scope() {
    systemone::profile::current_request_id() = 0;
    FakeEngine engine(12, true);
    const auto lines = run_request(engine);
    check(!lines.empty(), "SCORE produced output");
    check(systemone::profile::current_request_id() == 0,
          "SCORE leaked profiling request id after success");

    systemone::profile::current_request_id() = 4242;
    engine.fail_ = true;
    std::vector<std::string> out;
    const bool ok = systemone::handle_score_line(
        "SCORE rid=8 v=2 prefix=1 row=0/0/2", 12, 32, systemone::kDefaultScoreLimits, engine,
        [&](const std::string& l) { out.push_back(l); });
    check(!ok, "failing SCORE should fail");
    check(systemone::profile::current_request_id() == 4242,
          "SCORE leaked profiling request id after error");
    systemone::profile::current_request_id() = 0;
}

void test_format_helpers() {
    check(systemone::score_error_rid("SCORE rid=000123 v=2") == "000123", "numeric rid kept");
    check(systemone::score_error_rid("SCORE rid=1 rid=2 v=2") == "0", "repeated rid -> 0");
    check(systemone::score_error_rid("SCORE rid=-1 v=2") == "0", "invalid rid -> 0");
    const float v = 0.1f;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%a", static_cast<double>(v));
    check(systemone::format_logit(v) == buf, "format_logit is C %a");
    check(systemone::format_serr_line("9", "engine_error", "a\nb") == "SERR 9 engine_error a b",
          "SERR message sanitization");
    check(systemone::format_serr_line("bad", "engine_error", "") == "SERR 0 engine_error engine_error",
          "SERR fallback rid/message");
}

} // namespace

int main() {
    try {
        test_snapshot_and_recompute();
        test_errors();
        test_profiling_request_id_scope();
        test_format_helpers();
        std::puts("systemone score_session tests passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
