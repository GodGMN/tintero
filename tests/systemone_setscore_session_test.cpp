#include "../src/systemone/setscore_session.hpp"
#include "../src/systemone/score_session.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

class FakeSetEngine final : public systemone::SetScoreEngine {
public:
    int calls = 0;
    std::vector<std::vector<int>> seen_tokens;
    std::vector<int> seen_state;
    void score_set(const std::string&, int, const std::vector<int>& tokens, int state_len,
                   const std::vector<int>&, const std::vector<int>& slots,
                   const std::vector<std::vector<int>>& candidates, int,
                   std::vector<std::vector<float>>& out) override {
        ++calls;
        seen_tokens.push_back(tokens);
        seen_state.push_back(state_len);
        out.resize(slots.size());
        for (size_t k = 0; k < slots.size(); ++k) {
            out[k].resize(candidates[k].size());
            long long sum = 0;
            for (int t : tokens) sum += t;
            for (size_t j = 0; j < candidates[k].size(); ++j)
                out[k][j] = float(sum) * 0.25f + float(slots[k]) * 0.5f +
                            float(candidates[k][j]) * 0.125f;
        }
    }
};

std::vector<std::string> run(systemone::SetScoreEngine& engine, const char* line,
                             int vocab = 32, int context = 64) {
    std::vector<std::string> out;
    systemone::handle_set_score_line(line, vocab, context, systemone::kDefaultSetLimits, engine,
                                     [&](const std::string& l) { out.push_back(l); });
    return out;
}

void test_sets() {
    FakeSetEngine engine;
    const char* line = "SETSCORE rid=7 v=1 prefix=1,2,3 "
                       "set=2/4/0,1/4,5 "
                       "set=2,1/4,5/2,3;9/5,6,7";
    auto out = run(engine, line);
    check(engine.calls == 2, "two independent passes");
    check(engine.seen_tokens.size() == 2 && engine.seen_tokens[0] == std::vector<int>({1, 2, 3, 4, 5}),
          "set 0 tokens");
    check(engine.seen_tokens[1] == std::vector<int>({1, 2, 3, 5, 6, 7}), "set 1 tokens");
    check(engine.seen_state == std::vector<int>({3, 3}), "state length");
    check(out.size() == 4, "3 SL + SDONE");
    check(out[0].rfind("SL 7 0 0 ", 0) == 0, "SL 0");
    check(out[3].rfind("SDONE 7 sets=2 prefix_tokens=3 set_tokens=5 ", 0) == 0, "SDONE fields");
}

void test_errors() {
    FakeSetEngine engine;
    auto e = run(engine, "SETSCORE rid=1 v=2 prefix=1 set=1/1/1/2");
    check(e.size() == 1 && e[0].rfind("SERR 1 invalid_request ", 0) == 0, "bad version");
    e = run(engine, "SETSCORE rid=2 v=1 prefix=1 set=1/1/1/2 set=1/2/1/3");
    check(e.size() == 1 && e[0].rfind("SERR 2 invalid_request ", 0) == 0, "span last slot");
    e = run(engine, "SETSCORE rid=3 v=1 prefix=1 set=2/2/1/2");
    check(e.size() == 1 && e[0].rfind("SERR 3 invalid_request ", 0) == 0, "q_lens sum");
    e = run(engine, "SETSCORE rid=4 v=1 prefix=1 set=1/1/1/2", 32, 1);
    check(e.size() == 1 && e[0].rfind("SERR 4 too_long ", 0) == 0, "too_long");
    e = run(engine, "SETSCORE rid=5 v=1 prefix=- set=1/0/1/1");
    check(e.size() == 1 && e[0].rfind("SERR 5 invalid_request ", 0) == 0, "empty prefix");
    e = run(engine, "SETSCORE rid=6 v=1 prefix=1 set=1/1/1/2 bogus=1");
    check(e.size() == 1 && e[0].rfind("SERR 6 invalid_request ", 0) == 0, "unknown key");
    e = run(engine, "SETSCORE rid=7 v=1 prefix=1 set=1/1/1/999");
    check(e.size() == 1 && e[0].rfind("SERR 7 invalid_request ", 0) == 0, "token id range");
}

void test_limits() {
    FakeSetEngine engine;
    systemone::SetLimits limits{};
    limits.max_slots = 2;
    std::string out_line;
    bool ok = systemone::handle_set_score_line(
        "SETSCORE rid=1 v=1 prefix=1 set=1/1,2,3/1;1;1/2,3,4", 32, 64, limits, engine,
        [&](const std::string& l) { out_line = l; });
    check(!ok && out_line.rfind("SERR 1 invalid_request ", 0) == 0, "slot limit");
    limits = {};
    limits.max_candidates = 1;
    ok = systemone::handle_set_score_line(
        "SETSCORE rid=2 v=1 prefix=1 set=1/1/1,2/2", 32, 64, limits, engine,
        [&](const std::string& l) { out_line = l; });
    check(!ok && out_line.rfind("SERR 2 invalid_request ", 0) == 0, "candidate limit");
    limits = {};
    limits.max_tokens = 2;
    ok = systemone::handle_set_score_line(
        "SETSCORE rid=3 v=1 prefix=1,2 set=1/2/1/3", 32, 64, limits, engine,
        [&](const std::string& l) { out_line = l; });
    check(!ok && out_line.rfind("SERR 3 too_long ", 0) == 0, "token limit");
}

} // namespace

int main() {
    try {
        test_sets();
        test_errors();
        test_limits();
        std::puts("systemone setscore_session tests passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
