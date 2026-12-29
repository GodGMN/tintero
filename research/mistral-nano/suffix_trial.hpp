#pragma once
#include "spec_pace.hpp"

#include <array>
#include <span>
#include <vector>

struct Trial {
    std::vector<int> output;
    int proposed = 0, matched = 0, saved = 0;
};

// One proposal after the last committed token. Only the target emits IDs.
// The benchmark uses greedy, EOS=2, no penalties and no other stopping rules.
template<class Target>
Trial generate(Target& target, std::span<const int> prompt, int first, int limit, int minimum) {
    tintero::SuffixDraft suffix;
    Trial trial;
    if (minimum) {
        suffix.append(prompt.data(), prompt.size());
        suffix.enable_edit_tracking();
    }
    auto emit = [&](int id) {
        trial.output.push_back(id);
        if (minimum) suffix.append(id);
    };
    emit(first);
    while (int(trial.output.size()) < limit && trial.output.back() != 2) {
        const int anchor = trial.output.back();
        int draft = 0;
        if (!minimum || int(trial.output.size()) + 1 == limit || !suffix.propose_direct(&draft, 1, minimum)) {
            emit(target.decode_greedy(anchor));
            continue;
        }
        ++trial.proposed;
        const std::array<int, 2> window{anchor, draft};
        std::array<int, 2> winners{};
        target.verify_greedy(window, {}, winners);
        emit(winners[0]);
        trial.matched += winners[0] == draft;
        if (winners[0] == draft && winners[0] != 2) {
            ++trial.saved;
            emit(winners[1]);
        } else {
            // The final ID is emitted but has not entered the recurrent state.
            target.reject_draft(0);
        }
    }
    return trial;
}
