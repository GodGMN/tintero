#include "../src/qwen4/gpu_engine.hpp"
#include "../src/qwen4/suffix_draft.hpp"

#include <stdexcept>

static void check_edit(int removed, int added, int room, bool enabled) {
    qwen4::SuffixDraft draft;
    auto sequence = [&](int start, int count) {
        for (int i = 0; i < count; ++i) draft.append(start + i);
    };
    sequence(10, 7);
    sequence(20, removed);
    sequence(30, 3);
    sequence(20, removed);
    sequence(40, 10);
    if (enabled) draft.enable_edit_tracking();
    sequence(10, 7);
    sequence(50, added);
    sequence(30, 3);

    int ids[8] = {};
    const int count = draft.propose_direct(ids, room, 7);
    const bool learned = enabled && removed <= 4 && added <= 4;
    if (count != (learned ? room : 0) || ids[room] != 0)
        throw std::runtime_error("unexpected suffix width after edit");
    for (int i = 0; i < count; ++i) {
        const int expected = i < added ? 50 + i : 40 + i - added;
        if (ids[i] != expected) throw std::runtime_error("incorrect suffix replacement");
    }
}

static void check_recent_edits() {
    qwen4::SuffixDraft draft;
    auto anchor = [&](int index) {
        for (int j = 0; j < 8; ++j) draft.append(100 + index * 10 + j);
    };
    const int keys[] = {1, 2, 3, 4, 2, 5};
    for (int i = 0; i < 6; ++i) {
        anchor(i);
        draft.append(keys[i]);
    }
    anchor(6);
    for (int id : {1, 2, 3, 4, 5, 6, 7}) draft.append(id);
    draft.enable_edit_tracking();
    for (int i = 0; i < 6; ++i) {
        anchor(i);
        draft.append(20 + i);
    }
    anchor(6);
    int ids[7] = {};
    const int expected[] = {1, 24, 22, 23, 25, 6, 7};
    if (draft.propose_direct(ids, 7, 7) != 7 || !std::equal(ids, ids + 7, expected))
        throw std::runtime_error("incorrect suffix edit update or eviction");
}

static void check_prompt_end() {
    qwen4::SuffixDraft draft;
    for (int id : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 8, 9, 10, 11}) draft.append(id);
    draft.enable_edit_tracking();
    for (int id : {1, 2, 3, 4, 5, 6, 7, 99, 12, 13, 14}) draft.append(id);
    int ids[4] = {};
    if (draft.propose_direct(ids, 4, 7) != 1 || ids[0] != 99 || ids[1] != 0)
        throw std::runtime_error("shortened suffix crossed the prompt boundary");
}

int main() {
    for (int removed = 1; removed <= 5; ++removed)
        for (int added = 1; added <= 5; ++added)
            for (int room = 1; room <= 7; ++room)
                check_edit(removed, added, room, true);
    check_edit(1, 3, 7, false);
    check_prompt_end();
    check_recent_edits();

    qwen4::DraftBatch batch;
    auto check = [&](double cutoff, int expected) {
        if (batch.verify_count(cutoff) != expected)
            throw std::runtime_error("unexpected DFlash2 verification width");
    };
    check(0.25, 0);
    batch.probabilistic = true;
    batch.steps = {
        {7, 2, {6, 7}, {0.95, 0.05}},
        {8, 2, {8, 9}, {0.25, 0.75}},
        {4, 2, {3, 4}, {0.90, 0.10}},
        {5, 1, {5}, {1.0}},
    };
    check(0.0, 4);
    check(0.10, 4);
    check(0.25, 2);
    check(0.55, 1);
    batch.probabilistic = false;
    check(0.55, 4);
}
