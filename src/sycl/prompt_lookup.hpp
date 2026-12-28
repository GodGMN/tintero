#pragma once

#include "qwen4/model.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <optional>
#include <span>

namespace tintero::intel {

// One request owns its lookup and any edits inferred from target corrections.
// The full model verifies every proposal, including an edited continuation.
class PromptLookup {
    static constexpr size_t capacity = qwen4::Weights::verification_limit;
    using Tokens = std::span<const int>;
    struct Edit {
        int from = -1, previous = -1;
        std::array<int, 3> to{};
        size_t length = 0;
        bool active = true;
    };
    struct Cursor {
        size_t pos = 0, part = 0;
    };
    struct Mismatch {
        size_t pos, output;
    };
    struct Source {
        size_t pos;
        int edit;
    };
    std::array<Edit, 6> edits;
    size_t used = 0;
    std::optional<Mismatch> mismatch;
    Cursor next;
    size_t matched = 0, start = 0;
    int bonus = -1;
    std::array<int, capacity> proposed;
    std::array<Source, capacity> sources;

    // After a correction, look for a short unchanged span immediately
    // following the source token. A deletion contributes no output IDs.
    // Wait for the target to provide this evidence before resuming.
    bool resume(Tokens prompt, Tokens out) {
        if (!mismatch || mismatch->output >= out.size() || mismatch->pos + 1 >= prompt.size()) return false;
        const size_t pos = mismatch->pos;
        const auto suffix = out.subspan(mismatch->output);
        if (suffix.size() > 32) return false;
        Edit edit;
        for (size_t n = 0; n <= edit.to.size() && n + 3 <= suffix.size(); ++n) {
            const auto rest = suffix.subspan(n);
            if (rest.size() > prompt.size() - pos - 1) continue;
            const auto common = std::mismatch(rest.begin(), rest.end(), prompt.begin() + pos + 1);
            const size_t kept = common.first - rest.begin();
            if (kept < 3) continue;

            edit.from = prompt[pos];
            edit.length = n;
            std::copy_n(suffix.begin(), n, edit.to.begin());
            // A source ID already seen in the output is ambiguous.
            // Restrict its replacement to the observed left context.
            const auto past = out.first(mismatch->output);
            if (pos && std::find(past.begin(), past.end(), edit.from) != past.end())
                edit.previous = prompt[pos - 1];
            mismatch.reset();
            for (size_t i = 0; i < used; ++i) {
                if (edits[i].from == edit.from) {
                    edits[i].active = false;
                    return false;
                }
            }
            if (used == edits.size()) return false;
            edits[used++] = edit;
            next = {pos + 1 + kept, 0};
            if (kept == rest.size()) return true;

            // One verified block can contain another correction after
            // the unchanged span. Each step consumes one of six slots.
            mismatch = Mismatch{next.pos, out.size() - (rest.size() - kept)};
            return resume(prompt, out);
        }
        return false;
    }

    int find_edit(Tokens prompt, size_t pos) const {
        for (size_t i = 0; i < used; ++i) {
            const auto& edit = edits[i];
            if (edit.active && prompt[pos] == edit.from &&
                (edit.previous < 0 || (pos && prompt[pos - 1] == edit.previous))) return int(i);
        }
        return -1;
    }

public:
    Tokens propose(Tokens prompt, Tokens out, size_t remaining) {
        constexpr size_t order = 8;
        if (out.size() < order || prompt.size() < order + 3 || remaining < 4) return {};
        if (!matched || next.pos >= prompt.size() || bonus != out.back()) {
            matched = 0;
            if (!resume(prompt, out)) {
                const auto key = out.last(order);
                const auto end = prompt.end() - 3;
                const auto it = std::search(prompt.begin(), end, key.begin(), key.end());
                if (it == end) return {};
                next = {size_t(it - prompt.begin()) + order, 0};
            }
        }
        mismatch.reset();
        start = out.size();
        // Increase the block only after an uninterrupted run of matches.
        const size_t limit = matched >= 136 ? capacity :
                             matched >= 72 ? 64 : matched >= 40 ? 32 : matched >= 8 ? 16 : 8;
        const size_t room = std::bit_floor(std::min(limit, remaining));
        Cursor boundary = next;
        size_t count = 0;
        int skipped = -1;
        while (count < room && next.pos < prompt.size()) {
            const size_t pos = next.pos;
            const int index = find_edit(prompt, pos);
            int id = prompt[pos];
            if (index >= 0) {
                const auto& edit = edits[index];
                if (!edit.length) {
                    skipped = index;
                    ++next.pos;
                    continue;
                }
                id = edit.to[next.part++];
                if (next.part == edit.length) next = {pos + 1, 0};
            } else {
                next = {pos + 1, 0};
            }
            sources[count] = {pos, index >= 0 ? index : skipped};
            skipped = -1;
            proposed[count++] = id;
            if (std::has_single_bit(count)) boundary = next;
        }
        if (count < 3) {
            matched = 0;
            return {};
        }
        // The target supplies the last ID. Remember its expected value
        // to check continuity before growing the next block.
        const size_t n = std::min(room, std::bit_floor(count + 1));
        bonus = count >= n ? proposed[n - 1] : -1;
        if (count >= n) next = boundary;
        return std::span(proposed).first(n - 1);
    }

    void commit(const qwen4::Model::Block& block) {
        const size_t last = block.count - 1;
        if (last == block.offered && block.ids[last] == bonus) {
            matched += block.count;
            return;
        }
        matched = 0;
        if (last == block.offered && bonus < 0) return;
        // A bad guess retires the rule for the rest of the request.
        // Learn new edits only on an unmodified prompt alignment.
        const auto source = sources[last];
        if (source.edit >= 0) edits[source.edit].active = false;
        else mismatch = Mismatch{source.pos, start + last};
    }
};

} // namespace tintero::intel
