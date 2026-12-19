#pragma once

#include "model.hpp"

#include <algorithm>
#include <queue>

namespace glimmer {

constexpr int candidates = 16;
struct Transitions {
    int ids[batch][candidates];
    float scores[batch][candidates][candidates];
};

// Node numbers are also temporary KV slots. The path of a node lists the
// slots visible at each logical position, starting with the shared anchor.
struct Paths {
    int depth[batch] = {};
    int slot[batch][batch] = {};
};

struct Tree {
    Paths paths;
    int parent[batch] = {};
    int ids[batch] = {};

    int child(int node, int token, int n) const {
        for (int i = node + 1; i < n; ++i)
            if (parent[i] == node && ids[i] == token) return i;
        return -1;
    }

    // Expand the most probable unfinished path, normalizing each conditional
    // distribution independently. The target decides every committed token.
    void build(const Transitions& lattice, int anchor, int n) {
        // Slightly flatten draft probabilities to explore alternatives earlier.
        constexpr float temperature = 1.3f;
        struct Edge {
            float score;
            int parent, col;
            bool operator<(const Edge& other) const { return score < other.score; }
        };
        std::priority_queue<Edge> queue;
        ids[0] = anchor;
        Edge current{0, 0, 0};
        for (int i = 1; i < n; ++i) {
            const int node = i - 1;
            const int next = paths.depth[node] + 1;
            const auto& row = lattice.scores[next][current.col];
            const float max = *std::max_element(row, row + candidates);
            float sum = 0;
            for (float v : row) sum += std::exp((v - max) / temperature);
            if (!std::isfinite(sum)) throw std::runtime_error("non-finite draft logits");
            const float base = current.score - std::log(sum);
            for (int j = 0; j < candidates; ++j) queue.push({base + (row[j] - max) / temperature, node, j});
            current = queue.top();
            queue.pop();
            const int p = parent[i] = current.parent;
            const int d = paths.depth[i] = paths.depth[p] + 1;
            ids[i] = lattice.ids[d][current.col];
            std::copy_n(paths.slot[p], d, paths.slot[i]);
            paths.slot[i][d] = i;
        }
    }
};

} // namespace glimmer
