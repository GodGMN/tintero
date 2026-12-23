#pragma once

#include "../prefix_archive.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nemo {

// Prompt reuse for a hybrid model. The KV and index rows of the attention layers can be cut at any
// token. The recurrent state cannot: a prompt resumes only where that state was saved. One state
// takes as much memory as about 3,100 tokens of rows, so states go to few, chosen positions.
//
//  device  the rows of one conversation, its live state and the state at the end of its prompt
//  marks   states of that conversation in host RAM. Their rows are still on the device
//  store   displaced conversations in host RAM: a tree of row blocks, shared by common prefixes
//  disk    the optional PrefixArchive, which survives a restart
//
// Marks and store share one budget. Everything here runs on the serving thread.

struct Snapshot {
    std::vector<uint8_t> state;
    std::vector<float> logits;    // only at the end of a prompt, to repeat it exactly
    size_t bytes() const { return state.size() + logits.size() * sizeof(float); }
};
using SnapshotPtr = std::shared_ptr<const Snapshot>;

struct Stop {
    size_t position = 0;
    SnapshotPtr snapshot;
    int uses = 1;
};

inline size_t common_prefix(std::span<const int> a, std::span<const int> b) {
    const size_t n = std::min(a.size(), b.size());
    return size_t(std::mismatch(a.begin(), a.begin() + n, b.begin()).first - a.begin());
}

class PrefixTree {
public:
    static constexpr int max_uses = 8;

    struct Node {
        Node* parent = nullptr;
        size_t from = 0;
        std::vector<int> tokens;
        std::vector<uint8_t> rows;
        SnapshotPtr snapshot;    // the state after the last token. Every leaf has one
        std::vector<std::unique_ptr<Node>> children;
        double base = 0;
        int uses = 0;
        bool pinned = false;

        size_t end() const { return from + tokens.size(); }
        size_t row_bytes() const { return rows.size() + tokens.size() * sizeof(int); }
    };

    struct Match {
        Node* node = nullptr;
        size_t position = 0;    // of the deepest usable state
        size_t shared = 0;      // tokens in common, with or without a state
    };

    // Keeps a node, and so the rows leading to it, while the rest of the tree is evicted.
    class Pin {
    public:
        explicit Pin(Node* node) : node_(node), before_(node && node->pinned) { if (node_) node_->pinned = true; }
        ~Pin() { if (node_) node_->pinned = before_; }
        Pin(const Pin&) = delete;
        Pin& operator=(const Pin&) = delete;
    private:
        Node* node_;
        bool before_;
    };

    PrefixTree(size_t budget, size_t block) : budget_(budget), block_(block) {
        if (!block) throw std::invalid_argument("invalid prefix block");
    }

    size_t bytes() const { return used_; }
    size_t block() const { return block_; }

    Match find(std::span<const int> prompt) {
        Match match;
        Node* node = &root_;
        while (node) {
            Node* next = nullptr;
            const auto rest = prompt.subspan(node->end());
            for (const auto& child : node->children) {
                const size_t shared = common_prefix(child->tokens, rest);
                match.shared = std::max(match.shared, node->end() + shared);
                if (shared < child->tokens.size()) continue;
                // A whole prompt needs its logits too: there is no token left to compute them from.
                if (child->snapshot && child->end() > match.position &&
                    (child->end() < prompt.size() || !child->snapshot->logits.empty())) {
                    match.node = child.get();
                    match.position = child->end();
                }
                if (child->tokens.size() == block_) next = child.get();
            }
            node = next;
        }
        return match;
    }

    void touch(Node& node) {
        // Repeated use says little about order beyond a few hits. Do not let it outweigh age.
        node.uses = std::min(node.uses + 1, max_uses);
        node.base = age_;
    }

    // Rows [from, node.end()) in order, one block at a time.
    template<class F> static void visit(const Node& node, size_t from, F&& f) {
        std::vector<const Node*> path;
        for (const Node* n = &node; n->parent && n->end() > from; n = n->parent) path.push_back(n);
        for (auto it = path.rbegin(); it != path.rend(); ++it) f(**it);
    }

    // Evict until `incoming` bytes fit next to `outside` bytes held elsewhere. Only entries worth
    // less than `worth` go.
    bool make_room(size_t incoming, size_t outside, double worth = std::numeric_limits<double>::infinity()) {
        if (outside > budget_ || incoming > budget_ - outside) return false;
        while (used_ > budget_ - outside - incoming) {
            double least = worth;
            Node* victim = nullptr;
            cheapest(root_, 0, least, victim);
            if (!victim) return false;
            age_ = std::max(age_, least);
            evict(victim);
        }
        return true;
    }

    // Keep a conversation up to its deepest stop that fits. `stops` ascend. read(from, to, dst)
    // copies rows from the device, and happens only for blocks the tree lacks. `outside` bytes of
    // the budget are in use elsewhere.
    template<class Read>
    size_t insert(std::span<const int> tokens, std::vector<Stop> stops, size_t row_bytes, size_t outside,
                  Read&& read) {
        for (; !stops.empty(); stops.pop_back()) {
            const Stop& last = stops.back();
            if (!last.position || last.position > tokens.size()) throw std::logic_error("invalid prefix stop");
            const auto path = tokens.first(last.position);
            Node* at = &root_;
            size_t kept = 0;
            while (Node* next = child(*at, path)) {
                at = next;
                kept += at->row_bytes();
            }
            const size_t missing = path.size() - at->end();
            const size_t incoming = missing * (row_bytes + sizeof(int)) + (at->end() == path.size() && at->snapshot
                                    ? 0 : last.snapshot->bytes());
            if (outside > budget_ || kept + incoming > budget_ - outside) continue;
            Extend extend(*this, at);
            if (!make_room(incoming, outside)) continue;
            Node* end = missing ? append(*at, path, row_bytes, read, last) : at;
            if (!missing) attach(*at, last);
            stops.pop_back();
            // Earlier states of the same path, while they are worth more than what they displace.
            Pin keep(end);
            for (auto it = stops.rbegin(); it != stops.rend(); ++it) {
                Node* node = end;
                while (node->parent && node->from >= it->position) node = node->parent;
                if (node->end() != it->position || node->snapshot) continue;
                const size_t bytes = it->snapshot->bytes();
                if (make_room(bytes, outside, value(it->uses, gain(*node), bytes) + age_)) attach(*node, *it);
            }
            return path.size();
        }
        return 0;
    }

    // Exposed for tests: recount the bytes and check the invariants.
    bool consistent() const {
        size_t total = 0;
        return check(root_, total) && total == used_ && used_ <= budget_;
    }

private:
    static double value(int uses, size_t tokens, size_t bytes) {
        return double(uses) * double(tokens) * (1 << 20) / double(std::max<size_t>(bytes, 1));
    }

    // Tokens to read again without this state: those since the previous one.
    static size_t gain(const Node& node) {
        const Node* p = node.parent;
        while (p && p->parent && !p->snapshot) p = p->parent;
        return node.end() - (p ? p->end() : 0);
    }

    Node* child(Node& node, std::span<const int> path) const {
        const auto rest = path.subspan(node.end());
        const size_t n = std::min(rest.size(), block_);
        if (!n) return nullptr;
        for (const auto& c : node.children)
            if (c->tokens.size() == n && std::equal(c->tokens.begin(), c->tokens.end(), rest.begin())) return c.get();
        return nullptr;
    }

    void attach(Node& node, const Stop& stop) {
        if (!node.snapshot) {
            node.snapshot = stop.snapshot;
            used_ += stop.snapshot->bytes();
        }
        node.uses = std::max(node.uses, stop.uses);
        node.base = age_;
    }

    template<class Read>
    Node* append(Node& at, std::span<const int> path, size_t row_bytes, Read&& read, const Stop& stop) {
        // Copy everything before linking anything, so a failed read leaves the tree as it was.
        std::unique_ptr<Node> head;
        Node* tail = nullptr;
        size_t bytes = 0;
        for (size_t from = at.end(); from < path.size();) {
            auto node = std::make_unique<Node>();
            const size_t n = std::min(block_, path.size() - from);
            node->parent = tail ? tail : &at;
            node->from = from;
            node->tokens.assign(path.begin() + from, path.begin() + from + n);
            node->rows.resize(n * row_bytes);
            read(from, from + n, node->rows.data());
            bytes += node->row_bytes();
            from += n;
            Node* raw = node.get();
            if (tail) tail->children.push_back(std::move(node));
            else head = std::move(node);
            tail = raw;
        }
        at.children.push_back(std::move(head));
        used_ += bytes;
        attach(*tail, stop);
        return tail;
    }

    // GreedyDual-Size with frequency. The value of a state is what it saves over the previous one
    // on its path, per byte that evicting it frees. Rows count only if no other state needs them.
    void cheapest(Node& node, size_t previous, double& least, Node*& victim) {
        for (const auto& c : node.children) {
            if (c->snapshot && !c->pinned) {
                size_t freed = c->snapshot->bytes();
                if (c->children.empty()) {
                    freed += c->row_bytes();
                    for (Node* p = c->parent; removable(*p, 1); p = p->parent) freed += p->row_bytes();
                }
                const double v = c->base + value(c->uses, c->end() - previous, freed);
                if (v < least) {
                    least = v;
                    victim = c.get();
                }
            }
            cheapest(*c, c->snapshot ? c->end() : previous, least, victim);
        }
    }

    // Pins the node an insertion extends. Making room can evict everything below that node, so if
    // nothing is added after all, it goes too: without a state it could never be evicted.
    struct Extend {
        PrefixTree& tree;
        Node* node;
        bool before;
        Extend(PrefixTree& t, Node* n) : tree(t), node(n), before(n->pinned) { node->pinned = true; }
        ~Extend() {
            node->pinned = before;
            tree.prune(node);
        }
        Extend(const Extend&) = delete;
        Extend& operator=(const Extend&) = delete;
    };

    static bool removable(const Node& node, size_t children) {
        return node.parent && !node.snapshot && !node.pinned && node.children.size() == children;
    }

    void evict(Node* node) {
        used_ -= node->snapshot->bytes();
        node->snapshot.reset();
        prune(node);
    }

    void prune(Node* node) {
        while (removable(*node, 0)) {
            Node* parent = node->parent;
            used_ -= node->row_bytes();
            std::erase_if(parent->children, [&](const auto& c) { return c.get() == node; });
            node = parent;
        }
    }

    bool check(const Node& node, size_t& total) const {
        for (const auto& c : node.children) {
            if (c->parent != &node || c->from != node.end() || c->pinned || c->tokens.empty() ||
                c->tokens.size() > block_ || (c->children.empty() && !c->snapshot) ||
                (!c->children.empty() && c->tokens.size() != block_)) return false;
            total += c->row_bytes() + (c->snapshot ? c->snapshot->bytes() : 0);
            if (!check(*c, total)) return false;
        }
        return true;
    }

    size_t budget_, block_, used_ = 0;
    double age_ = 0;
    Node root_;
};

struct PrefixOptions {
    size_t budget = 0;       // host RAM for marks and store. 0: only the state at the end of the prompt
    bool turns = false;      // go on from the generated answer when the next prompt contains it
    size_t interval = 4096;  // tokens between the marks of a long prompt
};

class PrefixCache {
public:
    enum class Source { None, Live, Prompt, Mark, Store, Disk };
    static constexpr int turn_token = 3;    // [INST]. Quoted markers in a message are plain text

    PrefixCache(PrefixOptions options, size_t batch, tintero::PrefixArchive* archive = nullptr)
        : options_(options), grid_(batch), archive_(archive),
          tree_(options.budget, batch * std::max<size_t>(1, (256 + batch - 1) / batch)) {
        if (!options.interval) throw std::invalid_argument("invalid prefix interval");
    }

    const std::vector<float>& logits() const { return logits_; }
    Source source() const { return source_; }
    size_t bytes() const { return tree_.bytes() + mark_bytes_; }
    size_t budget() const { return options_.budget; }
    size_t marks() const { return marks_.size(); }
    bool enabled() const { return options_.budget || options_.turns || archive_; }
    const PrefixTree& tree() const { return tree_; }

    // Leave the device at the longest reusable start of `prompt` and return its length.
    template<class Device>
    size_t begin(Device& device, std::span<const int> prompt) {
        const size_t shared = common_prefix(live_, prompt);
        size_t reuse = 0;
        Source from = Source::None;
        SnapshotPtr snapshot;
        // Prompt rows are valid wherever reading stopped. Decoded rows need `turns`.
        if (enabled() && !live_.empty() && shared == live_.size() && shared < prompt.size() &&
            (options_.turns || !decoded_)) {
            reuse = shared;
            from = Source::Live;
        }
        if (saved_ && saved_ <= shared && saved_ > reuse) {
            reuse = saved_;
            from = Source::Prompt;
        }
        for (auto& mark : marks_)
            if (mark.position <= shared && mark.position < prompt.size() && mark.position > reuse) {
                reuse = mark.position;
                from = Source::Mark;
                snapshot = mark.snapshot;
            }
        auto match = options_.budget ? tree_.find(prompt) : PrefixTree::Match{};
        if (match.position > reuse) {
            reuse = match.position;
            from = Source::Store;
            snapshot = match.node->snapshot;
            tree_.touch(*match.node);
        } else {
            match.node = nullptr;
        }
        if (from == Source::Mark)
            for (auto& mark : marks_)
                if (mark.position == reuse) mark.uses = std::min(mark.uses + 1, PrefixTree::max_uses);
        // Where this prompt leaves one already read. Another is likely to leave at the same place.
        size_t branch = match.shared;
        if (shared < live_.size()) branch = std::max(branch, shared);

        // Decoded rows cannot precede a state read from prompt text, except with `turns`.
        const size_t rows = decoded_ && !options_.turns ? std::min(shared, saved_) : shared;
        PrefixTree::Pin pin(match.node);
        if (options_.budget && saved_ > shared && saved_ - shared >= std::max(grid_, saved_ / 8))
            park(device, std::min(shared, reuse));

        // Nothing on the device counts until the copies below have succeeded.
        const size_t saved = saved_ <= std::min(shared, reuse) ? saved_ : 0;
        if (source_handle_ && (from == Source::Store || source_handle_->length > std::min(shared, reuse)))
            source_handle_.reset();
        live_.clear();
        saved_ = 0;
        switch (from) {
        case Source::None: device.reset(); break;
        case Source::Prompt: device.restore_prefix(); break;
        case Source::Mark: device.write_state(snapshot->state, reuse); break;
        case Source::Store:
            // The device already has the rows of the tokens both conversations start with.
            PrefixTree::visit(*match.node, rows, [&](const PrefixTree::Node& n) {
                device.write_rows(n.from, n.end(), n.rows.data());
            });
            device.write_state(snapshot->state, reuse);
            if (reuse == prompt.size()) logits_ = snapshot->logits;
            break;
        default: break;
        }
        if (archive_) {
            auto hit = archive_->load({prompt.begin(), prompt.end()}, reuse, pieces(device));
            if (hit.length > reuse) {
                const std::span<const uint8_t> data(hit.data);
                device.write_rows(0, hit.length, data.data() + device.state_bytes());
                device.write_state(data.first(device.state_bytes()), hit.length);
                reuse = hit.length;
                from = Source::Disk;
                source_handle_ = std::move(hit.source);
            }
        }
        saved_ = saved;
        live_.assign(prompt.begin(), prompt.begin() + reuse);
        decoded_ = decoded_ && from == Source::Live;
        source_ = from;
        std::erase_if(marks_, [&](const Stop& m) { return m.position > std::min(shared, reuse); });
        count_marks();
        plan(prompt, reuse, branch);
        // The next save replaces this state, and it is where the new turn starts. Keep it for a
        // client that edits or resends that turn.
        if (options_.budget && (from == Source::Live || from == Source::Prompt) && reuse < prompt.size() &&
            reuse - (marks_.empty() ? 0 : marks_.back().position) >= grid_) mark(device, 2);
        return reuse;
    }

    // Tokens for the next step: whole chunks, cut only where a state has to be saved. The archive
    // saves on the chunks of a full read, so with it a prompt resumed inside a chunk realigns first.
    size_t next(size_t total) const {
        const size_t position = live_.size();
        size_t n = std::min(total - position, archive_ ? grid_ - position % grid_ : grid_);
        for (const auto& stop : plan_)
            if (stop.position > position) return std::min(n, stop.position - position);
        return n;
    }

    // The device has read `tokens` of the prompt.
    template<class Device>
    void advance(Device& device, std::span<const int> tokens, std::span<const int> prompt) {
        live_.insert(live_.end(), tokens.begin(), tokens.end());
        const size_t position = live_.size();
        while (!plan_.empty() && plan_.front().position < position) plan_.erase(plan_.begin());
        if (!plan_.empty() && plan_.front().position == position) mark(device, plan_.front().uses);
        if (archive_ && position % grid_ == 0 && position < prompt.size() && prompt.size() - position <= grid_)
            source_handle_ = archive_->save({prompt.begin(), prompt.end()}, position, pieces(device),
                [&](size_t from, size_t to, bool state) {
                    tintero::PrefixArchive::Rows out;
                    out.rows.resize((to - from) * device.row_bytes());
                    device.read_rows(from, to, out.rows.data());
                    if (state) {
                        out.state.resize(device.state_bytes());
                        device.read_state(out.state, false);
                    }
                    return out;
                }, source_handle_);
    }

    // The whole prompt has been read and `logits` follow it.
    template<class Device>
    void finish(Device& device, std::vector<float> logits) {
        device.save_prefix();
        logits_ = std::move(logits);
        saved_ = live_.size();
        decoded_ = false;
    }

    // The device has read a generated token.
    void decoded(int token) {
        live_.push_back(token);
        decoded_ = true;
    }

    // After an error the device's contents are unknown. The store has its own copies.
    void invalidate() {
        live_.clear();
        marks_.clear();
        plan_.clear();
        count_marks();
        saved_ = 0;
        decoded_ = false;
        source_handle_.reset();
    }

private:
    template<class Device>
    static tintero::PrefixArchive::Pieces pieces(const Device& device) {
        const size_t layers = device.row_layers(), bytes = device.row_bytes() / layers;
        return [=](size_t n) { return std::vector<size_t>(layers, n * bytes); };
    }

    void count_marks() {
        mark_bytes_ = 0;
        for (const auto& m : marks_) mark_bytes_ += m.snapshot->bytes();
    }

    void plan(std::span<const int> prompt, size_t reuse, size_t branch) {
        plan_.clear();
        if (!options_.budget) return;
        auto add = [&](size_t position, int uses) {
            position -= position % grid_;
            if (position <= reuse || position >= prompt.size()) return;
            auto it = std::lower_bound(plan_.begin(), plan_.end(), position,
                                       [](const Stop& s, size_t p) { return s.position < p; });
            if (it != plan_.end() && it->position == position) it->uses = std::max(it->uses, uses);
            else plan_.insert(it, Stop{position, {}, uses});
        };
        const size_t step = (options_.interval + grid_ - 1) / grid_ * grid_;
        for (size_t p = step; p < prompt.size(); p += step) add(p, 1);
        const auto first = std::find(prompt.begin(), prompt.end(), turn_token);
        if (first != prompt.end()) {
            // The system prompt and tools, which new conversations share, and the last user turn,
            // which clients edit or send again.
            add(size_t(first - prompt.begin()), 4);
            const auto last = std::find(prompt.rbegin(), prompt.rend(), turn_token);
            add(size_t(prompt.rend() - last) - 1, 2);
        }
        add(branch, 4);
    }

    template<class Device>
    void mark(Device& device, int uses) {
        const size_t bytes = device.state_bytes(), limit = options_.budget / 2;
        if (bytes > limit) return;
        while (mark_bytes_ + bytes > limit) {
            size_t least = SIZE_MAX, victim = 0, previous = 0;
            for (size_t i = 0; i < marks_.size(); ++i) {
                const size_t worth = (marks_[i].position - previous) * size_t(marks_[i].uses);
                if (worth < least) {
                    least = worth;
                    victim = i;
                }
                previous = marks_[i].position;
            }
            marks_.erase(marks_.begin() + victim);
            count_marks();
        }
        if (!tree_.make_room(bytes, mark_bytes_)) return;
        try {
            auto snapshot = std::make_shared<Snapshot>();
            snapshot->state.resize(bytes);
            device.read_state(snapshot->state, false);
            marks_.push_back({live_.size(), std::move(snapshot), uses});
            count_marks();
        } catch (const std::bad_alloc&) {
            // The prompt goes on without this optional copy.
        }
    }

    // Copy the conversation on the device to the store before another one overwrites it. The next
    // prompt starts with the same `common` tokens.
    template<class Device>
    void park(Device& device, size_t common) {
        try {
            auto capture = [&](bool checkpoint) {
                auto s = std::make_shared<Snapshot>();
                s->state.resize(device.state_bytes());
                device.read_state(s->state, checkpoint);
                if (checkpoint) s->logits = logits_;
                return s;
            };
            // The tree holds states at the end of a block only. The others stay as marks while
            // their rows stay on the device.
            std::vector<Stop> stops, kept;
            for (auto& m : marks_) {
                if (m.position <= common && m.position % tree_.block()) kept.push_back(std::move(m));
                else if (m.position < saved_) stops.push_back(std::move(m));
            }
            marks_ = std::move(kept);
            count_marks();
            stops.push_back({saved_, capture(true), 1});
            // The end of a long answer, for the turn that follows it.
            if (options_.turns && live_.size() >= saved_ + grid_) stops.push_back({live_.size(), capture(false), 1});
            tree_.insert(live_, std::move(stops), device.row_bytes(), mark_bytes_,
                         [&](size_t from, size_t to, uint8_t* dst) { device.read_rows(from, to, dst); });
        } catch (const std::bad_alloc&) {
            std::fprintf(stderr, "NemoChonk prefix: not enough host memory to keep %zu tokens\n", saved_);
        }
    }

    PrefixOptions options_;
    size_t grid_;
    tintero::PrefixArchive* archive_;
    PrefixTree tree_;
    std::vector<int> live_;          // the tokens whose rows are on the device. Its state follows the last
    std::vector<float> logits_;
    size_t saved_ = 0;               // where the device's saved state is. 0: none
    bool decoded_ = false;           // live_ ends in generated tokens
    std::vector<Stop> marks_, plan_;
    size_t mark_bytes_ = 0;
    Source source_ = Source::None;
    tintero::PrefixArchive::Source source_handle_;
};

inline const char* name(PrefixCache::Source source) {
    constexpr const char* names[] = {"none", "live", "prompt", "mark", "ram", "disk"};
    return names[int(source)];
}

} // namespace nemo
