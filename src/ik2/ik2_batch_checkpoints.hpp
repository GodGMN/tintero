#pragma once

// Host payloads for a single scheduler. One store owns one immutable grant
// catalog. No slot number, page handle or live checkpoint is a permission.
#include "ik2_batch_prefix.hpp"
#include <algorithm>
#include <cstdint>
#include <limits>

namespace ik2::batch_prefix {

template<class Chunk>
class Directory<Chunk>::Store {
public:
    class Queue;
    using Bytes = std::span<const uint8_t>;
    using Buffer = std::unique_ptr<uint8_t[], void (*)(uint8_t*)>;
    enum class Start { WaitForProducer, UseAvailable };
    struct Destination {
        size_t index;
        std::span<uint8_t> bytes;
    };
    struct Stats {
        size_t payload = 0, peak = 0, checkpoints = 0, readers = 0;
        size_t evictions = 0, expirations = 0;
    };
    class Ticket {
        friend class Store;
        std::weak_ptr<Tree> owner;
        size_t slot;
        uint64_t serial;
        Ticket(const std::shared_ptr<Tree>& tree, size_t i, uint64_t n) : owner(tree), slot(i), serial(n) {}
    };

private:
    struct Request {
        Match grant;
        uint64_t serial;
        size_t prompt, progress = 0, borrowed = 0;
        bool started = false, retry = false;
    };
    struct Checkpoint {
        Buffer state{nullptr, nullptr};
        std::vector<size_t> path;
        uint64_t touched = 0;
        size_t readers = 0;
        bool expired = false;
    };
    struct Entry {
        // A node identifies all preceding tokens, including this chunk.
        Buffer segment{nullptr, nullptr};
        size_t owners = 0;
        std::optional<Checkpoint> saved;
    };
    struct Transaction {
        bool& active;
        explicit Transaction(bool& flag) : active(flag) {
            if (active) throw std::logic_error("reentrant checkpoint operation");
            active = true;
        }
        ~Transaction() { active = false; }
    };

    Directory directory;
    const size_t budget, segment_bytes, state_bytes;
    const uint64_t ttl;
    std::vector<std::optional<Request>> slots;
    std::vector<Entry> entries;
    std::vector<size_t> recency; // oldest first, including readers
    uint64_t now = 0; // successful admissions, independent of slot order
    Stats totals;
    bool busy = false;

    bool valid(const Ticket& key) const {
        return key.owner.lock() == directory.nodes && key.slot < slots.size() && slots[key.slot] &&
               slots[key.slot]->serial == key.serial;
    }
    Request& get(const Ticket& key) {
        if (!valid(key)) throw std::logic_error("invalid checkpoint ticket");
        return *slots[key.slot];
    }
    bool fits(size_t chunks) const {
        return state_bytes <= budget && chunks <= (budget - state_bytes) / segment_bytes;
    }
    size_t lookup(const Request& r) const {
        for (auto i = r.grant.path.rbegin(); i != r.grant.path.rend(); ++i) {
            const auto& cp = entries[*i].saved;
            // No logits are stored. Replay the last chunk on an exact repeat.
            if (cp && !cp->expired && cp->path.size() * chunk < r.prompt) return *i;
        }
        return 0;
    }
    bool waiting(const Request& r) const {
        if (r.started) return false;
        const size_t hit = lookup(r);
        const size_t from = hit ? entries[hit].saved->path.size() : 0;
        for (const auto& other : slots) {
            if (!other || other->serial >= r.serial) continue;
            const auto& path = r.grant.path;
            for (size_t i = from; i < std::min(path.size(), other->grant.path.size()); ++i) {
                size_t pos = (i + 1) * chunk;
                if (path[i] != other->grant.path[i] || pos >= r.prompt || !fits(i + 1)) break;
                if (other->progress < pos && r.grant.allows(pos) && !entries[path[i]].saved) return true;
            }
        }
        return false;
    }
    void visit(Checkpoint& cp) {
        cp.touched = now;
        std::erase(recency, cp.path.back());
        recency.push_back(cp.path.back());
    }
    void drop(Entry& entry) {
        auto& cp = *entry.saved;
        for (auto id : cp.path) {
            auto& e = entries[id];
            if (--e.owners == 0) {
                e.segment.reset();
                totals.payload -= segment_bytes;
            }
        }
        std::erase(recency, cp.path.back());
        totals.payload -= state_bytes;
        --totals.checkpoints;
        if (cp.expired) ++totals.expirations;
        else ++totals.evictions;
        entry.saved.reset();
    }
    void expire() {
        for (auto& e : entries) {
            if (!e.saved || now - e.saved->touched < ttl) continue;
            e.saved->expired = true;
            if (!e.saved->readers) drop(e);
        }
    }

    bool room(std::span<const size_t> path) {
        if (!fits(path.size())) return false;
        // Count the union of the proposed path and all pinned paths first.
        // Never evict a usable point if pinned payloads alone rule it out.
        // Once room is made, a failing allocator cannot restore evicted data.
        std::vector<bool> counted(entries.size());
        for (size_t id : path) counted[id] = true;
        size_t left = budget - state_bytes - path.size() * segment_bytes;
        for (const auto& e : entries) {
            if (!e.saved || !e.saved->readers) continue;
            if (left < state_bytes) return false;
            left -= state_bytes;
            for (size_t id : e.saved->path) {
                if (counted[id]) continue;
                if (left < segment_bytes) return false;
                left -= segment_bytes;
                counted[id] = true;
            }
        }
        for (;;) {
            size_t need = state_bytes;
            for (size_t id : path) if (!entries[id].owners) need += segment_bytes;
            if (budget - totals.payload >= need) return true;
            auto oldest = std::find_if(recency.begin(), recency.end(), [&](size_t id) {
                return !entries[id].saved->readers;
            });
            if (oldest == recency.end()) return false;
            drop(entries[*oldest]); // the last owner of a shared segment may have left
        }
    }

public:
    Store(std::istream& catalog, int context, int vocab, size_t width, size_t limit,
          size_t block, size_t state, uint64_t lifetime)
        : directory(catalog, context, vocab), budget(limit), segment_bytes(block), state_bytes(state),
          ttl(lifetime), slots(width), entries(directory.nodes->size()) {
        if (!width || !block || !state || !limit || !ttl) throw std::invalid_argument("invalid checkpoint store");
        recency.reserve(entries.size());
    }

    Stats stats() const { return totals; }

    Ticket admit(size_t slot, std::span<const int> ids) {
        Transaction tx(busy);
        if (slots.at(slot) || now == std::numeric_limits<uint64_t>::max() ||
            ids.empty() || ids.size() > size_t(directory.capacity))
            throw std::logic_error("invalid admission");
        slots[slot].emplace(Request{directory.match(ids), now + 1, ids.size()});
        ++now;
        expire();
        return Ticket(directory.nodes, slot, now);
    }

    bool wait(const Ticket& key) { return waiting(get(key)); }

    // Synchronous restore. A failed transfer leaves the ticket unstarted.
    // The caller must discard any private scratch before retrying or cancelling.
    template<class Restore>
    std::optional<size_t> start(const Ticket& key, Restore restore, Start how = Start::WaitForProducer) {
        Transaction tx(busy);
        auto& r = get(key);
        if (r.started || (how == Start::WaitForProducer && waiting(r)))
            throw std::logic_error("invalid checkpoint start");
        if (auto id = lookup(r)) {
            auto& cp = *entries[id].saved;
            std::vector<Bytes> blocks;
            for (size_t i : cp.path) blocks.emplace_back(entries[i].segment.get(), segment_bytes);
            if (!restore(std::span<const Bytes>(blocks), Bytes(cp.state.get(), state_bytes))) return std::nullopt;
            r.borrowed = id;
            r.progress = cp.path.size() * chunk;
            ++cp.readers;
            ++totals.readers;
            visit(cp);
        }
        r.started = true;
        return r.progress;
    }

    // Supply fresh, disjoint owned buffers. Finish all transfers before
    // returning. Progress releases waiters even on failure. Retry only while
    // the same private state is still live at the last reported boundary.
    template<class Allocate, class Capture>
    bool advance(const Ticket& key, size_t pos, Allocate allocate, Capture capture) {
        Transaction tx(busy);
        if (!valid(key)) return false;
        auto& r = *slots[key.slot];
        if (!r.started || pos < r.progress || (pos == r.progress && !r.retry) || pos > r.prompt)
            throw std::logic_error("invalid checkpoint progress");
        r.progress = pos;
        r.retry = false;
        if (!r.grant.allows(pos)) return false;
        const auto path = std::span<const size_t>(r.grant.path).first(pos / chunk);
        auto& point = entries[path.back()];
        if (point.saved && !point.saved->expired) return false;
        r.retry = true;
        if (point.saved || !room(path)) return false;

        Checkpoint next;
        next.path.assign(path.begin(), path.end());
        std::vector<Buffer> staged;
        std::vector<Destination> missing;
        size_t added = 0;
        auto reserve = [&](size_t n) -> Buffer {
            Buffer b = allocate(n);
            if (b) {
                added += n;
                totals.peak = std::max(totals.peak, totals.payload + added);
            }
            return b;
        };
        next.state = reserve(state_bytes);
        if (!next.state) return false;
        for (size_t i = 0; i < path.size(); ++i) {
            if (entries[path[i]].owners) continue;
            staged.push_back(reserve(segment_bytes));
            if (!staged.back()) return false;
            missing.push_back({i, {staged.back().get(), segment_bytes}});
        }
        if (!capture(std::span<const Destination>(missing), std::span<uint8_t>(next.state.get(), state_bytes)))
            return false;
        // All operations after this point are non-throwing.
        for (size_t i = 0; i < missing.size(); ++i)
            entries[path[missing[i].index]].segment = std::move(staged[i]);
        for (size_t id : path) ++entries[id].owners;
        point.saved.emplace(std::move(next));
        visit(*point.saved);
        totals.payload += added;
        ++totals.checkpoints;
        r.retry = false;
        return true;
    }

    // Finish or cancel only after the backend has fenced every use.
    void finish(const Ticket& key) {
        Transaction tx(busy);
        auto& r = get(key);
        if (r.borrowed) {
            auto& e = entries[r.borrowed];
            --totals.readers;
            if (--e.saved->readers == 0 && e.saved->expired) drop(e);
        }
        slots[key.slot].reset();
    }
};

} // namespace ik2::batch_prefix
