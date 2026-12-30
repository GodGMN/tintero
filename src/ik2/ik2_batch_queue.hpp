#pragma once

// A single scheduler maps each host ticket to exactly one device binding.
// Never export a match or a writable address to another request.
#include "ik2_batch_checkpoints.hpp"

namespace ik2::batch_prefix {

template<class Chunk>
class Directory<Chunk>::Store::Queue {
    Store store;
    const Mapping mapping;
    struct Slot {
        std::optional<Ticket> ticket;
        std::optional<Binding> binding;
    };
    std::vector<Slot> slots;
    bool busy = false;

    const Ticket& key(size_t s) const { return slots.at(s).ticket.value(); }

public:
    Queue(std::istream& catalog, int context, int vocab, size_t width, size_t limit,
          size_t block, size_t state, uint64_t ttl, Mapping mode)
        : store(catalog, context, vocab, width, limit, block, state, ttl), mapping(mode), slots(width) {}

    Stats stats() const { return store.stats(); }
    uint64_t serial(size_t s) const { return slots.at(s).ticket ? key(s).serial : 0; }
    size_t progress(size_t s) const { return store.slots.at(s).value().progress; }
    const Binding* bound(size_t s) const {
        auto& b = slots.at(s).binding;
        return b ? &*b : nullptr;
    }
    uint64_t admit(size_t s, std::span<const int> ids) {
        Transaction tx(busy);
        slots.at(s).ticket = store.admit(s, ids);
        return serial(s);
    }

    // Do not reserve pages while waiting. Prefer older ready admissions,
    // never a blocked reader over the producer that can unblock it.
    bool defer(size_t s, size_t limit, size_t free) {
        auto& r = store.get(key(s));
        if (r.started) return false;
        if (store.waiting(r)) return true;
        if (free == std::numeric_limits<size_t>::max()) return false;
        for (const auto& other : store.slots)
            if (other && !other->started && other->serial < r.serial && !store.waiting(*other)) return true;
        size_t id = store.lookup(r);
        size_t reused = id ? store.entries[id].saved->path.size() * chunk : 0;
        return store.directory.private_pages(r.grant, reused, mapping, limit) > free;
    }

    // Allocate the entire request, including the private tail. Every callback
    // must finish its transfers before returning, even on an error path.
    template<class Allocate, class Restore, class Copy, class State>
    std::optional<size_t> start(size_t s, size_t limit, Allocate allocate, Restore restore, Copy copy, State state) {
        Transaction tx(busy);
        auto& r = store.get(key(s));
        if (limit < r.prompt || limit > size_t(store.directory.capacity))
            throw std::invalid_argument("invalid slot reservation");
        auto& b = slots[s].binding;
        auto bind = [&](std::span<const Bytes> blocks) {
            return store.directory.bind(r.grant, blocks.size() * chunk, mapping, allocate,
                [&](Chunk& dst, size_t i) { return restore(dst, blocks[i]); }, copy, limit);
        };
        auto pos = store.start(key(s), [&](std::span<const Bytes> blocks, Bytes saved) {
            auto pending = bind(blocks);
            if (!pending || !state(blocks.size() * chunk, saved)) return false;
            b = std::move(pending);
            return true;
        });
        if (!pos) return {};
        if (!*pos) {
            b = bind({});
            if (!b) return {}; // Cancel the whole ticket on a failed cold reservation.
        } else if (mapping == Mapping::ShareFullPages) {
            store.directory.publish(*b, *pos);
        }
        return pos;
    }

    template<class Allocate, class Capture>
    bool advance(size_t s, uint64_t generation, size_t pos, Allocate allocate, Capture capture) {
        Transaction tx(busy);
        if (!generation || generation != serial(s)) return false;
        if (!bound(s)) throw std::logic_error("unbound slot");
        if (!store.advance(key(s), pos, allocate, capture)) return false;
        if (mapping == Mapping::ShareFullPages) store.directory.publish(*slots[s].binding, pos);
        return true;
    }

    // Do not rotate a cohort just because its readers skipped the last
    // common chunk. The producer gets only one more prefill turn.
    bool leads_tail(size_t s) {
        const auto& r = store.get(key(s));
        if (!r.progress || r.progress >= r.prompt || r.progress != r.grant.length()) return false;
        for (const auto& other : store.slots)
            if (other && !other->started && other->serial > r.serial && other->prompt > r.progress &&
                other->grant.length() >= r.progress && other->grant.path[r.progress / chunk - 1] == r.grant.path.back())
                return true;
        return false;
    }

    void finish(size_t s, uint64_t generation) {
        Transaction tx(busy);
        if (!generation || generation != serial(s)) throw std::logic_error("stale slot release");
        store.finish(key(s));
        slots[s].binding.reset();
        slots[s].ticket.reset();
    }
};

} // namespace ik2::batch_prefix
