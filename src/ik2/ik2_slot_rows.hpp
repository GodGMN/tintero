#pragma once

#include "../prefix_store.hpp"
#include <algorithm>
#include <cstdio>

namespace ik2::engine {

struct SlotRegion {
    uint8_t* active;
    size_t rows, stride, page;
    size_t bytes(size_t length) const {
        return std::min(rows, (length + page - 1) / page * page) * stride;
    }
};

inline size_t packed_bytes(const std::vector<SlotRegion>& regions, size_t length) {
    size_t n = 0;
    for (const auto& r : regions) n += r.bytes(length);
    return n;
}

template<class Download, class Sync>
tintero::PrefixStore::Bytes pack_rows(const std::vector<SlotRegion>& regions, size_t length,
                                      Download download, Sync sync) {
    tintero::PrefixStore::Bytes data(packed_bytes(regions, length));
    size_t offset = 0;
    for (const auto& r : regions) {
        const size_t n = r.bytes(length);
        if (n) download(data.data() + offset, r.active, n);
        offset += n;
    }
    sync();
    return data;
}

template<class Upload, class Sync>
void unpack_rows(const std::vector<SlotRegion>& regions, size_t length, const tintero::PrefixStore::Bytes& data,
                 Upload upload, Sync sync) {
    size_t offset = 0;
    for (const auto& r : regions) {
        const size_t n = r.bytes(length);
        if (n) upload(r.active, data.data() + offset, n);
        offset += n;
    }
    sync();
}

// A snapshot is packed in registration order. Never read or upload unused
// context capacity. Single-row regions hold convolution and drafter state.
class PackedSlots {
    tintero::PrefixStore store;
    const std::vector<SlotRegion>& regions;
    uint64_t clock = 0;

public:
    PackedSlots(const std::vector<SlotRegion>& regions, int slots, size_t ram, size_t disk,
                std::filesystem::path dir, bool trace)
        : store(slots - 1, ram, disk, std::move(dir), trace), regions(regions) {}

    bool kept(int slot) const { return store.contains(slot); }
    void discard(int slot) { store.erase(slot); }

    template<class Download, class Sync>
    void save(int slot, size_t length, Download download, Sync sync) {
        discard(slot);
        const size_t size = packed_bytes(regions, length);
        if (!store.prepare(size)) return;
        try {
            store.put(slot, pack_rows(regions, length, download, sync), ++clock);
        } catch (const std::bad_alloc&) {
            std::fprintf(stderr, "conversation slots: host allocation failed, dropping prefix\n");
        }
    }

    template<class Download, class Upload, class Zero, class Sync>
    bool exchange(int from, int to, size_t outgoing, size_t incoming,
                  Download download, Upload upload, Zero zero, Sync sync) {
        auto data = store.take(to);
        const bool restored = incoming && !data.empty() && data.size() == packed_bytes(regions, incoming);
        save(from, outgoing, download, sync);
        if (restored) unpack_rows(regions, incoming, data, upload, sync);
        else {
            for (const auto& r : regions)
                if (r.rows == 1) zero(r.active, r.stride);
            sync();
        }
        return restored;
    }
};

} // namespace ik2::engine
