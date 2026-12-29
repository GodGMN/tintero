#pragma once

// Host-side bookkeeping for a single scheduler, permission set and immutable
// model configuration. No worker creates a directory by default.
#include <array>
#include <charconv>
#include <cstddef>
#include <deque>
#include <istream>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ik2::batch_prefix {

constexpr int chunk = 1024;
constexpr int slab = 2 * chunk;
enum class Mapping { Private, ShareFullPages };

// A backend supplies two disjoint chunk views per allocation. The directory
// records weak references only. A live page is never itself a grant.
template<class Chunk>
class Directory {
public:
    using Page = std::array<Chunk, 2>;
    class Store;

private:
    struct Node {
        std::map<std::vector<int>, size_t> children;
        std::weak_ptr<Page> live;
        bool allowed = false;
    };
    using Tree = std::deque<Node>;
    const std::shared_ptr<Tree> nodes = std::make_shared<Tree>(1);
    const int capacity;

    void add(const std::string& line, int vocab) {
        size_t node = 0;
        int length = 0;
        std::vector<int> edge;
        const char* p = line.data();
        const char* end = p + line.size();
        for (;;) {
            int id = -1;
            const auto result = std::from_chars(p, end, id);
            if (p == end || *p == '-' || result.ec != std::errc{} || id >= vocab ||
                (result.ptr != end && *result.ptr != ','))
                throw std::invalid_argument("invalid prefix token");
            if (++length >= capacity) throw std::invalid_argument("prefix leaves no private tail");
            edge.push_back(id);
            if (edge.size() == chunk) {
                auto [it, inserted] = nodes->at(node).children.try_emplace(edge, nodes->size());
                node = it->second;
                if (inserted) nodes->emplace_back();
                edge.clear();
            }
            if (result.ptr == end) break;
            p = result.ptr + 1;
        }
        if (!edge.empty() || nodes->at(node).allowed)
            throw std::invalid_argument("unaligned or duplicate prefix");
        nodes->at(node).allowed = true;
    }

public:
    // Only the operator supplies the catalog. A failed parse cannot expose
    // earlier lines to match(), and construction is the only registration path.
    Directory(std::istream& in, int context, int vocab) : capacity(context) {
        if (capacity <= chunk || vocab <= 0) throw std::invalid_argument("invalid prefix geometry");
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty()) add(line, vocab);
        }
        if (in.bad() || !in.eof() || nodes->size() == 1)
            throw std::invalid_argument("missing or empty prefix catalog");
    }
    Directory(const Directory&) = delete;
    Directory& operator=(const Directory&) = delete;

    class Match {
        friend class Directory;
        std::weak_ptr<Tree> owner;
        std::vector<size_t> path;
        explicit Match(const std::shared_ptr<Tree>& tree) : owner(tree) {}

    public:
        size_t length() const { return path.size() * chunk; }
        bool allows(size_t length) const {
            auto tree = owner.lock();
            return tree && length && length % chunk == 0 && length <= this->length() &&
                   tree->at(path[length / chunk - 1]).allowed;
        }
    };

    // Each edge depends on every preceding token. Keep no private suffix.
    Match match(std::span<const int> ids) const {
        Match result(nodes);
        size_t node = 0, last = 0;
        while (ids.size() >= chunk) {
            const auto& edges = nodes->at(node).children;
            auto it = edges.find(std::vector<int>(ids.begin(), ids.begin() + chunk));
            if (it == edges.end()) break;
            node = it->second;
            result.path.push_back(node);
            if (nodes->at(node).allowed) last = result.path.size();
            ids = ids.subspan(chunk);
        }
        result.path.resize(last);
        return result;
    }

    class Binding {
        friend class Directory;
        Match grant;
        std::vector<std::shared_ptr<Page>> pages;
        size_t frozen, limit;
        Mapping mapping;
        Binding(const Match& match, size_t reused, Mapping mode, size_t through)
            : grant(match), frozen(reused), limit(through), mapping(mode) {}

    public:
        Binding(Binding&&) = default;
        Binding& operator=(Binding&&) = default;

        size_t size() const { return pages.size(); }
        const Page& page(size_t i) const { return *pages.at(i); }
        Chunk& writable_chunk(size_t i) {
            if (i < frozen / chunk) throw std::logic_error("immutable prefix chunk");
            if (i >= (limit + chunk - 1) / chunk) throw std::out_of_range("past the private tail");
            return pages.at(i / 2)->at(i % 2);
        }
    };

    // Never count a partial page as free. Copy its first chunk privately.
    size_t private_pages(const Match& grant, size_t reused, Mapping mapping, size_t limit) const {
        if (grant.owner.lock() != nodes || (reused && !grant.allows(reused)) ||
            reused > limit || limit > size_t(capacity))
            throw std::invalid_argument("invalid prefix reservation");
        size_t need = (limit + slab - 1) / slab;
        if (mapping == Mapping::ShareFullPages)
            for (size_t i = 1; i < reused / chunk; i += 2)
                if (!nodes->at(grant.path[i]).live.expired()) --need;
        return need;
    }

    // The allocator supplies a fresh private page. The two callbacks must
    // finish before returning. A failed bind drops all temporary references
    // without publishing anything. Never expose a producer's second chunk
    // when the grant ends halfway through a page.
    template<class Allocate, class Restore, class Copy>
    std::optional<Binding> bind(const Match& grant, size_t reused, Mapping mapping,
                                Allocate allocate, Restore restore, Copy copy, size_t limit = 0) const {
        if (!limit) limit = capacity;
        private_pages(grant, reused, mapping, limit);
        Binding result(grant, reused, mapping, limit);
        for (size_t start = 0; start < limit; start += slab) {
            const size_t count = start >= reused ? 0 : (reused - start >= slab ? 2 : 1);
            std::shared_ptr<Page> source;
            if (count && mapping == Mapping::ShareFullPages)
                source = nodes->at(grant.path[start / chunk + count - 1]).live.lock();
            if (source && count == 2) {
                result.pages.push_back(std::move(source));
                continue;
            }
            std::shared_ptr<Page> dest = allocate();
            if (!dest) return std::nullopt;
            if (source) {
                if (!copy((*dest)[0], std::as_const(*source)[0])) return std::nullopt;
            } else {
                for (size_t j = 0; j < count; ++j)
                    if (!restore((*dest)[j], start / chunk + j)) return std::nullopt;
            }
            result.pages.push_back(std::move(dest));
        }
        return result;
    }

    // Only after the backend has finished writing or restoring every chunk.
    // The binding carries its own path, so pages cannot be relabelled.
    void publish(Binding& slot, size_t length) {
        if (slot.grant.owner.lock() != nodes || slot.mapping != Mapping::ShareFullPages ||
            length > slot.limit || length > slot.pages.size() * slab ||
            !slot.grant.allows(length) || length < slot.frozen)
            throw std::invalid_argument("unauthorized publication");
        for (size_t i = 0; i < length / chunk; ++i)
            nodes->at(slot.grant.path[i]).live = slot.pages.at(i / 2);
        slot.frozen = length;
    }
};

} // namespace ik2::batch_prefix
