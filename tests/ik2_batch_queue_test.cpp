#include "../src/ik2/ik2_batch_pool.hpp"
#include <iostream>
#include <sstream>
#include <source_location>

namespace {
using namespace ik2::batch_prefix;
using Dir = Directory<std::shared_ptr<int>>;
using Store = Dir::Store;
using Queue = Store::Queue;

void require(bool ok, std::source_location where = std::source_location::current()) {
    if (!ok) throw std::runtime_error("batch queue invariant at " + std::to_string(where.line()));
}
template<class F> void reject(F fn) {
    try { fn(); }
    catch (const std::logic_error&) { return; }
    throw std::runtime_error("invalid operation accepted");
}
std::vector<int> input(int tail) {
    std::vector<int> ids(3 * chunk, 7);
    ids.push_back(tail);
    return ids;
}
std::stringstream catalog() {
    std::stringstream in;
    for (int count : {2, 3}) {
        for (int i = 0; i < count * chunk; ++i) in << (i ? "," : "") << 7;
        in << '\n';
    }
    return in;
}
Store::Buffer host(size_t n) {
    return {new uint8_t[n], [](uint8_t* b) { delete[] b; }};
}
auto allocate() {
    return std::make_shared<Dir::Page>(Dir::Page{std::make_shared<int>(-1), std::make_shared<int>(-1)});
}
auto capture = [](auto parts, auto state) {
    for (auto& p : parts) p.bytes[0] = uint8_t(41 + p.index);
    state[0] = 29;
    return true;
};
struct Transfers {
    size_t copies = 0, uploads = 0;
    bool ok = true;

    std::optional<size_t> bind(Queue& q, int s) {
        size_t i = 0;
        return q.start(s, 4 * chunk, allocate, [&](auto& part, auto block) {
            require(block[0] == 41 + i++);
            *part = block[0];
            ++uploads;
            return true;
        }, [&](auto& to, const auto& from) {
            require(*to == -1 && *from == 43);
            *to = *from;
            ++copies;
            return true;
        }, [&](size_t n, auto state) {
            require(n == 3 * chunk && state[0] == 29);
            return ok;
        });
    }
};

void cohort(Mapping mode) {
    auto in = catalog();
    Queue q(in, 6 * chunk, 32, 4, 8, 1, 1, 32, mode);
    auto a = q.admit(2, input(8));
    auto b = q.admit(0, input(9));
    Transfers t;
    require(q.defer(0, 4 * chunk, 6));
    require(q.defer(2, 4 * chunk, 1));
    require(!q.defer(2, 4 * chunk, 2));
    require(t.bind(q, 2) == 0);
    require(!q.defer(2, 4 * chunk, 0));
    const auto& p = *q.bound(2);
    require(p.size() == 2);
    for (size_t j = 0; j < 3; ++j) {
        *p.page(j / 2)[j % 2] = int(41 + j);
        require(q.advance(2, a, (j + 1) * chunk, host, capture) == (j > 0));
        require(q.leads_tail(2) == (j == 2));
    }
    *p.page(1)[1] = 211; // Private suffix, including the second half of a live page.
    // Same length and private tail as a reader, but different content in the
    // first approved chunk. Neither host state nor a live page may be reused.
    auto other = input(9);
    other[chunk - 1] = 5;
    const auto unrelated = q.admit(1, other);
    require(t.bind(q, 1) == 0 && !q.stats().readers && !t.copies && !t.uploads);
    const auto& cold = *q.bound(1);
    for (size_t j = 0; j < cold.size(); ++j)
        require(&cold.page(j) != &p.page(j) && *cold.page(j)[0] == -1);
    q.finish(1, unrelated);
    require(!q.defer(0, 4 * chunk, 2));
    const bool shared = mode == Mapping::ShareFullPages;
    require(q.defer(0, 4 * chunk, 1) != shared);
    t.ok = false;
    require(!t.bind(q, 0) && !q.bound(0) && q.stats().readers == 0);
    t = {};
    require(t.bind(q, 0) == 3 * chunk && q.stats().readers == 1);
    const auto& c = *q.bound(0);
    require(c.size() == 2 && (&c.page(0) == &p.page(0)) == shared);
    require(&c.page(1) != &p.page(1) && *c.page(1)[1] == -1);
    *c.page(1)[1] = 249;
    require(*p.page(1)[1] == 211 && *c.page(1)[0] == 43);
    require(t.copies == size_t(shared) && t.uploads == (shared ? 0u : 3u));
    q.finish(2, a);
    require(*c.page(0)[0] == 41 && *c.page(0)[1] == 42);
    q.finish(0, b);
    require(q.stats().readers == 0);
    auto next = q.admit(2, input(10));
    reject([&] { q.finish(2, a); });
    require(!q.advance(2, a, chunk, host, capture));
    require(t.bind(q, 2) == 3 * chunk);
    require(t.uploads == (shared ? 3u : 6u));
    q.finish(2, next);
}

void failure() {
    auto in = catalog();
    Queue q(in, 6 * chunk, 32, 4, 8, 1, 1, 32, Mapping::ShareFullPages);
    auto a = q.admit(2, input(9));
    auto b = q.admit(0, input(11));
    Transfers t;
    int attempts = 0;
    auto never = [](auto&&, auto&&) { throw std::logic_error("unexpected copy"); return false; };
    reject([&] { q.start(2, chunk, allocate, never, never, never); });
    require(!q.start(2, 4 * chunk, [&] {
        return ++attempts == 1 ? allocate() : std::shared_ptr<Dir::Page>();
    }, never, never, never));
    require(!q.bound(2) && !q.stats().readers && q.defer(0, 4 * chunk, 2));
    q.finish(2, a);
    require(!q.defer(0, 4 * chunk, 2) && t.bind(q, 0) == 0);
    q.finish(0, b);

    auto spec = catalog();
    Dir d(spec, 6 * chunk, 32);
    auto match = d.match(input(9));
    auto short_slot = d.bind(match, 0, Mapping::ShareFullPages, allocate, never, never, 2 * chunk);
    reject([&] { d.publish(*short_slot, 3 * chunk); });
    require(d.private_pages(match, 2 * chunk, Mapping::ShareFullPages, 4 * chunk) == 2);
}

size_t live_host = 0;
void admission_lifetime(Mapping mode) {
    // Every host allocation in this fixture is one byte. Check actual ownership
    // as well as accounting, including eviction and destruction of the last entry.
    require(live_host == 0);
    auto tracked = [](size_t n) -> Store::Buffer {
        require(n == 1);
        auto* p = new uint8_t[n];
        ++live_host;
        return {p, [](uint8_t* b) { delete[] b; --live_host; }};
    };
    auto in = catalog();
    // Four host bytes fit three chunks and one state, not two states.
    Queue q(in, 6 * chunk, 32, 4, 4, 1, 1, 2, mode);
    Transfers t;
    const auto producer = q.admit(0, input(8));
    const auto waiting = q.admit(1, input(9));
    require(q.defer(1, 4 * chunk, 2) && !q.bound(1));
    q.finish(1, waiting);  // STOP before binding must release the ticket only.
    require(!q.serial(1) && !q.stats().readers && !q.stats().payload);

    require(t.bind(q, 0) == 0);
    for (size_t j = 0; j < 3; ++j)
        *q.bound(0)->page(j / 2)[j % 2] = int(41 + j);
    require(q.advance(0, producer, 2 * chunk, tracked, capture));
    require(live_host == 3 && q.stats().payload == 3 && q.stats().evictions == 0);
    require(q.advance(0, producer, 3 * chunk, tracked, capture));
    require(q.stats().payload == 4 && q.stats().evictions == 1 && q.stats().checkpoints == 1);
    const auto reader = q.admit(1, input(10));
    reject([&] { q.finish(1, waiting); });
    require(t.bind(q, 1) == 3 * chunk && q.stats().readers == 1);
    std::weak_ptr<int> first = q.bound(0)->page(0)[0], suffix = q.bound(0)->page(1)[1];
    std::weak_ptr<int> borrowed = q.bound(1)->page(0)[0], copied = q.bound(1)->page(1)[0];
    q.finish(0, producer);
    require(suffix.expired() && first.expired() == (mode == Mapping::Private));
    require(!borrowed.expired() && !copied.expired() && live_host == 4);

    // Age advances on admission, even for an unrelated cancelled request.
    auto other = input(11);
    other[0] = 5;
    q.finish(2, q.admit(2, other));
    const auto fresh = q.admit(2, input(12));
    require(t.bind(q, 2) == 0);  // expired grants give no new host or page hits
    require(&q.bound(2)->page(0) != &q.bound(1)->page(0));
    require(*q.bound(1)->page(0)[0] == 41 && *q.bound(2)->page(0)[0] == -1);
    require(!q.advance(2, fresh, 3 * chunk, tracked, capture));  // old reader pins the budget
    require(q.stats().readers == 1 && q.stats().payload == 4 && !q.stats().expirations);
    q.finish(1, reader);
    require(first.expired() && borrowed.expired() && copied.expired() && live_host == 0);
    require(!q.stats().payload && !q.stats().readers && q.stats().expirations == 1);
    require(q.advance(2, fresh, 3 * chunk, tracked, capture));  // retry at the same live boundary
    std::weak_ptr<int> retried = q.bound(2)->page(0)[0];
    q.finish(2, fresh);
    require(retried.expired() && live_host == 4);
    require(q.stats().peak == 4 && q.stats().payload == 4 && !q.stats().readers);
}

void pool_bounds() {
    require(pool_pages("96", 3 * slab, 4, 32) == 3);
    for (auto n : {"0","-1","95","97","416","invalid"})
        reject([&] { pool_pages(n, 3 * slab, 4, 32); });
    Pool pool;
    pool.init(Bytes(new uint8_t[16], std::default_delete<uint8_t[]>()), 2, 8);
    auto a = pool.take(), b = pool.take(), reader = b;
    require(a && b && a != b && !pool.take());
    b.reset();
    require(!pool.available());
    reader.reset();
    require(pool.available() == 1);
    a.reset();
    require(pool.available() == 2);
}
} // namespace

int main() try {
    cohort(Mapping::ShareFullPages);
    cohort(Mapping::Private);
    failure();
    admission_lifetime(Mapping::Private);
    admission_lifetime(Mapping::ShareFullPages);
    require(live_host == 0);
    pool_bounds();
    std::cout << "PASS private tails, capacity, rollback, stale releases and reader lifetimes\n";
} catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; }
