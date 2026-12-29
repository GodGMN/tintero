#include "../src/ik2/ik2_batch_checkpoints.hpp"
#include <iostream>
#include <sstream>
#include <source_location>
#include <string_view>

namespace {
using namespace ik2::batch_prefix;
using Store = Directory<int>::Store;
using Ids = std::vector<int>;
using Limits = std::numeric_limits<size_t>;

void check(bool ok, std::source_location line = std::source_location::current()) {
    if (!ok) throw std::runtime_error("batch checkpoint invariant at " + std::to_string(line.line()));
}
template<class F> void reject(F fn) {
    try { fn(); }
    catch (const std::logic_error&) { return; }
    throw std::runtime_error("accepted invalid checkpoint operation");
}

Ids prompt(std::string_view key, int tail = 31) {
    Ids ids;
    for (char c : key) ids.insert(ids.end(), chunk, c - 'a');
    if (tail >= 0) ids.push_back(tail);
    return ids;
}

Store make(std::initializer_list<std::string_view> keys, size_t limit = 100, uint64_t ttl = 64,
           size_t block = 10, size_t state = 6) {
    std::stringstream in;
    for (auto k : keys) {
        auto ids = prompt(k, -1);
        for (size_t i = 0; i < ids.size(); ++i) in << (i ? "," : "") << ids[i];
        in << '\n';
    }
    return Store(in, 6 * chunk, 32, 4, limit, block, state, ttl);
}

std::map<uint8_t*, size_t> live;
Store::Buffer alloc(size_t n) {
    check(n == 10 || n == 6);
    auto* p = new uint8_t[n]{};
    live.emplace(p, n);
    return {p, [](uint8_t* b) { check(live.erase(b) == 1); delete[] b; }};
}
void usage(const Store& s, size_t expected, size_t readers = 0) {
    size_t count = 0;
    for (const auto& pair : live) count += pair.second;
    check(count == expected && count == s.stats().payload && s.stats().readers == readers);
}
auto capture(std::string_view key) {
    return [=](auto missing, auto state) {
        for (auto& dst : missing) std::fill(dst.bytes.begin(), dst.bytes.end(), key.at(dst.index));
        std::fill(state.begin(), state.end(), key.back());
        return true;
    };
}
auto restore(std::string_view key) {
    return [=](auto blocks, auto state) {
        check(!blocks.empty() && blocks.size() <= key.size());
        for (size_t i = 0; i < blocks.size(); ++i)
            for (auto b : blocks[i]) check(b == key[i]);
        for (auto b : state) check(b == key[blocks.size() - 1]);
        return true;
    };
}
void seed(Store& s, std::string_view key, size_t slot = 0) {
    auto t = s.admit(slot, prompt(key));
    check(s.start(t, restore(key)) == 0);
    check(s.advance(t, chunk * key.size(), alloc, capture(key)));
    s.finish(t);
}

void grants_and_ownership() {
    auto s = make({"a","abc","abd","dbc"});
    auto a = s.admit(0, prompt("abc", 9));
    auto b = s.admit(1, prompt("abc", 27));
    auto c = s.admit(2, prompt("abd"));
    check(!s.wait(a) && s.wait(b) && s.wait(c));
    reject([&] { s.start(b, restore("abc")); });
    check(s.start(a, restore("")) == 0);
    check(s.advance(a, chunk, alloc, capture("a")));
    check(!s.advance(a, 2 * chunk, alloc, capture("ab")));
    check(s.wait(b) && !s.wait(c) && s.start(c, restore("abd")) == chunk);
    check(s.advance(a, 3 * chunk, alloc, capture("abc")));
    check(!s.advance(a, 3 * chunk + 1, alloc, capture("abc")));
    check(s.start(b, restore("abc")) == 3 * chunk);
    s.finish(a);
    usage(s, 42, 2);
    check(s.advance(c, 3 * chunk, alloc, capture("abd")));
    usage(s, 58, 2); // Only the third block and the private state were missing.
    s.finish(c);
    s.finish(b);
    auto repeat = s.admit(0, prompt("abc", -1));
    check(s.start(repeat, restore("abc")) == chunk);
    s.finish(repeat);
    auto other = s.admit(0, prompt("dbc"));
    check(s.start(other, restore("")) == 0);
    s.finish(other);
    usage(s, 58);
}

void expiration() {
    auto s = make({"a","b"}, 16, 2);
    seed(s, "a");
    auto r1 = s.admit(0, prompt("a"));
    auto r2 = s.admit(1, prompt("a"));
    // Both admissions happened before start. At the second admission the lease expired.
    check(s.start(r1, restore("")) == 0 && s.wait(r2));
    s.finish(r1);
    check(s.start(r2, restore("")) == 0);
    s.finish(r2);
    usage(s, 0);
    seed(s, "a");
    auto a = s.admit(1, prompt("a"));
    check(s.start(a, restore("a")) == chunk);
    auto b = s.admit(2, prompt("a"));
    check(s.start(b, restore("a")) == chunk);
    auto competing = s.admit(0, prompt("b"));
    check(s.start(competing, restore("")) == 0);
    check(!s.advance(competing, chunk, alloc, capture("b")));
    s.finish(competing);
    auto cold = s.admit(3, prompt("a"));
    check(s.start(cold, restore("")) == 0);
    check(!s.advance(cold, chunk, alloc, capture("a")));
    usage(s, 16, 2);
    s.finish(b);
    usage(s, 16, 1);
    check(!s.advance(cold, chunk, alloc, capture("a")));
    s.finish(a);
    usage(s, 0);
    check(s.stats().expirations == 2);
    check(s.advance(cold, chunk, alloc, capture("a")));
    s.finish(cold);
    auto latest = s.admit(1, prompt("a"));
    check(s.start(latest, restore("a")) == chunk);
    s.finish(latest);
}

void budget() {
    for (int i = 0; i < 3; ++i) {
        auto s = make({"abc"}, 35, 10, i == 1 ? Limits::max() : 10, i == 2 ? Limits::max() : 6);
        auto a = s.admit(0, prompt("abc"));
        check(s.start(a, restore("")) == 0);
        check(!s.advance(a, 3 * chunk, alloc, capture("abc")));
        usage(s, 0);
        s.finish(a);
    }
    auto s = make({"a","b","cd"}, 32);
    seed(s, "a");
    seed(s, "b");
    auto a = s.admit(0, prompt("a"));
    check(s.start(a, restore("a")) == chunk);
    auto c = s.admit(1, prompt("cd"));
    check(s.start(c, restore("")) == 0);
    check(!s.advance(c, 2 * chunk, alloc, capture("cd")));
    check(!s.stats().evictions);
    usage(s, 32, 1);
    s.finish(c);
    s.finish(a);
    seed(s, "cd");
    check(s.stats().evictions == 2 && s.stats().peak == 32);
    usage(s, 26);
}

void cancellation_and_errors() {
    auto s = make({"ab"});
    auto old = s.admit(0, prompt("ab"));
    auto waiter = s.admit(1, prompt("ab"));
    check(s.wait(waiter));
    s.finish(old);
    check(!s.wait(waiter));
    auto next = s.admit(0, prompt("ab"));
    reject([&] { s.finish(old); });
    reject([&] { s.admit(0, prompt("ab")); });
    check(!s.advance(old, 2 * chunk, alloc, capture("ab")));
    s.finish(waiter);
    check(s.start(next, restore("")) == 0);
    check(!s.advance(next, 2 * chunk, alloc, [](auto, auto) { return false; }));
    s.finish(next);
    for (int fail = 0; fail < 3; ++fail) {
        auto t = s.admit(0, prompt("ab"));
        auto peer = s.admit(1, prompt("ab"));
        check(s.start(t, restore("")) == 0);
        int n = 0;
        check(!s.advance(t, 2 * chunk, [&](size_t bytes) {
            reject([&] { s.finish(t); });
            return n++ == fail ? Store::Buffer(nullptr, nullptr) : alloc(bytes);
        }, capture("ab")));
        check(!s.wait(peer) && s.start(peer, restore("")) == 0);
        s.finish(t);
        s.finish(peer);
        usage(s, 0);
    }
    for (int fail = 0; fail < 4; ++fail) {
        auto t = s.admit(0, prompt("ab"));
        check(s.start(t, restore("")) == 0);
        int n = 0;
        bool failed = false;
        try {
            s.advance(t, 2 * chunk, [&](size_t bytes) {
                if (n++ == fail) throw std::bad_alloc();
                return alloc(bytes);
            }, [&](auto, auto) -> bool { throw std::bad_alloc(); });
        } catch (const std::bad_alloc&) { failed = true; }
        check(failed);
        s.finish(t);
        usage(s, 0);
    }
    // A ticket cannot cross a catalog boundary even at the same slot and serial.
    auto other = make({"ab"});
    auto isolated = make({"ab"});
    auto x = other.admit(0, prompt("ab"));
    auto y = isolated.admit(0, prompt("ab"));
    reject([&] { isolated.start(x, restore("")); });
    check(!isolated.advance(x, chunk, alloc, capture("a")));
    other.finish(x);
    isolated.finish(y);
    auto gone = [] {
        auto temp = make({"ab"});
        return temp.admit(0, prompt("ab"));
    }();
    reject([&] { other.finish(gone); });
    seed(s, "ab");
    auto t = s.admit(0, prompt("ab"));
    check(!s.start(t, [](auto, auto) { return false; }));
    usage(s, 26);
    check(s.start(t, restore("ab")) == 2 * chunk);
    auto another = make({"ab"});
    auto foreign = another.admit(0, prompt("ab"));
    reject([&] { another.finish(t); });
    check(another.start(foreign, restore("")) == 0);
    another.finish(foreign);
    s.finish(t);
}

void retry_and_wait_policy() {
    auto s = make({"a","b"}, 16);
    seed(s, "b");
    auto stalled = s.admit(0, prompt("a"));
    auto t = s.admit(1, prompt("a"));
    auto peer = s.admit(2, prompt("a"));
    check(s.wait(t) && s.wait(peer));
    check(s.start(t, restore(""), Store::Start::UseAvailable) == 0);
    s.finish(stalled);
    check(s.wait(peer));
    check(!s.advance(t, chunk, [](size_t) { return Store::Buffer(nullptr, nullptr); }, capture("a")));
    check(s.stats().evictions == 1 && !s.wait(peer));
    usage(s, 0);
    check(!s.advance(t, chunk, alloc, [](auto, auto) { return false; }));
    usage(s, 0);
    reject([&] {
        s.advance(t, chunk, alloc, [](auto, auto) -> bool { throw std::logic_error("copy"); });
    });
    usage(s, 0);
    check(s.advance(t, chunk, alloc, capture("a")));
    reject([&] { s.advance(t, chunk, alloc, capture("a")); });
    check(s.start(peer, restore("a")) == chunk);
    usage(s, 16, 1);
    s.finish(t);
    s.finish(peer);
    auto b = s.admit(0, prompt("b"));
    check(s.start(b, restore("")) == 0);
    check(!s.advance(b, chunk, alloc, [](auto, auto) { return false; }));
    check(!s.advance(b, chunk + 1, alloc, capture("b")));
    reject([&] { s.advance(b, chunk, alloc, capture("b")); });
    s.finish(b);
    usage(s, 0);
}

void lru() {
    auto s = make({"a","b","c"}, 32);
    seed(s, "a");
    seed(s, "b");
    auto a = s.admit(0, prompt("a"));
    auto b = s.admit(1, prompt("b"));
    check(s.start(b, restore("b")) == chunk);
    check(s.start(a, restore("a")) == chunk);
    s.finish(a);
    s.finish(b);
    seed(s, "c");
    auto last = s.admit(0, prompt("a"));
    check(s.start(last, restore("a")) == chunk);
    s.finish(last);
    check(s.stats().evictions == 1);
}
} // namespace

int main() try {
    for (auto test : {grants_and_ownership, expiration, budget, cancellation_and_errors, retry_and_wait_policy, lru}) {
        test();
        check(live.empty());
    }
    std::cout << "PASS checkpoint grants, ownership, expiry, budgets, cancellation, recovery and LRU\n";
    return 0;
}
catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; }
