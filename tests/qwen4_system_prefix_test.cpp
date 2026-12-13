#include "../src/qwen4/system_prefix.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>

using namespace qwen4;

static void check(bool result) {
    if (!result) throw std::runtime_error("system prefix invariant failed");
}

static std::vector<int> prompt(int tool, int system, int user) {
    return {248045, 8678, 198, 42, tool, 248058, 248059, 248046, 198,
            248045, 8678, 198, 12, 13, system, 248046, 198,
            248045, 846, 198, user, 248046, 198};
}

int main() {
    const auto a = prompt(34, 45, 56);
    const auto b = prompt(34, 45, 78);
    const auto c = prompt(29, 45, 56);
    const auto d = prompt(34, 88, 56);
    const std::string tag(64, 'a');
    const auto hint = "17:" + tag;
    const auto key = SystemPrefixKey::parse(hint, a, 6, 3, false);
    check(key.tokens == 17 && key.position == 12);
    check(!SystemPrefixKey::parse(hint, a, 18, 3, false).position);
    for (auto bad : {"", "0:abc", "17:", "17:1", "3:zz", "x:invalid"})
        check(!SystemPrefixKey::parse(bad, a, 1, 0, false).position);
    for (const auto& bad : {"9:" + tag, "16:" + tag, "18:" + tag, "23:" + tag, "17:" + std::string(64, 'x')})
        check(!SystemPrefixKey::parse(bad, a, 1, 0, false).position);
    for (size_t i = 0; i <= a.size(); ++i) {
        const auto truncated = std::vector<int>(a.begin(), a.begin() + i);
        check(bool(SystemPrefixKey::parse(hint, truncated, 6, 3, false).position) == (i >= 20));
    }
    for (auto [i, id] : std::vector<std::pair<int, int>>{{0, 0}, {1, 846}, {4, 248045}, {5, 248046},
                                                         {10, 74455}, {15, 0}, {16, 0}, {18, 8678}}) {
        auto invalid = a;
        invalid[i] = id;
        check(!SystemPrefixKey::parse(hint, invalid, 6, 3, false).position);
    }

    SystemPrefixCache cache;
    using Snapshot = SystemPrefixCache::Snapshot;
    constexpr size_t bytes = 1024;
    const size_t cost = SystemPrefixCache::Entry::charge(key.tokens, bytes);
    auto capture = [] { return Snapshot{std::vector<uint8_t>(bytes, 9), 12, 0}; };
    cache.budget = cost - 1;
    check(!cache.stage(key, a, bytes, []() -> Snapshot { throw std::runtime_error("over budget"); }));
    cache.budget = 2 * cost;
    check(!cache.stage(key, a, bytes, []() -> Snapshot { throw std::bad_alloc(); }));
    check(!cache.stage(key, a, bytes, [] { return Snapshot{{}, 12, 0}; }));
    check(!cache.stage(key, a, bytes, [] { return Snapshot{std::vector<uint8_t>(bytes), 13, 0}; }));
    auto cancelled = cache.stage(key, a, bytes, capture);
    check(cancelled && cancelled->tokens.size() == 17 && !cache.find(key, a));
    cancelled.reset();
    check(!cache.find(key, a) && cache.bytes() == 0);

    auto save = [&](const auto& ids) {
        auto entry = cache.stage(key, ids, bytes, capture);
        check(entry.has_value());
        cache.publish(std::move(*entry));
        check(cache.bytes() <= cache.budget);
    };
    save(a);
    check(cache.find(key, b) && cache.find(key, b)->data[0] == 9);
    check(!cache.find(key, c) && !cache.find(key, d));
    check(!cache.find(SystemPrefixKey::parse(hint, a, 6, 4, false), a));
    check(!cache.find(SystemPrefixKey::parse(hint, a, 6, 3, true), a));
    check(!cache.find(SystemPrefixKey::parse("17:" + std::string(64, 'b'), a, 6, 3, false), a));
    save(c);
    check(cache.find(key, a) != nullptr);
    save(d);  // C was least recently used.
    check(!cache.find(key, c) && cache.find(key, d) && cache.find(key, a));
    cache.unload(4);
    check(cache.find(key, a) != nullptr);
    cache.unload(3);
    check(!cache.find(key, a) && !cache.bytes());
    std::puts("Qwen4 system prefix framing, variants, budget, cancellation and LRU passed");
}
