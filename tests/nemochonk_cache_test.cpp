#include "../src/nemochonk/cache.hpp"

#include <iostream>
#include <random>
#include <set>

static void check(bool ok) {
    if (!ok) throw std::runtime_error("NemoChonk expert cache mismatch");
}

int main() {
    std::mt19937 rng(42);
    for (int capacity : {0, 10, 65, 101, 512}) {
        nemo::Cache cache(capacity);
        std::array<int, 512> gpu;
        gpu.fill(-1);
        std::vector<int> lru;
        for (int i = 0; i < 500; ++i) {
            std::vector<int> ids(i % 41 ? 10 : 1300);
            for (int& id : ids) id = int(rng() % 512);
            std::vector<int> slots(ids.size());
            std::set<int> seen(ids.begin(), ids.end());
            std::set<int> expected;
            for (int id : seen)
                if (std::find(lru.begin(), lru.end(), id) == lru.end()) expected.insert(id);
            cache.prepare(ids, slots, 512 - capacity, [&](int id, int row) {
                check(expected.erase(id) == 1);
                gpu.at(row) = id;
            });
            check(expected.empty());
            for (size_t j = 0; j < ids.size(); ++j) check(gpu.at(slots[j]) == ids[j]);
            for (int id : ids) {
                std::erase(lru, id);
                if (cache.lookup(id) != -1) lru.push_back(id);
            }
            if (int(lru.size()) > capacity) lru.erase(lru.begin(), lru.end() - capacity);
            check(int(lru.size()) <= capacity);
            for (int id : lru) check(cache.lookup(id) >= 0 && gpu.at(cache.lookup(id)) == id);
        }
    }
    std::vector<int> groups;
    for (int base : {0, 0, 4, 20})
        for (int i = 0; i < nemo::selected; ++i) groups.push_back(base + i);
    check(nemo::fitting_tokens(groups, 10) == 2);
    check(nemo::fitting_tokens(groups, 13) == 2);
    check(nemo::fitting_tokens(groups, 14) == 3);
    check(nemo::fitting_tokens(groups, 24) == 4);
    check(nemo::fitting_tokens(std::span(groups).subspan(20), 10) == 1);
    nemo::Cache small(2);
    int slots[3]{}, first[] = {7, 9}, second[] = {8, 7};
    auto no_upload = [](int,int) {};
    small.prepare(first, std::span(slots, 2), 0, no_upload);
    small.prepare(second, std::span(slots, 2), 0, no_upload);
    check(small.lookup(9) == -1 && small.lookup(7) >= 0 && small.lookup(8) >= 0);
    for (auto ids : {std::vector{1,2,3}, std::vector{1,-1,2}, std::vector{512,1,2}}) {
        bool threw = false;
        try { small.prepare(ids, slots, 0, no_upload); }
        catch (const std::logic_error&) { threw = true; }
        check(threw && small.lookup(7) >= 0 && small.lookup(8) >= 0);
    }
    nemo::Cache host(2);
    std::vector<int> evicted;
    for (int id : {4, 2, 4, 9, 3}) host.touch(id, [&](int old) { evicted.push_back(old); });
    check(evicted == std::vector<int>({2, 4}));
    nemo::Cache disabled;
    disabled.touch(3, [&](int old) { evicted.push_back(old); });
    check(evicted.back() == 3 && disabled.lookup(3) == -1);
    try {
        small.prepare(first, std::span(slots, 2), 0, [](int,int) { throw std::runtime_error("upload failed"); });
        check(false);
    } catch (const std::runtime_error& e) {
        check(std::string(e.what()) == "upload failed");
    }
    check(small.lookup(9) == -1);
    small.prepare(first, std::span(slots, 2), 0, no_upload);
    check(small.lookup(7) >= 0 && small.lookup(9) >= 0);
    std::cout << "NemoChonk cache tests passed\n";
}
