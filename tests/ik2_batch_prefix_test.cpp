// Model each 1,024-token chunk with one integer. No driver or model required.
#include "../src/ik2/ik2_batch_prefix.hpp"
#include <iostream>
#include <sstream>
#include <string_view>
#include <type_traits>

namespace {
using namespace ik2::batch_prefix;
using Catalog = Directory<int>;
using Page = Catalog::Page;
using Ids = std::vector<int>;
constexpr auto share = Mapping::ShareFullPages;

void check(bool ok) {
    if (!ok) throw std::runtime_error("batch prefix invariant");
}

template<class F> void reject(F fn) {
    try { fn(); }
    catch (const std::logic_error&) { return; }
    throw std::runtime_error("accepted invalid prefix operation");
}

Ids prompt(std::string_view key) {
    Ids result;
    for (char c : key) result.insert(result.end(), chunk, c - 'a');
    return result;
}

std::string catalog(std::initializer_list<std::string_view> keys) {
    std::ostringstream stream;
    for (auto key : keys) {
        auto ids = prompt(key);
        for (size_t i = 0; i < ids.size(); ++i) stream << (i ? "," : "") << ids[i];
        stream << "\r\n";
    }
    return stream.str();
}

auto allocate = [] { return std::make_unique<Page>(); };
auto restore = [](int& dst, size_t i) { dst = 1 + int(i); return true; };
auto copy = [](int& dst, const int& src) { dst = src; return true; };

void grants() {
    const auto list = catalog({"a", "abc", "dbc"});
    for (auto bad : std::vector<std::string>{"", "\r\n", "3,", "-1", "-0", "32", "1 \n", "1, 0", "3,2",
             catalog({"a","a"}), catalog({"abcd"}), list + "1,2,", list + "100000000000000"}) {
        reject([&] { std::istringstream in(bad); Catalog d(in, 4 * chunk, 32); });
    }
    const auto rest = catalog({"a"}).substr(1);
    for (auto bad : {"-0", "-1", "+0", "32", "99999999999999999999", "0 ", "x"}) {
        reject([&] { std::istringstream in(bad + rest); Catalog d(in, 4 * chunk, 32); });
    }
    auto expired = [&] {
        std::istringstream in(list);
        Catalog temp(in, 4 * chunk, 32);
        return temp.match(prompt("abc"));
    }();
    check(!expired.allows(chunk));
    std::istringstream in(list), other(list);
    Catalog a(in, 4 * chunk, 32), b(other, 4 * chunk, 32);
    reject([&] { a.bind(expired, chunk, share, allocate, restore, copy); });
    auto ids = prompt("abc");
    const auto path = a.match(ids);
    check(path.length() == 3 * chunk && path.allows(chunk) && !path.allows(2 * chunk));
    check(!path.allows(0) && !path.allows(chunk - 1) && !path.allows(4 * chunk));
    ids.push_back(30);
    check(a.match(ids).length() == path.length());
    ids[3 * chunk - 1] = 4;
    check(a.match(ids).length() == chunk); // Only the explicitly listed fallback.
    check(a.match(prompt("dbx")).length() == 0 && a.match(prompt("xbc")).length() == 0);
    reject([&] { a.bind(path, 2 * chunk, share, allocate, restore, copy); });
    reject([&] { b.bind(path, chunk, share, allocate, restore, copy); });
    auto writer = a.bind(path, 0, share, allocate, restore, copy);
    reject([&] { b.publish(*writer, chunk); });
    reject([&] { a.publish(*writer, 2 * chunk); });
    reject([&] { a.publish(*writer, 4 * chunk); });
    a.publish(*writer, 3 * chunk);
    reject([&] { a.publish(*writer, chunk); });
    auto cold = b.bind(b.match(prompt("abc")), 3 * chunk, share, allocate, restore, copy);
    check(&cold->page(0) != &writer->page(0) && cold->page(0)[0] == 1);
    auto different = a.bind(a.match(prompt("dbc")), 3 * chunk, share, allocate, restore, copy);
    check(different->page(1)[0] == 3); // Equal last chunk, different ancestry.
}

void ownership() {
    static_assert(!std::is_copy_constructible_v<Catalog::Binding>);
    std::istringstream input(catalog({"abc", "abcd"}));
    Catalog d(input, 5 * chunk, 32);
    auto grant = d.match(prompt("abcd"));
    int live = 0;
    auto get = [&] {
        ++live;
        return std::shared_ptr<Page>(new Page{}, [&](Page* page) { --live; delete page; });
    };
    auto producer = d.bind(grant, 0, share, get, restore, copy);
    for (int i = 0; i < 4; ++i) producer->writable_chunk(i) = 10 + i;
    d.publish(*producer, 4 * chunk);
    reject([&] { producer->writable_chunk(0); });
    auto full = d.bind(grant, 4 * chunk, share, get, restore, copy);
    check(&full->page(1) == &producer->page(1) && &full->page(2) != &producer->page(2));
    reject([&] { full->writable_chunk(3); });
    auto private_copy = d.bind(grant, 4 * chunk, Mapping::Private, get, restore, copy);
    check(private_copy->page(0)[0] == 1 && private_copy->page(1)[1] == 4);
    reject([&] { d.publish(*private_copy, 4 * chunk); });
    full.reset();
    private_copy.reset();

    auto shorter = d.match(prompt("abcx"));
    check(shorter.length() == 3 * chunk);
    std::vector<Catalog::Binding> readers;
    for (int i = 0; i < 7; ++i) {
        auto reader = d.bind(shorter, 3 * chunk, share, get, restore, copy);
        check(&reader->page(0) == &producer->page(0));
        check(&reader->page(1) != &producer->page(1) && reader->page(1) == Page{12, 0});
        reject([&] { reader->writable_chunk(2); });
        reader->writable_chunk(3) = 50 + i;
        reject([&] { d.publish(*reader, 4 * chunk); });
        readers.push_back(std::move(*reader));
    }
    check(live == 3 + 7 * 2 && producer->page(1)[1] == 13);
    producer.reset();
    for (int i = 0; i < 7; ++i)
        check(readers[i].page(0)[0] == 10 && readers[i].page(1) == Page{12, 50 + i});
    readers.clear();
    check(live == 0);
    auto miss = d.bind(grant, 3 * chunk, share, get, restore, copy);
    check(miss->page(0) == Page{1, 2} && miss->page(1) == Page{3, 0});
}

void failures() {
    std::istringstream input(catalog({"a"}));
    Catalog d(input, 2 * slab, 32);
    auto g = d.match(prompt("ax"));
    auto writer = d.bind(g, 0, share, allocate, restore, copy);
    writer->writable_chunk(0) = 8;
    d.publish(*writer, chunk);
    writer->writable_chunk(1) = 99;
    auto fail = [](int&, auto) { return false; };
    check(!d.bind(g, chunk, share, allocate, restore, fail));
    check(!d.bind(g, chunk, Mapping::Private, allocate, fail, copy));
    std::weak_ptr<Page> first;
    auto limited = [&]() -> std::shared_ptr<Page> {
        if (!first.expired()) return {};
        auto p = std::make_shared<Page>();
        first = p;
        return p;
    };
    check(!d.bind(g, chunk, share, limited, restore, copy) && first.expired());
    auto retry = d.bind(g, chunk, share, allocate, restore, copy);
    check(retry->page(0) == Page{8, 0});
    d.publish(*retry, chunk);
    writer.reset();
    auto follower = d.bind(g, chunk, share, allocate, restore, copy);
    check(follower->page(0) == Page{8, 0});
}
} // namespace

int main() {
    grants();
    ownership();
    failures();
    std::cout << "Mini prefix grants, ownership and private tails passed\n";
}
