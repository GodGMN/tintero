#include "kv_store.hpp"

#include "../prefix_files.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <future>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace glimmer {
namespace {

constexpr int block = CheckpointStore::block;
constexpr int parts = CheckpointStore::parts;
constexpr size_t queue_limit = size_t(1) << 30;  // bytes waiting for the disk
constexpr int read_ahead = 4;                    // blocks read from disk at a time
constexpr int worthwhile = 1024;                 // fewer tokens are cheaper to read again than to store
constexpr double double_cost = 240000;           // position where a token takes twice as long to read (R9700)
constexpr double inner_weight = 0.25;            // edits inside a history are rarer than continuations

struct Free {
    void operator()(uint8_t* p) const { ::operator delete(p, std::align_val_t(4096)); }
};
struct Data {
    std::unique_ptr<uint8_t, Free> p;
    size_t size;
    explicit Data(size_t n) : p(static_cast<uint8_t*>(::operator new(n, std::align_val_t(4096)))), size(n) {}
};
using Bytes = std::shared_ptr<Data>;

struct Stored {
    Bytes ram, pending;            // pending: queued for the disk, readable until it is there
    int ram_refs = 0, disk_refs = 0;
    bool on_disk = false;          // written or queued
    uint64_t write = 0;            // the last write queued for it
};

enum Tier { Ram, Disk };

struct Node;
struct Checkpoint {
    CheckpointStore::Kind kind;
    bool in[2] = {false, false};
    uint64_t used = 0;
};
struct Node {
    Node* parent = nullptr;
    int index = -1;
    uint64_t key = 0;
    std::array<int, block> ids{};
    std::array<Stored, parts> part;
    std::vector<std::unique_ptr<Node>> children;
    std::unique_ptr<Checkpoint> checkpoint;

    Node* child(const int* tokens) const {
        for (const auto& c : children)
            if (std::equal(c->ids.begin(), c->ids.end(), tokens)) return c.get();
        return nullptr;
    }
};

#if defined(_WIN32) || defined(__linux__)
namespace fs = std::filesystem;
namespace files = tintero::files;
using files::digest;

constexpr std::string_view file_prefix = "tintero-glimmer-v1-";
constexpr std::string_view pending_suffix = ".pending";
constexpr std::array<char, 8> file_magic{'G', 'L', 'I', 'M', 'K', 'V', '0', '1'};
constexpr auto lifetime = std::chrono::hours(7 * 24);
constexpr char part_names[parts + 1] = {'g', 'l', 'r', 'c'};   // c: a checkpoint, no data
constexpr size_t header_bytes = 4096;

// One file per stored part. The name gives the owner and the block, the header repeats both.
struct Header {
    std::array<char, 8> magic;
    uint64_t identity, key, parent;
    uint32_t index, part, kind, reserved;
    uint64_t bytes, data_check;
    std::array<int, block> ids;
    uint64_t check;
};
static_assert(sizeof(Header) <= header_bytes);
uint64_t header_check(const Header& h) { return digest(&h, offsetof(Header, check)); }

struct Job {
    Node* node;                    // only compared and dereferenced on the engine thread
    int part;                      // parts: the checkpoint itself
    fs::path path;
    Header head{};
    Bytes data;
    uint64_t write = 0;
    bool remove = false, ok = false;
};
#endif

} // namespace

struct CheckpointStore::Impl {
    const Shape shape;
    const Options options;
    Node root;
    uint64_t clock = 0;
    size_t used[2] = {0, 0};
    size_t limit[2] = {0, 0};
    int step = 0;
    bool disk = false;
    const Node* restoring = nullptr;  // must stay in both tiers until its blocks are read

    Impl(const Shape& s, const Options& o) : shape(s), options(o) { limit[Ram] = o.ram; }

    // --- The parts a checkpoint needs -------------------------------------------------------

    bool needs(int count, int part, int index) const {
        if (!shape.bytes[part] || index >= count) return false;
        switch (part) {
        case Global: return index < count - shape.recent;
        case Local: return index >= count - shape.local;
        default: return index >= count - shape.recent;
        }
    }

    // Walks towards the root. The callback returns false to stop.
    template <class F> void each(Node* at, F&& visit) const {
        const int count = at->index + 1;
        for (Node* n = at; n->index >= 0; n = n->parent)
            for (int p = 0; p < parts; ++p)
                if (needs(count, p, n->index) && !visit(*n, p)) return;
    }

    static int& refs(Stored& s, Tier tier) { return tier == Ram ? s.ram_refs : s.disk_refs; }

    // Grouped by part in ascending order, as the engine wants its copies.
    std::vector<std::pair<Node*, int>> ordered(Node* at) const {
        std::vector<std::pair<Node*, int>> list;
        each(at, [&](Node& n, int p) { list.push_back({&n, p}); return true; });
        std::sort(list.begin(), list.end(), [](const auto& a, const auto& b) {
            return a.second != b.second ? a.second < b.second : a.first->index < b.first->index;
        });
        return list;
    }

    std::vector<Node*> checkpoints() const {
        std::vector<Node*> found;
        std::vector<const Node*> stack{&root};
        while (!stack.empty()) {
            const Node* n = stack.back();
            stack.pop_back();
            for (const auto& c : n->children) {
                if (c->checkpoint) found.push_back(c.get());
                stack.push_back(c.get());
            }
        }
        return found;
    }

    // Tokens to read again without this checkpoint, from the one before it.
    int gap(const Node* at, bool on_disk = false) const {
        const Node* n = at->parent;
        while (n->index >= 0 && !(n->checkpoint && (!on_disk || n->checkpoint->in[Disk]))) n = n->parent;
        return (at->index - n->index) * block;
    }

    // What losing the end of a conversation costs its next turn. Checkpoints inside the same
    // conversation don't count: they are worth less and should go first.
    static int tail(const Node* at) {
        const Node* n = at->parent;
        while (n->index >= 0 && n->children.size() < 2 && !(n->checkpoint && n->checkpoint->kind == Kind::Fork))
            n = n->parent;
        return (at->index - n->index) * block;
    }

    static bool last(const Node* at) { return at->children.empty(); }

    // --- Residency --------------------------------------------------------------------------

    void hold(Node* at, Tier tier) {
        at->checkpoint->in[tier] = true;
        each(at, [&](Node& n, int p) { ++refs(n.part[p], tier); return true; });
    }

    void release(Node* at, Tier tier) {
        if (!at->checkpoint->in[tier]) return;
        at->checkpoint->in[tier] = false;
        if (tier == Disk) remove_file(*at, parts);
        each(at, [&](Node& n, int p) {
            auto& s = n.part[p];
            if (--refs(s, tier)) return true;
            if (tier == Ram) {
                if (s.ram) used[Ram] -= shape.bytes[p];
                s.ram.reset();
            } else if (s.on_disk) {
                used[Disk] -= header_bytes + shape.bytes[p];
                s.on_disk = false;
                s.pending.reset();
                remove_file(n, p);
            }
            return true;
        });
    }

    // Forget checkpoints in no tier, then blocks that lead to none.
    void prune(Node* at) {
        if (at->checkpoint && !at->checkpoint->in[Ram] && !at->checkpoint->in[Disk]) at->checkpoint.reset();
        while (at->index >= 0 && !at->checkpoint && at->children.empty()) {
            Node* parent = at->parent;
            std::erase_if(parent->children, [&](const auto& c) { return c.get() == at; });
            at = parent;
        }
    }

    // Free at least `incoming` bytes of a tier. The victim gives back the least useful bytes:
    // few tokens to read again per byte it alone occupies, and long unused. Conversations
    // therefore lose the checkpoints inside them before the one their next turn needs.
    bool make_room(Tier tier, size_t incoming, const Node* keep) {
        // Evict nothing for a checkpoint that could never fit.
        size_t kept = 0;
        if (keep) each(const_cast<Node*>(keep), [&](Node&, int p) { return kept += shape.bytes[p], true; });
        if (std::max(incoming, kept) > limit[tier]) return false;
        while (used[tier] > limit[tier] - incoming) {
            if (tier == Disk && drop_foreign()) continue;
            Node* victim = nullptr;
            double worst = std::numeric_limits<double>::infinity();
            for (Node* at : checkpoints()) {
                if (at == keep || at == restoring || !at->checkpoint->in[tier]) continue;
                size_t freed = 0;
                each(at, [&](Node& n, int p) {
                    if (refs(n.part[p], tier) == 1) freed += shape.bytes[p];
                    // Sharing only grows towards the root, except across the edge of a window.
                    return p != Global || refs(n.part[p], tier) == 1 || n.index >= at->index - shape.local;
                });
                // Checkpoints that occupy nothing of their own can wait until something else goes.
                if (!freed) continue;
                const int tokens = last(at) ? tail(at) : gap(at);
                const double weight = last(at) || at->checkpoint->kind == Kind::Fork ? 1 : inner_weight;
                // Global attention reads the whole history, so late tokens cost more to read again.
                const double middle = (at->index + 1) * double(block) - tokens / 2.;
                const double score = weight * tokens * (1 + middle / double_cost) / double(freed) / double(clock - at->checkpoint->used + 1);
                if (score < worst) {
                    worst = score;
                    victim = at;
                }
            }
            if (!victim) return false;
            if (tier == Ram && disk && !victim->checkpoint->in[Disk] && last(victim) &&
                gap(victim, true) >= worthwhile)
                persist(victim);
            release(victim, tier);
            prune(victim);
        }
        return true;
    }

    void touch(Node* at) {
        for (Node* n = at; n->index >= 0; n = n->parent)
            if (n->checkpoint) n->checkpoint->used = clock;
    }

    // --- Disk -------------------------------------------------------------------------------
#if defined(_WIN32) || defined(__linux__)
    files::Lock lock;
    fs::path dir;
    uint64_t identity = 0;
    struct Foreign {
        fs::path path;
        size_t size;
        fs::file_time_type time;
    };
    std::vector<Foreign> foreign;  // files of other builds, models or settings, newest first

    std::mutex mutex;
    std::condition_variable wake, idle;
    std::deque<Job> queue;
    std::vector<Job> finished;
    size_t queued = 0;             // bytes, including the job in progress
    size_t running = 0;            // jobs, including the one in progress
    bool stop = false;
    std::thread writer;

    fs::path file(uint64_t key, int part) const {
        char name[64];
        std::snprintf(name, sizeof name, "%016llx-%016llx.%c", (unsigned long long)identity, (unsigned long long)key,
                      part_names[part]);
        return dir / (std::string(file_prefix) + name);
    }

    static bool write(Job& job) {
        auto pending = job.path;
        pending += pending_suffix;
        std::error_code ec;
        fs::remove(pending, ec);
        std::vector<uint8_t> head(header_bytes);
        if (job.data) job.head.data_check = digest(job.data->p.get(), job.data->size);
        job.head.check = header_check(job.head);
        std::memcpy(head.data(), &job.head, sizeof job.head);
        {
            auto f = files::open_file(pending, files::Mode::Create);
            if (!f || !files::write_all(f.get(), head.data(), head.size()) ||
                (job.data && !files::write_all(f.get(), job.data->p.get(), job.data->size)) || !files::commit(f.get())) {
                f.reset();
                fs::remove(pending, ec);
                return false;
            }
        }
        fs::rename(pending, job.path, ec);
        return !ec;
    }

    void work() {
        std::unique_lock guard(mutex);
        while (true) {
            wake.wait(guard, [&] { return stop || !queue.empty(); });
            if (queue.empty()) return;
            Job job = std::move(queue.front());
            queue.pop_front();
            guard.unlock();
            const size_t bytes = job.data ? job.data->size : 0;
            try {
                std::error_code ec;
                if (job.remove) fs::remove(job.path, ec);
                job.ok = job.remove || write(job);
            } catch (const std::exception&) {
                job.ok = false;
            }
            job.data.reset();
            guard.lock();
            queued -= bytes;
            --running;
            if (!job.remove) finished.push_back(std::move(job));
            idle.notify_all();
        }
    }

    void enqueue(Job job) {
        std::unique_lock guard(mutex);
        // Only a single checkpoint larger than the whole queue has to wait here.
        const size_t bytes = job.data ? job.data->size : 0;
        idle.wait(guard, [&] { return !queued || queued + bytes <= queue_limit; });
        queued += bytes;
        ++running;
        queue.push_back(std::move(job));
        wake.notify_one();
    }

    void remove_file(Node& n, int part) {
        if (!disk) return;
        Job job{};
        job.path = file(n.key, part);
        job.remove = true;
        enqueue(std::move(job));
    }

    uint64_t writes = 0;
    void write_file(Node& n, int part, Bytes data) {
        Job job{};
        job.write = ++writes;
        if (part < parts) n.part[part].write = job.write;
        job.node = &n;
        job.part = part;
        job.path = file(n.key, part);
        job.head = {file_magic, identity, n.key, n.parent->key, uint32_t(n.index), uint32_t(part),
                    part == parts ? uint32_t(n.checkpoint->kind) : 0u, 0, data ? data->size : 0, 0, n.ids, 0};
        job.data = std::move(data);
        enqueue(std::move(job));
    }

    // A block's address can be reused after pruning, so look finished jobs up by path.
    void drain() {
        std::vector<Job> done;
        {
            std::lock_guard guard(mutex);
            done.swap(finished);
        }
        if (done.empty()) return;
        std::vector<fs::path> failed;
        std::unordered_map<Node*, bool> alive;
        std::vector<Node*> stack{&root};
        while (!stack.empty()) {
            Node* n = stack.back();
            stack.pop_back();
            alive[n] = true;
            for (auto& c : n->children) stack.push_back(c.get());
        }
        for (auto& job : done) {
            if (!alive.contains(job.node) || job.node->key != job.head.key) continue;
            // The block may have been dropped and queued again since.
            if (job.part < parts && job.node->part[job.part].write != job.write) continue;
            if (job.part < parts && job.ok) job.node->part[job.part].pending.reset();
            if (!job.ok) failed.push_back(job.path);
        }
        if (failed.empty()) return;
        std::fprintf(stderr, "glimmer kv: cannot write %zu files, keeping checkpoints in RAM only\n", failed.size());
        disk_failed = true;
        // Nothing incomplete may stay visible to the next start.
        for (Node* at : checkpoints()) {
            bool broken = std::find(failed.begin(), failed.end(), file(at->key, parts)) != failed.end();
            each(at, [&](Node& n, int p) {
                broken = broken || std::find(failed.begin(), failed.end(), file(n.key, p)) != failed.end();
                return !broken;
            });
            if (broken) {
                release(at, Disk);
                prune(at);
            }
        }
    }
    bool disk_failed = false;

    Bytes read(uint64_t key, int part) const {
        auto f = files::open_file(file(key, part), files::Mode::Read);
        std::vector<uint8_t> head(header_bytes);
        if (!f || !files::read_all(f.get(), head.data(), head.size())) return {};
        Header h;
        std::memcpy(&h, head.data(), sizeof h);
        if (h.magic != file_magic || h.check != header_check(h) || h.identity != identity || h.key != key ||
            h.part != uint32_t(part) || h.bytes != shape.bytes[part]) return {};
        auto data = std::make_shared<Data>(size_t(h.bytes));
        if (!files::read_all(f.get(), data->p.get(), data->size) || digest(data->p.get(), data->size) != h.data_check)
            return {};
        return data;
    }

    bool drop_foreign() {
        if (foreign.empty()) return false;
        std::error_code ec;
        fs::remove(foreign.back().path, ec);
        used[Disk] -= foreign.back().size;
        foreign.pop_back();
        return true;
    }

    // Queue a checkpoint and whatever it needs that is not on disk yet. The checkpoint's own
    // file goes last, so a restart never sees one without its data.
    void persist(Node* at, const std::unordered_map<const Stored*, Bytes>* fresh = nullptr) {
        if (disk_failed || at->checkpoint->in[Disk]) return;
        {
            std::lock_guard guard(mutex);
            if (queued > queue_limit / 2) return;   // the disk cannot keep up: skip rather than wait
        }
        hold(at, Disk);
        size_t incoming = 0;
        bool complete = true;
        each(at, [&](Node& n, int p) {
            const auto& s = n.part[p];
            if (!s.on_disk) {
                incoming += header_bytes + shape.bytes[p];
                complete = complete && (s.ram || (fresh && fresh->contains(&s)));
            }
            return true;
        });
        if (!complete || !make_room(Disk, incoming, at)) {
            release(at, Disk);
            return;
        }
        for (auto [n, p] : ordered(at)) {
            auto& s = n->part[p];
            if (s.on_disk) continue;
            s.pending = s.ram ? s.ram : fresh->at(&s);
            s.on_disk = true;
            used[Disk] += header_bytes + shape.bytes[p];
            write_file(*n, p, s.pending);
        }
        write_file(*at, parts, {});
    }

    void scan() {
        struct Found {
            Header head;
            bool have[parts + 1] = {};
            fs::file_time_type time{};
        };
        std::unordered_map<uint64_t, Found> found;
        const auto oldest = fs::file_time_type::clock::now() - lifetime;
        std::error_code ec;
        std::vector<fs::path> mine;
        for (const auto& item : fs::directory_iterator(dir)) {
            std::string name;
            try { name = item.path().filename().string(); } catch (const std::exception&) { continue; }
            if (!name.starts_with(file_prefix)) continue;
            if (name.ends_with(pending_suffix)) {
                fs::remove(item.path(), ec);
                continue;
            }
            const auto size = fs::file_size(item.path(), ec);
            if (ec) continue;
            const auto time = fs::last_write_time(item.path(), ec);
            if (ec) continue;
            char id[24];
            std::snprintf(id, sizeof id, "%016llx-", (unsigned long long)identity);
            if (!std::string_view(name).substr(file_prefix.size()).starts_with(id)) {
                if (time < oldest) fs::remove(item.path(), ec);
                else {
                    foreign.push_back({item.path(), size_t(size), time});
                    used[Disk] += size_t(size);
                }
                continue;
            }
            mine.push_back(item.path());
            std::vector<uint8_t> raw(header_bytes);
            auto f = files::open_file(item.path(), files::Mode::Read);
            Header h;
            if (!f || !files::read_all(f.get(), raw.data(), raw.size())) continue;
            std::memcpy(&h, raw.data(), sizeof h);
            if (h.magic != file_magic || h.check != header_check(h) || h.identity != identity || h.part > parts ||
                item.path() != file(h.key, int(h.part)) || size != header_bytes + h.bytes ||
                h.bytes != (h.part < parts ? shape.bytes[h.part] : 0) || h.kind > uint32_t(Kind::Fork) ||
                h.key != digest(h.ids.data(), sizeof h.ids, h.parent)) continue;
            auto& entry = found[h.key];
            const auto kind = entry.head.kind;
            entry.head = h;
            if (h.part != parts) entry.head.kind = kind;
            else entry.time = time;
            entry.have[h.part] = true;
        }
        std::sort(foreign.begin(), foreign.end(), [](const Foreign& a, const Foreign& b) { return a.time > b.time; });

        std::vector<const Found*> saved;
        for (const auto& [key, f] : found)
            if (f.have[parts] && f.time >= oldest) saved.push_back(&f);
        std::sort(saved.begin(), saved.end(), [](const Found* a, const Found* b) { return a->time < b->time; });
        for (const Found* f : saved) {
            std::vector<const Found*> chain{f};
            while (chain.back()->head.index && chain.size() <= f->head.index) {
                auto it = found.find(chain.back()->head.parent);
                if (it == found.end() || it->second.head.index + 1 != chain.back()->head.index) break;
                chain.push_back(&it->second);
            }
            const int count = int(f->head.index) + 1;
            bool complete = chain.size() == size_t(count) && chain.back()->head.parent == root.key;
            for (const Found* n : chain)
                for (int p = 0; p < parts; ++p)
                    if (needs(count, p, int(n->head.index)) && !n->have[p]) complete = false;
            if (!complete) continue;
            std::reverse(chain.begin(), chain.end());
            Node* at = &root;
            for (const Found* n : chain) at = extend(at, n->head.ids.data());
            at->checkpoint = std::make_unique<Checkpoint>();
            at->checkpoint->kind = Kind(f->head.kind);
            at->checkpoint->used = ++clock;
            hold(at, Disk);
            each(at, [&](Node& n, int p) {
                if (!n.part[p].on_disk) used[Disk] += header_bytes + shape.bytes[p];
                n.part[p].on_disk = true;
                return true;
            });
        }
        // Everything no complete checkpoint uses.
        std::unordered_map<std::string, bool> keep;
        for (Node* at : checkpoints()) {
            keep[file(at->key, parts).string()] = true;
            each(at, [&](Node& n, int p) { return keep.emplace(file(n.key, p).string(), true), true; });
        }
        for (const auto& path : mine)
            if (!keep.contains(path.string())) fs::remove(path, ec);
    }

    void open(const std::vector<std::string>& models, const std::string& layout, int context) {
        const char* path = std::getenv("TINTERO_PREFIX_PERSIST_DIR");
        if (!path || !*path) return;
        try {
            dir = fs::path(path);
            const size_t mib = files::setting("TINTERO_PREFIX_PERSIST_MIB", 8192);
            const size_t tokens = files::setting("TINTERO_PREFIX_PERSIST_STEP", 16384);
            if (mib > SIZE_MAX >> 20) throw std::runtime_error("TINTERO_PREFIX_PERSIST_MIB is too large");
            files::check_directory(dir);
            if (!lock.take(dir)) throw std::runtime_error("another engine is using the directory");
            std::string config = "checkpoints-v1/" + layout + "/" + std::to_string(context);
            for (size_t n : shape.bytes) config += "/" + std::to_string(n);
            config += "/" + std::to_string(shape.local) + "/" + std::to_string(shape.recent);
            identity = files::fingerprint(models, config);
            limit[Disk] = mib << 20;
            step = int(std::min<size_t>(tokens, std::numeric_limits<int>::max()));
            scan();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "glimmer kv: no disk tier: %s\n", e.what());
            used[Disk] = 0;
            root.children.clear();
            foreign.clear();
            return;
        }
        disk = true;
        writer = std::thread([this] { work(); });
        make_room(Disk, 0, nullptr);
        const auto u = usage();
        std::fprintf(stderr, "glimmer kv: disk tier with %zu checkpoints, %.2f of %.2f GiB\n", u.checkpoints,
                     double(u.disk) / (1 << 30), double(limit[Disk]) / (1 << 30));
    }

    void wait() {
        if (!disk) return;
        {
            std::unique_lock guard(mutex);
            idle.wait(guard, [&] { return !running; });
        }
        drain();
    }

    ~Impl() {
        if (!writer.joinable()) return;
        // What only RAM holds would cost a long read after a restart.
        // Making room for one can drop others, so list them again each time.
        if (limit[Ram]) {
            std::vector<uint64_t> tried;
            for (bool more = true; more;) {
                more = false;
                for (Node* at : checkpoints()) {
                    if (!last(at) || at->checkpoint->in[Disk] || gap(at, true) < worthwhile ||
                        std::find(tried.begin(), tried.end(), at->key) != tried.end()) continue;
                    tried.push_back(at->key);
                    {
                        std::unique_lock guard(mutex);
                        idle.wait(guard, [&] { return queued <= queue_limit / 2; });
                    }
                    persist(at);
                    more = true;
                    break;
                }
            }
        }
        {
            std::lock_guard guard(mutex);
            stop = true;
        }
        wake.notify_all();
        writer.join();
    }
#else
    void remove_file(Node&, int) {}
    void drain() {}
    void wait() {}
    bool drop_foreign() { return false; }
    void persist(Node*, const std::unordered_map<const Stored*, Bytes>* = nullptr) {}
    Bytes read(uint64_t, int) const { return {}; }
    void open(const std::vector<std::string>&, const std::string&, int) {}
#endif

    // --- Operations -------------------------------------------------------------------------

    static uint64_t mix(const int* ids, uint64_t parent) {
#if defined(_WIN32) || defined(__linux__)
        return digest(ids, block * sizeof(int), parent);
#else
        (void)ids;
        return parent;
#endif
    }

    Node* extend(Node* at, const int* tokens) {
        if (Node* c = at->child(tokens)) return c;
        auto n = std::make_unique<Node>();
        n->parent = at;
        n->index = at->index + 1;
        std::copy_n(tokens, block, n->ids.begin());
        n->key = mix(tokens, at->key);
        at->children.push_back(std::move(n));
        return at->children.back().get();
    }

    Node* locate(std::span<const int> prompt, int count) const {
        Node* at = const_cast<Node*>(&root);
        for (int i = 0; at && i < count; ++i) at = at->child(prompt.data() + size_t(i) * block);
        return at;
    }

    Usage usage() const {
        Usage u{used[Ram], used[Disk], 0, 0};
        std::vector<const Node*> stack{&root};
        while (!stack.empty()) {
            const Node* n = stack.back();
            stack.pop_back();
            u.blocks += n->index >= 0;
            u.checkpoints += bool(n->checkpoint);
            for (const auto& c : n->children) stack.push_back(c.get());
        }
        return u;
    }

    bool restore(Node* at, int live, const Upload& upload) {
        const struct Pin {
            const Node*& slot;
            Pin(const Node*& s, const Node* at) : slot(s) { slot = at; }
            ~Pin() { slot = nullptr; }
        } pin(restoring, at);
        const auto start = std::chrono::steady_clock::now();
        touch(at);
        const auto list = ordered(at);
        auto skip = [&](const Node* n, int p) { return p == Global && n->index < live / block; };
        // Bring it back to RAM if all of it passes through here and fits.
        size_t missing = 0;
        bool whole = limit[Ram] && !at->checkpoint->in[Ram];
        for (auto [n, p] : list) {
            if (n->part[p].ram) continue;
            missing += shape.bytes[p];
            if (skip(n, p)) whole = false;
        }
        if (whole) {
            hold(at, Ram);
            if (!make_room(Ram, missing, at)) {
                release(at, Ram);
                whole = false;
            }
        }
        std::deque<std::pair<size_t, std::future<Bytes>>> ahead;
        size_t next = 0, from_disk = 0;
        const Node* bad = nullptr;
        for (size_t i = 0; i < list.size() && !bad; ++i) {
            for (; next < list.size() && ahead.size() < size_t(read_ahead); ++next) {
                auto [n, p] = list[next];
                const auto& s = n->part[p];
                if (skip(n, p) || s.ram || s.pending) continue;
                ahead.emplace_back(next, std::async(std::launch::async, [this, key = n->key, part = p] { return read(key, part); }));
            }
            auto [n, p] = list[i];
            if (skip(n, p)) continue;
            auto& s = n->part[p];
            Bytes data = s.ram ? s.ram : s.pending;
            if (!ahead.empty() && ahead.front().first == i) {
                data = ahead.front().second.get();
                ahead.pop_front();
                if (data) from_disk += data->size;
            }
            if (!data) {
                bad = n;
                break;
            }
            upload(Part(p), n->index, data->p.get());
            if (whole && !s.ram) {
                s.ram = data;
                used[Ram] += data->size;
            }
        }
        ahead.clear();
        if (bad) {
            std::fprintf(stderr, "glimmer kv: unreadable block, reading that part of the prompt again\n");
            // Every checkpoint past the damage is lost on disk. Those complete in RAM remain.
            for (Node* c : checkpoints()) {
                bool uses = false;
                each(c, [&](Node& n, int) { return !(uses = &n == bad); });
                if (!uses) continue;
                if (c == at && whole) release(c, Ram);
                release(c, Disk);
                prune(c);
            }
            return false;
        }
#if defined(_WIN32) || defined(__linux__)
        if (at->checkpoint->in[Disk]) {
            std::error_code ec;
            fs::last_write_time(file(at->key, parts), fs::file_time_type::clock::now(), ec);
        }
#endif
        if (from_disk)
            std::fprintf(stderr, "glimmer kv: restored_tokens=%d disk_bytes=%zu ms=%.1f\n", (at->index + 1) * block,
                         from_disk, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        return true;
    }

    void save(std::span<const int> prompt, int length, Kind kind, const Capture& capture) {
        drain();
        const int count = length / block;
        if (length % block || !count || size_t(length) > prompt.size()) return;
        Node* at = &root;
        for (int i = 0; i < count; ++i) at = extend(at, prompt.data() + size_t(i) * block);
        if (!at->checkpoint) at->checkpoint = std::make_unique<Checkpoint>(Checkpoint{kind});
        if (kind == Kind::Fork) at->checkpoint->kind = kind;
        // Age in requests. A long prompt with many checkpoints must not make the others look old.
        if (kind == Kind::End) ++clock;
        touch(at);
        const bool wanted = disk && !disk_broken() && !at->checkpoint->in[Disk] &&
                            gap(at, true) >= (kind == Kind::Fork ? std::min(step, worthwhile) : step);

        bool ram = at->checkpoint->in[Ram];
        if (!ram && limit[Ram]) {
            hold(at, Ram);
            size_t missing = 0;
            each(at, [&](Node& n, int p) { return missing += n.part[p].ram ? 0 : shape.bytes[p], true; });
            ram = make_room(Ram, missing, at);
            if (!ram) release(at, Ram);
        }
        std::unordered_map<const Stored*, Bytes> fresh;
        try {
            std::vector<Piece> pieces;
            if (ram || wanted) {
                for (auto [n, p] : ordered(at)) {
                    auto& s = n->part[p];
                    if (s.ram || (!ram && s.on_disk)) continue;
                    auto data = std::make_shared<Data>(shape.bytes[p]);
                    pieces.push_back({Part(p), n->index, data->p.get()});
                    fresh.emplace(&s, std::move(data));
                }
            }
            if (!pieces.empty()) capture(pieces);
        } catch (const std::bad_alloc&) {
            // A missed checkpoint only costs a future read.
            if (ram) release(at, Ram);
            prune(at);
            return;
        }
        if (ram) {
            for (auto [n, p] : ordered(at)) {
                auto& s = n->part[p];
                if (s.ram) continue;
                s.ram = fresh.at(&s);
                used[Ram] += shape.bytes[p];
            }
        }
        if (wanted) persist(at, &fresh);
        prune(at);
    }

    bool disk_broken() const {
#if defined(_WIN32) || defined(__linux__)
        return disk_failed;
#else
        return true;
#endif
    }
};

CheckpointStore::CheckpointStore(const Shape& shape, const Options& options)
    : impl(std::make_unique<Impl>(shape, options)) {
    if (options.interval < 0 || options.interval % block || shape.local < 0 || shape.recent < 0)
        throw std::runtime_error("checkpoint intervals must be whole blocks");
}
CheckpointStore::~CheckpointStore() = default;

bool CheckpointStore::open_disk(const std::vector<std::string>& models, const std::string& layout, int context) {
    impl->open(models, layout, context);
    return impl->disk;
}

CheckpointStore::Match CheckpointStore::find(std::span<const int> prompt) const {
    Match match;
    const Node* at = &impl->root;
    for (int next = block; next <= end(prompt.size()); next += block) {
        at = at->child(prompt.data() + next - block);
        if (!at) break;
        match.shared = next;
        if (at->checkpoint) {
            match.length = next;
            match.ram = at->checkpoint->in[Ram];
        }
    }
    return match;
}

bool CheckpointStore::restore(std::span<const int> prompt, int length, int live, const Upload& upload) {
    // A failed write can drop the checkpoint, so collect results before looking for it.
    impl->drain();
    Node* at = impl->locate(prompt, length / block);
    if (!at || !at->checkpoint) return false;
    return impl->restore(at, live, upload);
}

std::vector<int> CheckpointStore::plan(std::span<const int> prompt, int from, int shared) const {
    const int last = end(prompt.size()), interval = impl->options.interval;
    std::vector<int> at;
    // Close to the end the final checkpoint already covers an edit.
    if (interval)
        for (int64_t p = int64_t(from / interval + 1) * interval; p + interval / 4 <= last; p += interval) at.push_back(int(p));
    if (shared - from >= worthwhile && shared < last && !std::binary_search(at.begin(), at.end(), shared))
        at.insert(std::upper_bound(at.begin(), at.end(), shared), shared);
    return at;
}

void CheckpointStore::save(std::span<const int> prompt, int length, Kind kind, const Capture& capture) {
    impl->save(prompt, length, kind, capture);
}
void CheckpointStore::flush() { impl->wait(); }
CheckpointStore::Usage CheckpointStore::usage() const { return impl->usage(); }

} // namespace glimmer
