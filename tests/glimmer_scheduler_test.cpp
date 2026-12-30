// Runs the real slot scheduler over pipes with a stand-in engine. Its "KV"
// holds what was embedded at each position and the next token hashes the
// whole visible prefix, so reading another slot or picture changes the answer.
#include "../src/glimmer/prefix.hpp"

#include <charconv>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>

using half = int;
enum { cudaMemcpyHostToDevice };
int cudaMemcpy(void* to, const void* from, size_t bytes, int) { std::memcpy(to, from, bytes); return 0; }
int cudaStreamSynchronize(void*) { return 0; }

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

namespace glimmer {

void check(int) {}
template <class T> struct Buffer {
    T* p;
    explicit Buffer(size_t size, bool = false) : p(new T[size]()) {}
    Buffer(const Buffer&) = delete;
    ~Buffer() { delete[] p; }
};

int next_token(const int* seen, int n) {
    unsigned hash = 7;
    for (int i = 0; i < n; ++i) hash = hash * 31 + unsigned(seen[i]);
    return int(hash % 199999);
}

int embedded(const ImageRows* images, int pos, int id) {
    if (images)
        for (const auto& s : images->spans)
            if (pos >= s.pos && pos < s.pos + s.count)
                return int(images->data[s.offset + size_t(pos - s.pos) * width]) - 1000000;
    return id;
}

struct Engine {
    struct Model {
        struct { size_t cache_size; } layout;
        Buffer<half> cache;
        explicit Model(size_t n) : layout{n}, cache(n) {}
    };
    static constexpr int max_slots = 4;
    const int capacity = 8192;
    const bool tensor_cores = true;
    const bool rdna2 = false;
    const int prefill_chunk = rdna2 ? rdna2_prefill : prefill;
    size_t max_prefill = 0;
    Model target{8192};
    std::unique_ptr<Model> draft;
    Buffer<int> ids{prefill};
    int predicted = 0;

    struct PromptCache : PromptKey {
        bool prepare(Model&, Model*) { return true; }
        void transfer(Model&, Model*, bool) {}
    } saved;
    struct Store {
        enum class Kind { End };
    };
    const bool store = false;
    struct Reuse {
        int tokens = 0;
        const char* tier = "none";
    };
    struct Decode {
        half *cache = nullptr, *draft_cache = nullptr;
        int pos = 0, limit = 0, offered = 0, accepted = 0, shared_rounds = 0;
        long long rid = 0;
        std::vector<int> tokens;
        bool done() const { return int(tokens.size()) >= limit; }
        void emit(int id, bool) {
            tokens.push_back(id);
            std::cout << "T " << rid << ' ' << id << std::endl;
        }
    };

    static bool reuse_enabled() { return true; }
    Reuse select_prompt(const std::vector<int>& key, int chunk) {
        const int n = saved.match(key, chunk);
        return {n, n ? "gpu" : "none"};
    }
    void checkpoint(const std::vector<int>& key, int length, int reused) {
        saved.earliest = std::max(reused ? saved.earliest : 0, length - (window + prefill));
        saved.ids.assign(key.begin(), key.begin() + length);
        saved.first = -1;
    }
    void keep(const std::vector<int>&, int, int, Store::Kind) {}
    void keep_stop(const std::vector<int>&, int, const Reuse&) {}
    void keep_end(const std::vector<int>&) {}
    void advance_kv(half*, int, int) {}
    void inject(int, int) {}
    void forward(Model& model, int pos, int n, int last, const void*, half*, const ImageRows* images) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        for (int i = 0; i < n; ++i) model.cache.p[pos + i] = embedded(images, pos + i, ids.p[i]);
        if (last) predicted = next_token(model.cache.p, pos + n);
    }
    std::vector<int> predict(int) { return {predicted}; }
    void decode(std::span<Decode*> active, int) {
        for (auto* s : active) {
            s->cache[s->pos++] = s->tokens.back();
            s->shared_rounds += active.size() > 1;
            s->emit(next_token(s->cache, s->pos), true);
        }
    }
};

} // namespace glimmer

#include "../src/glimmer/scheduler.hpp"

using namespace glimmer;

struct Client {
    pid_t child = -1;
    FILE *in = nullptr, *out = nullptr;
    struct Reply {
        std::vector<int> tokens;
        std::string finish;
        int reused = 0;
    };
    std::map<int, Reply> open;

    explicit Client(int slots) {
        int request[2], reply[2];
        require(!pipe(request) && !pipe(reply), "pipe");
        child = fork();
        require(child >= 0, "fork");
        if (!child) {
            dup2(request[0], STDIN_FILENO);
            dup2(reply[1], STDOUT_FILENO);
            for (int fd : {request[0], request[1], reply[0], reply[1]}) close(fd);
            int status = 0;
            try {
                Engine engine;
                Scheduler(engine, slots).run(0);
            } catch (const std::exception& e) {
                std::cerr << "scheduler: " << e.what() << '\n';
                status = 1;
            }
            _exit(status);
        }
        close(request[0]);
        close(reply[1]);
        in = fdopen(request[1], "w");
        out = fdopen(reply[0], "r");
        require(line() == "READY 8192 stop multi=" + std::to_string(slots), "handshake");
    }
    ~Client() {
        if (in) fclose(in);
        if (out) fclose(out);
        if (child > 0) waitpid(child, nullptr, 0);
    }
    std::string line() {
        std::string text;
        for (int c; (c = fgetc(out)) != '\n';) {
            require(c != EOF, "the engine stopped");
            text += char(c);
        }
        return text;
    }
    void send(const std::string& text) {
        fprintf(in, "%s\n", text.c_str());
        fflush(in);
    }
    void gen(int rid, const std::vector<int>& ids, int limit, const std::string& image = "") {
        std::string text = (image.empty() ? "GEN " : "GENI ") + std::to_string(limit) + " temperature=0 rid=" +
                           std::to_string(rid) + (image.empty() ? " " : " " + image + " ");
        for (size_t i = 0; i < ids.size(); ++i) text += (i ? "," : "") + std::to_string(ids[i]);
        open[rid] = {};
        send(text);
    }
    void read_one() {
        std::istringstream fields(line());
        std::string op;
        int rid;
        fields >> op >> rid;
        auto& reply = open.at(rid);
        if (op == "T") {
            int id;
            fields >> id;
            reply.tokens.push_back(id);
        } else if (op == "ERR") {
            reply.finish = "error";
        } else if (op == "DONE") {
            std::string skip;
            for (int i = 0; i < 4; ++i) fields >> skip;
            fields >> reply.finish >> skip >> skip >> reply.reused;
        }
    }
    Reply wait(int rid) {
        while (open.at(rid).finish.empty()) read_one();
        return open.at(rid);
    }
    Reply ask(int rid, const std::vector<int>& ids, int limit, const std::string& image = "") {
        gen(rid, ids, limit, image);
        return wait(rid);
    }
    void quit() {
        send("QUIT");
        int status = 0;
        waitpid(child, &status, 0);
        child = -1;
        require(WIFEXITED(status) && !WEXITSTATUS(status), "the engine did not exit cleanly");
    }
};

std::vector<int> expect(const std::vector<int>& prompt, int limit, float picture = 0) {
    std::vector<int> seen = prompt, out;
    for (int& id : seen)
        if (id == ImageRows::patch) id = int(picture) - 1000000;
    while (int(out.size()) < limit) {
        out.push_back(next_token(seen.data(), int(seen.size())));
        seen.push_back(out.back());
    }
    return out;
}

struct Picture {
    std::string path;
    Picture(int count, float value)
        : path((std::filesystem::temp_directory_path() /
                ("glimmer-scheduler-" + std::to_string(getpid()) + "-" + std::to_string(int(value)))).string()) {
        std::ofstream file(path, std::ios::binary);
        const int32_t h[5] = {0x31455653, count, count, 1, width};
        const std::vector<float> rows(size_t(count) * width, value);
        file.write(reinterpret_cast<const char*>(h), sizeof(h));
        file.write(reinterpret_cast<const char*>(rows.data()), rows.size() * sizeof(float));
    }
    ~Picture() { std::remove(path.c_str()); }
};

std::vector<int> tokens(int n, int seed) {
    std::vector<int> ids(n);
    for (int i = 0; i < n; ++i) ids[i] = (seed * 7919 + i * 31) % 200000;
    return ids;
}

void test_images() {
    constexpr int count = 150;
    auto prompt = tokens(200, 1);
    prompt.insert(prompt.end(), count, ImageRows::patch);
    const auto tail = tokens(90, 2);
    prompt.insert(prompt.end(), tail.begin(), tail.end());
    const auto text = tokens(700, 3);
    const Picture a(count, 11), b(count, 22);
    Client engine(2);

    // Different pictures of the same size at the same time.
    engine.gen(1, prompt, 20, a.path);
    engine.gen(2, prompt, 20, b.path);
    require(engine.wait(1).tokens == expect(prompt, 20, 11), "first concurrent picture");
    require(engine.wait(2).tokens == expect(prompt, 20, 22), "second concurrent picture");
    // Each repeat goes back to its own slot, in either order.
    for (int rid : {3, 4, 5, 6}) {
        const bool first = rid % 3 == 0;
        const auto reply = engine.ask(rid, prompt, 20, first ? a.path : b.path);
        require(reply.tokens == expect(prompt, 20, first ? 11 : 22), "repeated picture");
        require(reply.reused == int(prompt.size()), "a repeated picture was read again");
    }
    // A bad picture only fails its own request.
    engine.gen(7, text, 30);
    require(engine.ask(8, prompt, 5, "/nonexistent.sve").finish == "error", "missing image rows");
    require(engine.ask(9, text, 5, a.path).finish == "error", "image rows without patches");
    require(engine.wait(7).tokens == expect(text, 30), "text next to a rejected picture");
    // Text and pictures side by side, then a cancelled image prefill.
    auto longer = prompt;
    const auto more = tokens(5000, 4);
    longer.insert(longer.end(), more.begin(), more.end());
    engine.gen(10, longer, 5, b.path);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    engine.gen(11, text, 30);
    engine.send("STOP 10");
    require(engine.wait(11).tokens == expect(text, 30), "text next to a picture");
    require(engine.wait(10).finish == "cancel", "image prefill was not cancelled");
    const auto reply = engine.ask(12, longer, 5, b.path);
    require(reply.reused > 0 && reply.tokens == expect(longer, 5, 22), "resumed image prefill");
    engine.quit();
}

// Two short conversations share a system prompt. The second must take the
// empty slot instead of replacing the first.
void test_shared_start() {
    const auto system = tokens(300, 5);
    auto a = system, b = system;
    const auto first = tokens(1500, 6), second = tokens(1500, 7);
    a.insert(a.end(), first.begin(), first.end());
    b.insert(b.end(), second.begin(), second.end());
    Client engine(2);
    engine.ask(1, a, 3);
    engine.ask(2, b, 3);
    for (int rid : {3, 4, 5, 6}) {
        const auto& prompt = rid % 2 ? a : b;
        const auto reply = engine.ask(rid, prompt, 3);
        require(reply.tokens == expect(prompt, 3), "shared start changed the answer");
        require(reply.reused == int(prompt.size()), "conversations with a shared start evicted each other");
    }
    // An edit near the end stays in its slot. A third conversation takes the
    // least recently used slot, and the other one survives.
    a[1700] += 1;
    require(engine.ask(7, a, 3).reused == 1664, "an edited prompt left its slot");
    engine.ask(8, b, 3);
    engine.ask(9, tokens(400, 8), 3);
    require(engine.ask(10, b, 3).reused == int(b.size()), "evicted the most recent conversation");
    engine.quit();
}

int main() try {
    test_images();
    test_shared_start();
    std::cout << "Glimmer slot scheduling passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
