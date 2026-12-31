#pragma once

// Included after Engine. The GPU and all output belong to this thread.
// Read partial pipe writes without blocking an active decode on a long GEN.
#ifndef _WIN32
#include <cerrno>
#include <unistd.h>

namespace glimmer {

class Scheduler {
    using Clock = std::chrono::steady_clock;
    struct Slot {
        std::unique_ptr<Buffer<half>> target, draft;
        Engine::PromptCache saved;
        Engine::Decode state;
        std::vector<int> prompt, key;
        ImageRows images;
        Engine::Reuse reuse;
        bool cache = false;
        Clock::time_point begin, ready, idle;
    };
    Engine& engine;
    std::vector<Slot> slots;
    const int chunk;
    size_t cursor = 0;
    std::string input;

    // Slot zero uses the model's original allocation. Bind another slot
    // only for single-prompt work. Batched decode takes explicit addresses.
    struct Binding {
        Engine& engine;
        Slot& slot;
        void exchange() {
            if (slot.target) std::swap(engine.target.cache.p, slot.target->p);
            if (slot.draft) std::swap(engine.draft->cache.p, slot.draft->p);
            std::swap(engine.saved, slot.saved);
        }
        Binding(Engine& e, Slot& s) : engine(e), slot(s) { exchange(); }
        ~Binding() { exchange(); }
    };

    void finish(Slot& slot, bool cancel) {
        auto& s = slot.state;
        if (cancel && slot.cache && s.tokens.empty() && s.pos > slot.reuse.tokens) {
            Binding binding(engine, slot);
            engine.checkpoint(slot.key, s.pos, slot.reuse.tokens);
            engine.keep(slot.key, s.pos / prefill * prefill, engine.saved.earliest, Engine::Store::Kind::End);
        }
        const auto now = Clock::now();
        if (s.tokens.empty()) slot.ready = now;
        const double prompt_ms = std::chrono::duration<double, std::milli>(slot.ready - slot.begin).count();
        const double decode_ms = std::chrono::duration<double, std::milli>(now - slot.ready).count();
        const char* reason = cancel ? "cancel" : s.tokens.back() == eos || s.tokens.back() == eot ? "stop" : "length";
        std::cout << "DONE " << s.rid << ' ' << s.tokens.size() << ' ' << slot.prompt.size() << ' '
                  << prompt_ms << ' ' << decode_ms << ' ' << reason << ' ' << s.accepted << ' ' << s.offered
                  << ' ' << slot.reuse.tokens << " shared=" << s.shared_rounds << " tier=" << slot.reuse.tier << std::endl;
        slot.idle = now;
        s.rid = 0;
        if (!slot.images.spans.empty()) {
            // A cancelled prefill may still have a copy of these rows in flight.
            check(cudaStreamSynchronize(nullptr));
            slot.images = {};
        }
    }

    void admit(long long rid, int limit, std::vector<int> prompt, ImageRows images) {
        auto key = images.key(prompt);
        Slot* best = nullptr;
        std::pair<int, int> highest{-1, -1};
        for (auto& slot : slots) {
            if (slot.state.rid == rid) throw std::runtime_error("duplicate request id");
            if (slot.state.rid) continue;
            // An edited conversation cannot always resume from its slot, but its global KV can stay
            // there while the local windows come from an earlier checkpoint.
            const std::pair gain{slot.saved.gain(key, chunk),
                                 engine.store ? slot.saved.worth(slot.saved.common(key)) : 0};
            if (gain > highest || (gain == highest && slot.idle < best->idle)) {
                best = &slot;
                highest = gain;
            }
        }
        if (!best) {
            std::cout << "ERR " << rid << " no free Glimmer slot" << std::endl;
            return;
        }
        auto& slot = *best;
        slot.begin = Clock::now();
        Binding binding(engine, slot);
        slot.cache = Engine::reuse_enabled() && engine.saved.prepare(engine.target, engine.draft.get());
        slot.reuse = slot.cache ? engine.select_prompt(key, chunk) : Engine::Reuse{};
        if (engine.max_prefill && prompt.size() - slot.reuse.tokens > engine.max_prefill) {
            std::cout << "ERR " << rid << " Glimmer prefill limit exceeded" << std::endl;
            return;
        }
        slot.prompt = std::move(prompt);
        slot.key = std::move(key);
        slot.images = std::move(images);
        auto& s = slot.state;
        s = {};
        s.rid = rid;
        s.limit = limit;
        s.cache = engine.target.cache.p;
        s.draft_cache = engine.draft ? engine.draft->cache.p : nullptr;
        s.pos = slot.reuse.tokens;
        if (s.pos) engine.saved.transfer(engine.target, engine.draft.get(), true);
        if (s.pos == int(slot.prompt.size())) {
            check(cudaStreamSynchronize(nullptr));
            slot.ready = Clock::now();
            s.emit(engine.saved.first, true);
            if (s.done()) finish(slot, false);
        }
    }

    bool command(const std::string& line) {
        std::istringstream in(line);
        std::string op, field, path, csv;
        in >> op;
        if (op == "QUIT") return false;
        long long rid = 0;
        if (op == "STOP") {
            if (!(in >> rid) && !in.eof()) throw std::runtime_error("invalid STOP");
            for (auto& slot : slots)
                if (slot.state.rid && (!rid || slot.state.rid == rid)) finish(slot, true);
            return true;
        }
        int limit;
        if ((op != "GEN" && op != "GENI") || !(in >> limit)) throw std::runtime_error("expected GEN");
        bool valid = limit > 0 && limit < engine.capacity;
        bool mongrel_kv_requested = false;
        bool cache_salt_requested = false;
        while (in >> field) {
            if (field == "temperature=0") continue;
            if (field.starts_with("cache_salt=")) {
                if (field.size() > 11) cache_salt_requested = true;
                continue;
            }
            if (field.starts_with("mongrel_kv_")) {
                mongrel_kv_requested = true;
                continue;
            }
            if (field.starts_with("rid=")) {
                const char* end = field.data() + field.size();
                auto result = std::from_chars(field.data() + 4, end, rid);
                if (result.ec != std::errc{} || result.ptr != end) throw std::runtime_error("invalid rid");
            } else if (field.find('=') != std::string::npos || !csv.empty()) valid = false;
            else if (op == "GENI" && path.empty()) path = std::move(field);
            else csv = std::move(field);
        }
        if (rid <= 0) throw std::runtime_error("multi requires a positive rid");
        if (mongrel_kv_requested) {
            std::cout << "ERR " << rid << " mongrel_kv:unsupported_architecture: MongrelKV requires single-slot Glimmer mode"
                      << std::endl;
            return true;
        }
        if (cache_salt_requested) {
            std::cout << "ERR " << rid << " cache_salt requires single-slot Glimmer mode" << std::endl;
            return true;
        }
        std::vector<int> prompt;
        const char* p = csv.data();
        const char* end = p + csv.size();
        while (valid && p < end) {
            int id;
            auto next = std::from_chars(p, end, id);
            valid = next.ec == std::errc{} && id >= 0 && id < vocab && int(prompt.size()) < engine.capacity - limit;
            if (!valid) break;
            prompt.push_back(id);
            if (next.ptr == end) break;
            p = next.ptr + 1;
            valid = *next.ptr == ',' && p != end;
        }
        ImageRows images;
        if (!valid || prompt.empty()) std::cout << "ERR " << rid << " invalid Glimmer request" << std::endl;
        else if (op == "GENI" && !images.read(path, prompt))
            std::cout << "ERR " << rid << " invalid Glimmer image embeddings" << std::endl;
        else admit(rid, limit, std::move(prompt), std::move(images));
        return true;
    }

    bool receive(bool idle) {
        pollfd pipe{STDIN_FILENO, POLLIN, 0};
        while (true) {
            // Give the writer a millisecond to finish a partial GEN. Otherwise
            // each pipe buffer can cost another full prefill chunk.
            int status = poll(&pipe, 1, idle ? -1 : input.empty() ? 0 : 1);
            if (status < 0 && errno == EINTR) continue;
            if (status < 0) throw std::runtime_error("poll failed");
            if (!status) return true;
            char buf[65536];
            auto bytes = read(STDIN_FILENO, buf, sizeof(buf));
            if (bytes < 0 && errno == EINTR) continue;
            if (bytes <= 0) return false;
            input.append(buf, bytes);
            size_t start = 0;
            while (true) {
                size_t end = input.find('\n', start);
                if (end == std::string::npos) break;
                if (!command(input.substr(start, end - start))) return false;
                start = end + 1;
                idle = false;
            }
            input.erase(0, start);
            if (input.size() > size_t(engine.capacity) * 8 + 1024) throw std::runtime_error("oversized GEN");
        }
    }

    void prefill_one() {
        for (size_t i = 0; i < slots.size(); ++i) {
            auto& slot = slots[cursor];
            cursor = (cursor + 1) % slots.size();
            auto& s = slot.state;
            if (!s.rid || !s.tokens.empty()) continue;
            Binding binding(engine, slot);
            const int n = std::min(chunk, int(slot.prompt.size()) - s.pos);
            const bool last = s.pos + n == int(slot.prompt.size());
            check(cudaMemcpy(engine.ids.p, slot.prompt.data() + s.pos, n * sizeof(int), cudaMemcpyHostToDevice));
            engine.forward(engine.target, s.pos, n, last, nullptr, nullptr, &slot.images);
            engine.advance_kv(engine.target.cache.p, s.pos, n);
            if (engine.draft) engine.inject(s.pos, n);
            s.pos += n;
            if (slot.cache) engine.keep_stop(slot.key, s.pos, slot.reuse);
            if (last) {
                if (slot.cache) engine.checkpoint(slot.key, s.pos, slot.reuse.tokens);
                int first = engine.predict(1).front();
                if (slot.cache) engine.saved.first = first;
                slot.ready = Clock::now();
                s.emit(first, true);
                if (slot.cache) engine.keep_end(slot.key);
                if (s.done()) finish(slot, false);
            } else if ((s.pos - slot.reuse.tokens) % 1024 == 0) {
                check(cudaStreamSynchronize(nullptr));
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - slot.begin).count();
                std::cout << "PP " << s.rid << ' ' << s.pos << ' ' << slot.prompt.size()
                          << ' ' << ms << ' ' << 1000. * (s.pos - slot.reuse.tokens) / ms
                          << ' ' << slot.reuse.tokens << std::endl;
            }
            return;
        }
    }

public:
    Scheduler(Engine& e, size_t count)
        : engine(e), slots(count), chunk(e.rdna2 ? e.prefill_chunk : (e.tensor_cores ? prefill : batch)) {
        slots.front().saved = std::move(engine.saved);
        for (size_t i = 1; i < count; ++i) {
            slots[i].target = std::make_unique<Buffer<half>>(e.target.layout.cache_size);
            if (e.draft) slots[i].draft = std::make_unique<Buffer<half>>(e.draft->layout.cache_size);
        }
    }

    void run(int proposals) {
        std::cout << "READY " << engine.capacity << " stop multi=" << slots.size() << std::endl;
        int rounds = 0;
        while (true) {
            bool idle = std::none_of(slots.begin(), slots.end(), [](const Slot& s) { return s.state.rid; });
            if (!receive(idle)) return;
            // With both kinds of work ready, bound how long either can
            // monopolize the device. Poll cancellation before each pass.
            if (!rounds) prefill_one();
            Engine::Decode* active[Engine::max_slots];
            size_t count = 0;
            for (auto& slot : slots)
                if (slot.state.rid && !slot.state.tokens.empty()) active[count++] = &slot.state;
            if (count) engine.decode({active, count}, proposals);
            rounds = count ? (rounds + 1) % 4 : 0;
            for (auto& slot : slots)
                if (slot.state.rid && !slot.state.tokens.empty() && slot.state.done()) finish(slot, false);
        }
    }
};

} // namespace glimmer
#endif
