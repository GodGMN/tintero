#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <istream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace ik2_metal {

template <typename Engine>
void serve(Engine& engine, std::istream& input) {
    struct Command {
        std::string line;
        std::shared_ptr<std::atomic_bool> stop;
    };
    std::deque<Command> pending;
    std::shared_ptr<std::atomic_bool> active_stop;
    std::mutex mutex;
    std::condition_variable changed;
    bool closed = false;
    engine.ready();
    std::thread reader([&] {
        std::shared_ptr<std::atomic_bool> last_stop;
        std::string line;
        while (std::getline(input, line) && line != "QUIT") {
            if (line == "STOP") {
                if (last_stop) last_stop->store(true);
            } else if (!line.empty() && line != "WRAP") {
                // STOP belongs to the preceding request even if it arrived before inference started.
                last_stop = std::make_shared<std::atomic_bool>(false);
                std::lock_guard lock(mutex);
                pending.push_back({std::move(line), last_stop});
                changed.notify_one();
            }
        }
        std::lock_guard lock(mutex);
        closed = true;
        pending.clear();
        if (active_stop) active_stop->store(true);
        changed.notify_one();
    });
    std::unique_lock lock(mutex);
    for (;;) {
        changed.wait(lock, [&] { return closed || !pending.empty(); });
        if (closed) break;
        auto command = std::move(pending.front());
        pending.pop_front();
        active_stop = command.stop;
        lock.unlock();
        engine.respond(command.line, *command.stop);
        lock.lock();
        active_stop.reset();
    }
    lock.unlock();
    reader.join();
}

}  // namespace ik2_metal
