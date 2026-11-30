#include "ik2_metal_dispatch.h"

#include <chrono>
#include <iostream>
#include <thread>

struct FakeEngine {
    void ready() const {
        std::cout << "READY 16 stop" << std::endl;
    }

    void respond(const std::string& line, const std::atomic_bool& stop) const {
        std::cout << "START " << line << std::endl;
        if (line == "GEN 8 1") {
            while (!stop.load()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        const bool cancelled = stop.load();
        if (!cancelled) std::cout << "T 3\n";
        std::cout << "DONE " << (cancelled ? "0 1 0 0 cancel" : "1 1 0 0 length") << " 0 0 0" << std::endl;
    }
};

int main() {
    FakeEngine engine;
    ik2_metal::serve(engine, std::cin);
}
