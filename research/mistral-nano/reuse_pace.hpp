// Host-only pacing. The outer ROCTx interval includes all inter-chunk
// pauses. Keep a second, synchronized, active-time measurement per chunk.
#pragma once
#include <cstdlib>
#include <fstream>
#include <thread>

struct Pace {
    const char* sensor = std::getenv("NANO_REUSE_SENSOR");
    std::ofstream out;
    void start() {
        if (!sensor) return;
        out.open("pace.csv");
        out << "tag,pos,n,start_mc,rest_s,active_s\n" << std::setprecision(12);
    }
    int cool() const {
        if (!sensor) return 0;
        using namespace std::chrono_literals;
        std::this_thread::sleep_for(600ms);
        for (int i=0; i<100; ++i) {
            int value;
            if (!(std::ifstream(sensor) >> value) || value < 1000)
                throw std::runtime_error("missing hotspot sensor");
            if (value <= 56000) return value;
            std::this_thread::sleep_for(100ms);
        }
        throw std::runtime_error("insufficient cooling");
    }
} pace;
