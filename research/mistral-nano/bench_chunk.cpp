// Isolated DMix prefill study, gfx1201. Read one or more "n id0 ... id(n-1)"
// records. Both arms share the same allocations, cache capacity and kernels.
#include "nemochonk/engine.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string_view>

static void check(hipError_t result) {
    if (result != hipSuccess) throw std::runtime_error(hipGetErrorString(result));
}

static void compare(nemo::Engine& engine, std::span<const int> ids, int index, int candidate) {
    std::vector<uint8_t> state(engine.state_bytes()), rows(ids.size()*engine.row_bytes());
    std::vector<float> logits;
    int pass = -2;
    for (int batch : {512, candidate, 512, candidate, candidate, 512}) {
        engine.reset();
        const auto before = engine.traffic();
        check(hipDeviceSynchronize());
        const auto start = std::chrono::steady_clock::now();
        auto rest = ids;
        std::vector<float> values;
        while (!rest.empty()) {
            const size_t n = std::min(rest.size(), size_t(batch));
            values = engine.forward(rest.first(n), rest.size() == n);
            rest = rest.subspan(n);
        }
        check(hipDeviceSynchronize());
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        if (engine.position() != int(ids.size()) || engine.traffic().uploads != before.uploads ||
            values.size() != 262144 || !std::all_of(values.begin(), values.end(),
                                                   [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("invalid position, expert traffic or logits");

        // All copies and checks lie outside the timed interval. Copy KV in
        // small slices so the candidate doesn't need another full host cache.
        constexpr size_t step = 512;
        if (pass == -2) {
            logits = values;
            engine.read_state(state, false);
        } else {
            if (std::memcmp(logits.data(), values.data(), values.size()*sizeof(float)))
                throw std::runtime_error("logit mismatch");
            std::vector<uint8_t> tmp(state.size());
            engine.read_state(tmp, false);
            if (tmp != state) throw std::runtime_error("recurrent state mismatch");
        }
        std::vector<uint8_t> slice(step*engine.row_bytes());
        for (size_t i = 0; i < ids.size(); i += step) {
            const size_t end = std::min(i+step, ids.size());
            auto* ref = rows.data() + i*engine.row_bytes();
            engine.read_rows(i, end, pass == -2 ? ref : slice.data());
            if (pass != -2 && std::memcmp(ref, slice.data(), (end-i)*engine.row_bytes()))
                throw std::runtime_error("KV mismatch");
        }
        const int first = int(std::max_element(values.begin(), values.end())-values.begin());
        std::cout << index << ',' << ids.size() << ',' << pass++ << ',' << batch << ','
                  << seconds << ',' << ids.size()/seconds << ',' << first << std::endl;
    }
}

int main(int argc, char** argv) try {
    if (argc != 3) return 2;
    const std::string_view choice = argv[2];
    if (choice != "1024" && choice != "2048" && choice != "4096") return 2;
    const int batch = std::stoi(argv[2]);
    int count = 0;
    check(hipGetDeviceCount(&count));
    if (count != 1) return 2;
    hipDeviceProp_t info{};
    check(hipGetDeviceProperties(&info, 0));
    if (!std::string_view(info.gcnArchName).starts_with("gfx1201")) return 2;
    nemo::Engine engine(argv[1], 65536, {.batch = batch});
    if (engine.cache_bytes() != 26222788608ULL) throw std::runtime_error("DMix must be fully resident");
    std::cout << "case,tokens,pass,batch,seconds,tok_s,first_id\n";
    int index = 0;
    while (std::cin >> std::ws && !std::cin.eof()) {
        int n;
        if (!(std::cin >> n) || n < 1 || n > engine.capacity()) return 2;
        std::vector<int> ids(n);
        for (int& token : ids)
            if (!(std::cin >> token) || token < 0 || token >= 262144) return 2;
        compare(engine, ids, ++index, batch);
    }
    return index && std::cin.eof() ? 0 : 2;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
