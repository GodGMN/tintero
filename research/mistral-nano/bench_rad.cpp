// Single process, one resident GGUF. Records: n, output limit, order, n IDs.
// A/B/C/D: 512/1024/2048/4096. E/F: fused 512/4096. K/M/L: K16 512/2048/4096.
#include "nemochonk/engine.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace nemo { bool study_k16 = false, study_quad = false; }

#ifdef NANO_IQ_AB
namespace nemo::iq_trial { void begin(char); void finish(); }
#endif

using Clock = std::chrono::steady_clock;
static void check(hipError_t result) {
    if (result != hipSuccess) throw std::runtime_error(hipGetErrorString(result));
}

struct Reference {
    std::vector<uint8_t> state, kv;
    std::vector<float> logits;
    std::vector<int> output;
    explicit Reference(nemo::Engine& model, size_t n) :
        state(model.state_bytes()), kv(n * model.row_bytes()) {}
};

static void trial(nemo::Engine& model, std::span<const int> ids, int index, int limit,
                  int pass, char mode, Reference& ref) {
    const bool base = pass == 0;
#ifdef NANO_IQ_AB
    // T/U calibrate. A/C native. E/F exact IQ. I relaxed IQ. M dense K16. J both.
    nemo::iq_trial::begin(mode);
    const bool k16 = mode == 'M' || mode == 'J', quad = false;
    const int batch = mode == 'A' || mode == 'E' || mode == 'T' ? 512 : 2048;
    const bool strict = !k16 && mode != 'I';
#else
    const bool strict = mode == 'A';
    const bool k16 = mode == 'K' || mode == 'L' || mode == 'M';
    const bool quad = mode == 'E' || mode == 'F';
    const int batch = mode == 'A' || mode == 'E' || mode == 'K' ? 512 :
                      mode == 'B' ? 1024 : mode == 'C' || mode == 'M' ? 2048 : 4096;
#endif
    if (batch > model.batch_size()) throw std::runtime_error("batch exceeds reservation");
    nemo::study_k16 = k16;
    nemo::study_quad = quad;
    model.reset();
    const auto before = model.traffic();
    check(hipDeviceSynchronize());
    const auto start = Clock::now();
    auto rest = ids;
    std::vector<float> values;
    while (!rest.empty()) {
        const size_t n = std::min(rest.size(), size_t(batch));
        values = model.forward(rest.first(n), rest.size() == n);
        rest = rest.subspan(n);
    }
    check(hipDeviceSynchronize());
    const double pp = std::chrono::duration<double>(Clock::now()-start).count();
    if (model.position() != int(ids.size()) || values.size() != 262144 ||
        !std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("invalid position or logits");

    // Evaluate exact parity at the end of prefill, before continuing the sequence.
    if (base) ref.logits = values;
    double error = 0, norm = 0, worst = 0;
    for (size_t i = 0; i < values.size(); ++i) {
        const double a = ref.logits[i], diff = values[i] - a;
        error += diff*diff;
        norm += a*a;
        worst = std::max(worst, std::abs(diff));
    }
    const bool same = !std::memcmp(values.data(), ref.logits.data(), values.size()*sizeof(float));
    std::vector<uint8_t> state(ref.state.size());
    model.read_state(state, false);
    if (base) ref.state = state;
    bool kv_ok = true;
    constexpr size_t step = 512;
    std::vector<uint8_t> slice(step*model.row_bytes());
    for (size_t i = 0; i < ids.size(); i += step) {
        const size_t end = std::min(i+step, ids.size());
        auto* dst = ref.kv.data() + i*model.row_bytes();
        model.read_rows(i, end, base ? dst : slice.data());
        if (!base && std::memcmp(dst, slice.data(), (end-i)*model.row_bytes())) kv_ok = false;
    }
    nemo::study_k16 = nemo::study_quad = false;
#ifdef NANO_IQ_AB
    nemo::iq_trial::begin('A');
#endif
    std::vector<int> output{int(std::max_element(values.begin(), values.end())-values.begin())};
    const auto tg_start = Clock::now();
    while (int(output.size()) < limit && output.back() != 2)
        output.push_back(model.decode_greedy(output.back()));
    check(hipDeviceSynchronize());
    const double tg = std::chrono::duration<double>(Clock::now()-tg_start).count();
    if (base) ref.output = output;
    if (model.position() != int(ids.size()+output.size()-1) || model.traffic().uploads != before.uploads ||
        model.traffic().lookups-before.lookups != 280*(ids.size()+output.size()-1))
        throw std::runtime_error("position or expert traffic");
    const auto mismatch = std::mismatch(output.begin(), output.end(), ref.output.begin(), ref.output.end());
    std::cout << index << ',' << ids.size() << ',' << pass << ',' << mode << ',' << batch << ','
              << pp << ',' << tg << ',' << same << ',' << (state==ref.state) << ',' << kv_ok << ','
              << std::sqrt(error/norm) << ',' << worst << ',' << (output==ref.output) << ','
              << (mismatch.first-output.begin()) << ',' << (output.back()==2 ? "eos" : "limit") << ','
              << output.size() << ',';
    for (int id : output) std::cout << id << ' ';
    std::cout << std::endl;
    if (strict && (!same || state!=ref.state || !kv_ok || output!=ref.output))
        throw std::runtime_error("unstable control");
}

int main(int argc, char** argv) try {
    if (argc != 3) return 2;
    const int capacity = std::stoi(argv[2]);
    if (capacity!=512 && capacity!=1024 && capacity!=2048 && capacity!=4096) return 2;
    int count = 0;
    check(hipGetDeviceCount(&count));
    if (count != 1) return 2;
    hipDeviceProp_t info{};
    check(hipGetDeviceProperties(&info, 0));
    if (!std::string_view(info.gcnArchName).starts_with("gfx1201")) return 2;
    nemo::Engine model(argv[1], 65536, {.batch=capacity});
    if (model.cache_bytes() != 26222788608ULL) throw std::runtime_error("DMix must be fully resident");
    size_t free, total;
    check(hipMemGetInfo(&free, &total));
    std::cerr << "VRAM after load free=" << free << " total=" << total << std::endl;
    std::cout << std::setprecision(10)
              << "case,tokens,pass,arm,batch,pp_s,tg_s,logits,state,kv,rel_l2,max_abs,ids,common,stop,n_out,output\n";
    int index = 0;
    while (std::cin >> std::ws && !std::cin.eof()) {
        int n, limit;
        std::string order;
        if (!(std::cin >> n >> limit >> order) || n < 1 || limit < 1 || limit > 256 ||
            n > model.capacity()-limit) return 2;
#ifdef NANO_IQ_AB
        if (capacity!=2048 || (index==0 ? (n!=512 || order!="T") :
            index==1 ? (n!=2048 || order!="U") :
            ((order.front()!='A' && order.front()!='C') ||
             order.find_first_not_of("ACEFIMJ") != std::string::npos))) return 2;
#else
        if (order.front()!='A' ||
            order.find_first_not_of("ABCDEFKML") != std::string::npos) return 2;
#endif
        std::vector<int> ids(n);
        for (auto& token : ids)
            if (!(std::cin >> token) || token < 0 || token >= 262144) return 2;
        Reference ref(model, ids.size());
        int pass = 0;
        ++index;
        for (const char mode : order) trial(model, ids, index, limit, pass++, mode, ref);
    }
#ifdef NANO_IQ_AB
    if (index < 3) return 2;
    nemo::iq_trial::finish();
#endif
    return index && std::cin.eof() ? 0 : 2;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
