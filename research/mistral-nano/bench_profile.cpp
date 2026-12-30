// Same resident J configuration as bench_iq. No calibration under rocprofv3.
#include "nemochonk/engine.hpp"

#include <hip/hip_runtime.h>
#include <rocprofiler-sdk-roctx/roctx.h>
#include <openssl/evp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace nemo {
bool study_k16 = false, study_quad = false;
int profile_mask = 0;
namespace iq_trial { void pin(); void unpin(); void begin(char); }
}

using Clock = std::chrono::steady_clock;
static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
static void sync_device() { require(hipDeviceSynchronize() == hipSuccess, "GPU sync"); }

template<class T>
std::string digest(const std::vector<T>& data) {
    unsigned char hash[32];
    unsigned int len = 0;
    require(EVP_Digest(data.data(), data.size()*sizeof(T), hash, &len, EVP_sha256(), nullptr) == 1
            && len == 32, "SHA256");
    std::ostringstream s;
    for (auto v : hash) s << std::hex << std::setfill('0') << std::setw(2) << int(v);
    return s.str();
}

struct Result {
    std::string logits, state, kv;
    std::vector<int> ids;
    double pp, tg;
    bool same(const Result& r) const {
        return logits == r.logits && state == r.state && kv == r.kv && ids == r.ids;
    }
};

static Result trial(nemo::Engine& model, std::span<const int> ids, int limit, int mask,
                    const std::string& tag) {
    model.reset();
    nemo::study_k16 = true;
    nemo::iq_trial::begin('J');
    nemo::profile_mask = mask;
    const auto before = model.traffic();
    Result r;
    std::vector<float> logits;
    auto rest = ids;
    sync_device();
    roctxRangePushA(("pp_"+tag).c_str());
    const auto start = Clock::now();
    while (!rest.empty()) {
        const size_t n = std::min(rest.size(), size_t(2048));
        logits = model.forward(rest.first(n), rest.size() == n);
        rest = rest.subspan(n);
    }
    sync_device();
    r.pp = std::chrono::duration<double>(Clock::now()-start).count();
    roctxRangePop();
    nemo::profile_mask = 0;
    nemo::study_k16 = false;
    nemo::iq_trial::begin('A');
    require(model.position() == int(ids.size()) && logits.size() == 262144 &&
            std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }), "logits");
    r.logits = digest(logits);
    {
        std::vector<uint8_t> state(model.state_bytes()), kv(ids.size()*model.row_bytes());
        model.read_state(state, false);
        model.read_rows(0, ids.size(), kv.data());
        r.state = digest(state);
        r.kv = digest(kv);
    }
    r.ids.push_back(int(std::max_element(logits.begin(), logits.end())-logits.begin()));
    sync_device();
    roctxRangePushA(("tg_"+tag).c_str());
    const auto begin = Clock::now();
    while (int(r.ids.size()) < limit && r.ids.back() != 2)
        r.ids.push_back(model.decode_greedy(r.ids.back()));
    sync_device();
    r.tg = std::chrono::duration<double>(Clock::now()-begin).count();
    roctxRangePop();
    const auto positions = ids.size()+r.ids.size()-1;
    require(model.position() == int(positions) && model.traffic().uploads == before.uploads &&
            model.traffic().lookups-before.lookups == 280*positions, "position or expert traffic");
    return r;
}

int main(int argc, char** argv) try {
    require(argc == 2 || argc == 3, "bench_profile MODEL [selected mask for replay]");
    int count = 0;
    hipDeviceProp_t info{};
    require(hipGetDeviceCount(&count) == hipSuccess && count == 1 &&
            hipGetDeviceProperties(&info, 0) == hipSuccess &&
            std::string_view(info.gcnArchName).starts_with("gfx1201"), "expected one gfx1201");
    nemo::Engine model(argv[1], 65536, {.batch=2048});
    require(model.cache_bytes() == 26222788608ULL, "nonresident DMix");
    nemo::iq_trial::pin();
    std::map<char, int> masks{{'J',0},{'C',1},{'T',2},{'R',4},{'U',8},{'W',16}};
    std::map<char, double> times;
    std::set<char> exclude;
    std::cout << std::setprecision(10)
              << "case,tokens,pass,arm,mask,pp_s,tg_s,logits,state,kv,match,stop,output\n";
    std::string name, order;
    int n = 0, limit = 0;
    while (std::cin >> name >> n >> limit >> order) {
        require(order.front() == 'J' && n > 0 && n <= 64000 && limit > 0 && limit <= 256, "fixture");
        std::vector<int> ids(n);
        for (auto& i : ids) require(bool(std::cin >> i) && i >= 0 && i < 262144, "token");
        if (order.find('B') != std::string::npos) {
            int chosen = 0;
            if (argc == 3) chosen = std::stoi(argv[2]);
            else {
                // Screen on both 8k prompts. Hold the 64k task out.
                for (std::string group : {"C","TR","UW"}) {
                    char best = 'J';
                    for (auto a : group)
                        if (!exclude.contains(a) && times.at(a) < times.at(best)) best = a;
                    if (times.at(best) < .995*times.at('J')) chosen |= masks.at(best);
                }
            }
            require(chosen >= 0 && chosen < 32 && (chosen&6) != 6 && (chosen&24) != 24, "mask");
            masks['B'] = chosen;
            std::cerr << "Combined mask " << chosen << std::endl;
        }
        Result ref;
        int pass = 0;
        for (char arm : order) {
            const int mask = masks.at(arm);
            const auto r = trial(model, ids, limit, mask, name+"_"+std::to_string(pass)+"_"+arm);
            if (!pass) ref = r;
            const bool match = r.same(ref);
            if (!match) exclude.insert(arm);
            if (name == "code" || name == "records") times[arm] += r.pp;
            std::cout << name << ',' << n << ',' << pass << ',' << arm << ',' << mask << ','
                      << r.pp << ',' << r.tg << ',' << r.logits << ',' << r.state << ',' << r.kv
                      << ',' << match << ',' << (r.ids.back()==2 ? "eos" : "limit") << ',';
            for (size_t j = 0; j < r.ids.size(); ++j) std::cout << (j ? " " : "") << r.ids[j];
            std::cout << std::endl;
            require(match || (arm != 'J' && arm != 'B'), "unstable baseline or combined result");
            ++pass;
        }
    }
    nemo::iq_trial::unpin();
    return std::cin.eof() ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
