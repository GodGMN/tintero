// Optional calibration tool, built separately with hipcc -std=c++17 -O2.
// No engine, model or peer access. Time a complete, verified host transfer.
#include <hip/hip_runtime.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

static void check(hipError_t code) {
    if (code != hipSuccess) throw std::runtime_error(hipGetErrorString(code));
}

static constexpr size_t bytes = 64u << 20;
static constexpr int samples = 12;

static void check_runtime() {
    std::ifstream maps("/proc/self/maps");
    bool found = false;
    for (std::string line; std::getline(maps, line);) {
        if (line.find("/libamdhip64.so") == std::string::npos) continue;
        if (!std::filesystem::equivalent(line.substr(line.find('/')), "/opt/rocm/lib/libamdhip64.so"))
            throw std::runtime_error("unexpected HIP runtime");
        found = true;
    }
    if (!found) throw std::runtime_error("no HIP runtime");
}

// Upstream links can leave a low-power state as soon as the first DMA starts.
// Read the actual route while the device is active, outside the transfer timer.
static std::string path_state(const char* pci) {
    namespace fs = std::filesystem;
    auto node = fs::canonical(fs::path("/sys/bus/pci/devices") / pci);
    std::ostringstream result;
    for (int i = 0; fs::exists(node / "vendor"); node = node.parent_path(), ++i) {
        double rate;
        int width;
        if (!(std::ifstream(node / "current_link_speed") >> rate) ||
            !(std::ifstream(node / "current_link_width") >> width))
            throw std::runtime_error("unavailable link");
        if (i) result << ',';
        result << "[\"" << node.filename().string() << "\"," << int(rate * 1000) << ',' << width << ']';
    }
    return result.str();
}

static void print_times(const char* label, const std::array<long long, samples>& times) {
    std::printf(",\"%s\":[", label);
    for (int i = 0; i < samples; ++i) std::printf("%s%lld", i ? "," : "", times[i]);
    std::printf("]");
}

int main(int argc, char** argv) try {
    if (argc != 2 || std::strcmp(argv[1], "--measure")) {
        std::fprintf(stderr, "usage: memory_link --measure (one visible, idle HIP GPU)\n");
        return 2;
    }
    int count, runtime;
    check(hipGetDeviceCount(&count));
    if (count != 1) throw std::runtime_error("make just one GPU visible");
    check(hipSetDevice(0));
    check_runtime();
    check(hipRuntimeGetVersion(&runtime));
    char address[64]{};
    check(hipDeviceGetPCIBusId(address, sizeof(address), 0));
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    hipStream_t stream{};
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    unsigned char *src, *dst, *device;
    check(hipHostMalloc(&src, bytes));
    check(hipHostMalloc(&dst, bytes));
    check(hipMalloc(&device, bytes));
    for (size_t i = 0; i < bytes; ++i) src[i] = (i + i / 127) % 251;
    using Clock = std::chrono::steady_clock;
    auto copy = [&](bool upload) {
        auto begin = Clock::now();
        check(hipMemcpyAsync(upload ? device : dst, upload ? src : device, bytes,
                             upload ? hipMemcpyHostToDevice : hipMemcpyDeviceToHost, stream));
        check(hipStreamSynchronize(stream));
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
    };
    std::array<long long, samples> up{}, down{};
    std::string active;
    for (int i = -1; i < samples; ++i) {
        src[0] = i + 1;
        src[bytes - 1] = 254 - src[0];
        std::memset(dst, 255, bytes);
        const auto sent = copy(true);
        const auto received = copy(false);
        if (std::memcmp(src, dst, bytes)) throw std::runtime_error("transfer mismatch");
        // Keep a separate, untimed burst outstanding for the entire sysfs
        // walk. A bridge can already be idle after a stream synchronization.
        for (int j = 0; j < 3; ++j) {
            check(hipMemcpyAsync(device, src, bytes, hipMemcpyHostToDevice, stream));
            check(hipMemcpyAsync(dst, device, bytes, hipMemcpyDeviceToHost, stream));
        }
        if (hipStreamQuery(stream) != hipErrorNotReady) throw std::runtime_error("idle before link sample");
        const auto state = path_state(address);
        if (hipStreamQuery(stream) != hipErrorNotReady) throw std::runtime_error("idle during link sample");
        check(hipStreamSynchronize(stream));
        if (i == 0) active = state;
        if (i > 0 && active != state) throw std::runtime_error("unstable PCIe link");
        if (std::memcmp(src, dst, bytes)) throw std::runtime_error("transfer mismatch");
        if (i < 0) continue;
        up[i] = sent;
        down[i] = received;
    }
    check(hipFree(device));
    check(hipHostFree(dst));
    check(hipHostFree(src));
    check(hipStreamDestroy(stream));
    std::printf("{\"version\":2,\"pci\":\"%s\",\"arch\":\"%s\",\"runtime\":%d,\"bytes\":%zu",
                address, prop.gcnArchName, runtime, bytes);
    print_times("h2d_ns", up);
    print_times("d2h_ns", down);
    std::printf(",\"active\":[%s]}\n", active.c_str());
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "memory probe failed: %s\n", e.what());
    return 1;
}
