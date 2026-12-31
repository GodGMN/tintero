#pragma once

#include "model.hpp"
#include "mtp_overlap.hpp"

#include <cerrno>
#include <cstdlib>
#include <span>

#if defined(STRATA_USE_HIP) && defined(__linux__)
#include <filesystem>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#endif

namespace nemo {

// The draft runs separately on the same HIP device or on a SYCL device.
// One private full-duplex
// socket carries [position, count, depth], token IDs, FP32 states and
// one reply (-1 for KV-only, otherwise one ID per step). A negative depth
// requests a second reply containing a predicted anchor and its drafts.
// In serial HIP mode the worker may pad a short chain with trailing -1s.
class MtpClient {
#if defined(STRATA_USE_HIP) && defined(__linux__)
    int fd = -1;
    pid_t pid = -1;
    bool pending = false;

    void send_all(const void* data, size_t bytes) {
        auto p = static_cast<const char*>(data);
        while (bytes) {
            auto n = ::send(fd, p, bytes, MSG_NOSIGNAL);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) throw std::runtime_error("MTP worker disconnected");
            bytes -= n;
            p += n;
        }
    }

    int receive() {
        int result;
        for (size_t offset = 0; offset < sizeof(result);) {
            auto n = ::recv(fd, reinterpret_cast<char*>(&result) + offset, sizeof(result) - offset, 0);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) throw std::runtime_error("MTP worker failed");
            offset += n;
        }
        return result;
    }
#endif
public:
    bool local_gpu = false;
    OverlapMode overlap = OverlapMode::off;
    DraftPolicy policy = DraftPolicy::always;
    MtpClient() = default;
    MtpClient(const MtpClient&) = delete;
    MtpClient& operator=(const MtpClient&) = delete;
    ~MtpClient() {
#if defined(STRATA_USE_HIP) && defined(__linux__)
        if (fd >= 0) close(fd);
        if (pid > 0)
            while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {
            }
#endif
    }

    void start(const char* model, int context, int steps) {
#if defined(STRATA_USE_HIP) && defined(__linux__)
        auto dir = std::filesystem::read_symlink("/proc/self/exe").parent_path();
        auto path = (dir / (local_gpu ? "nemo-mtp-hip" : "nemo-mtp-b50")).string();
        std::string file = model, size = std::to_string(context);
        char* args[] = {path.data(), file.data(), size.data(), nullptr};
        int pair[2];
        if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair))
            throw std::runtime_error("cannot open MTP socket");
        fd = pair[0];
        posix_spawn_file_actions_t actions;
        int rc = posix_spawn_file_actions_init(&actions);
        if (!rc) {
            rc = posix_spawn_file_actions_adddup2(&actions, pair[1], STDIN_FILENO);
            if (!rc) rc = posix_spawn_file_actions_adddup2(&actions, pair[1], STDOUT_FILENO);
            if (!rc) rc = posix_spawn(&pid, path.c_str(), &actions, nullptr, args, environ);
            posix_spawn_file_actions_destroy(&actions);
        }
        close(pair[1]);
        if (rc) throw std::runtime_error("cannot start " + path + ": " + std::strerror(rc));
        // The original one-step worker sends -1 and would otherwise leave
        // the client waiting indefinitely for a second token.
        int ready = receive();
        // Protocol -5 also supports serial HIP chains of up to seven drafts.
        if (ready == -5 || (ready == -4 && steps <= 3)) return;
        if (overlap == OverlapMode::off && ((ready == -3 && steps <= 3) || (ready == -1 && steps == 1))) return;
        throw std::runtime_error("incompatible MTP worker, rebuild the draft executable");
#else
        throw std::runtime_error("MTP requires a Linux HIP build");
#endif
    }

    void finish_prefill() {
#if defined(STRATA_USE_HIP) && defined(__linux__)
        if (pending && receive() != -1) throw std::runtime_error("invalid MTP prefill response");
        pending = false;
#endif
    }

    void update(int pos, std::span<const int> ids, std::span<const float> states, int depth) {
#if defined(STRATA_USE_HIP) && defined(__linux__)
        if (states.size() != ids.size() * width) throw std::logic_error("wrong MTP state size");
        // Overlap KV construction with the next HIP prefill chunk. The worker
        // reads a private copy. Drain the previous chunk before sending more.
        finish_prefill();
        int msg[] = {pos, int(ids.size()), depth};
        send_all(msg, sizeof(msg));
        send_all(ids.data(), ids.size_bytes());
        send_all(states.data(), states.size_bytes());
        pending = !depth;
#else
        throw std::logic_error("MTP not available");
#endif
    }

    int read_drafts(std::span<int> drafts) {
#if defined(STRATA_USE_HIP) && defined(__linux__)
        int count = 0;
        bool padded = false;
        for (int& token : drafts) {
            token = receive();
            if (token == -1 && local_gpu && overlap == OverlapMode::off && count > 0) {
                padded = true;
                continue;
            }
            if (padded || token < 0 || token >= vocab) throw std::runtime_error("invalid MTP response");
            ++count;
        }
        return count;
#else
        throw std::logic_error("MTP not available");
#endif
    }
};
} // namespace nemo
