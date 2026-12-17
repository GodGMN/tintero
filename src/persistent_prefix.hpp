#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace tintero {

// A complete text prompt, before any response token. Model-specific state is
// opaque here. The engine supplies the expected size before any allocation.
class PersistentPrefixes {
public:
    using Bytes = std::vector<uint8_t>;
    struct Hit {
        size_t length = 0, boundary = 0;
        std::vector<float> logits;
        Bytes data;
    };
    using Layout = std::function<size_t(size_t length, size_t boundary)>;

    PersistentPrefixes();
    ~PersistentPrefixes();
    void open(const std::vector<std::string>& shards, const std::string& layout,
              size_t context, size_t vocab, bool supported);
    explicit operator bool() const { return bool(impl); }

    Hit load(const std::vector<int>& prompt, size_t already_reused, const Layout& expected);
    void save(const std::vector<int>& prompt, size_t boundary, const std::vector<float>& logits,
              size_t bytes, const std::function<Bytes()>& capture);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace tintero
