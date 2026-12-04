#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace qwen4 {

using Vec = std::vector<float>;

// GGUF dimensions are returned in file order. Dimension zero varies fastest.
class Weights {
public:
    explicit Weights(const std::string& path);
    ~Weights();
    Weights(const Weights&) = delete;
    Weights& operator=(const Weights&) = delete;

    bool has(const std::string& name) const;
    std::vector<int64_t> dims(const std::string& name) const;
    int64_t integer(const std::string& key) const;
    float number(const std::string& key) const;
    std::vector<int64_t> integers(const std::string& key) const;

    // row returns dim[0] values. Higher dimensions form one flattened row index.
    Vec row(const std::string& name, int64_t index);
    // Materialize a small tensor on the host in GGUF order.
    Vec tensor(const std::string& name);
    // Multiply by the matrix [dim[1], dim[0]]. For an expert tensor [K,N,E],
    // expert selects one [N,K] matrix. A rank-one tensor produces one dot.
    Vec mul(const std::string& name, const Vec& x, int expert = -1);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace qwen4
