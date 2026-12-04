#pragma once

#include <string>
#include <vector>

namespace qwen4 {

int run(const std::string& path, const std::string& tokens, int generate, int context,
        bool serve, const std::vector<int>& eos);

} // namespace qwen4
