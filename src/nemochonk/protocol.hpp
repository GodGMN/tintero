#pragma once

#include "engine.hpp"
#include <string>
#include <vector>

namespace nemo {
int run(const std::string& path, const std::string& tokens, int generate, int context, bool serve,
        std::vector<int> eos, Limits limits = {});
}
