#pragma once

#include "weights.hpp"

namespace qwen4 {

Vec moe(Weights& weights, int layer, const Vec& hidden);

} // namespace qwen4
