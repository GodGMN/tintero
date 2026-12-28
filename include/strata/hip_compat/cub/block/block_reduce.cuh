#pragma once
// hipCUB implements cub's block reduction with the same template parameters and member functions.
// (cuda_bf16.h first: hipCUB pulls in HIP's bfloat16 header, which must not see the shim's shuffle macros)
#include "../../cuda_bf16.h"
#include <hipcub/block/block_reduce.hpp>
namespace cub = hipcub;
