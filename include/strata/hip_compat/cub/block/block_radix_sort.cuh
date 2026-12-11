#pragma once
// hipCUB implements cub's block radix sort with the same template parameters and member functions.
// (cuda_bf16.h first: hipCUB pulls in HIP's bfloat16 header, which must not see the shim's shuffle macros)
#include "../../cuda_bf16.h"
#include <hipcub/block/block_radix_sort.hpp>
namespace cub = hipcub;
