#pragma once
// tela-rocm HIP build shim (new file): CUB's radix sort is hipCUB's on ROCm (same API, namespace hipcub).
#include "tela_hip/runtime.h"

#if defined(TELA_HIP_NEEDS_PLACEMENT_NEW) && defined(__HIP__) && defined(__linux__)
// tela-rocm: hipCUB constructs objects in existing device storage.
__device__ inline void* operator new(__SIZE_TYPE__, void* p) noexcept { return p; }
__device__ inline void operator delete(void*, void*) noexcept {}
#endif

#include <hipcub/device/device_radix_sort.hpp>

namespace cub = hipcub;
