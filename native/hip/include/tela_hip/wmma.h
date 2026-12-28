#pragma once
// tela-rocm (new file): the WMMA (matrix instruction) interface of the HIP build, wave32. Kernels use only what is
// described here; what differs between GPU families is in one wmma_<family>.h each, picked at the end of this file.
//
// One mma_* call adds the 16 x 16 product A x B^T, summed over 16 K, to D:
//   A: 16 rows of 16 K. Lane l supplies row l % 16.
//   B: 16 columns of 16 K, stored N x K. Lane l supplies column l % 16.
//   D: 16 x 16. After rows(d), lane l, element v holds row 8 * (l / 16) + v, column l % 16.
// `half` is where lane l's own half of a 16-entry row starts, in bytes: 8 * (l / 16) for int8, 16 * (l / 16) for fp16
// and bf16. The whole row must be readable around it, because some families load all 16 entries.
//
// A family file defines, in namespace tela_hip::wmma:
//   I8Frag, F16Frag, Bf16Frag        one operand fragment per lane
//   load_i8(p, half)                 p = the row's start + half, as a pointer or a 32-bit LDS address
//   load_f16(p, half)
//   i8_from_half(v, half)            the same fragments from half rows already in registers; every lane of the wave
//   bf16_from_half(v, half)            must call them together
//   mma_s8, mma_s8u8, mma_u8s8       int8: signedness of A, then of B; the int32 sums wrap like mma.sync
//   mma_f16, mma_bf16                fp32 sums
//   rows(d)                          D from the family's own order, which mma_* works in, to the order above
//   from_rows(d)                     the reverse, to keep adding to a D that rows() has already ordered
// Zero is the same in both orders. Like the *_from_half functions, rows and from_rows need every lane of the wave.
// Integer products and sums are exact, so any K order shared by A and B gives the same result as mma.sync.
// hip/tests/l0/wmma.cu checks all of this on the GPU.
#include "tela_hip/runtime.h"

namespace tela_hip::wmma {

typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));

}  // namespace tela_hip::wmma

// Other families get wmma_generic.h, which works without matrix instructions. TELA_HIP_WMMA_GENERIC picks it on any GPU.
// The host pass has no GPU target; it only needs declarations that parse, so it takes the RDNA4 ones.
#if defined(TELA_HIP_WMMA_GENERIC)
#include "tela_hip/wmma_generic.h"
#elif !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx1200__) || defined(__gfx1201__)
#include "tela_hip/wmma_gfx12.h"
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#include "tela_hip/wmma_gfx11.h"
#else
#warning "tela-rocm has no matrix code tuned for this GPU family, so it uses the general version, which is much slower. See 'Adding a GPU family' in native/hip/README.md."
#include "tela_hip/wmma_generic.h"
#endif
