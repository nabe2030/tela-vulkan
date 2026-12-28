#pragma once
// tela-rocm (new file): wave32 WMMA for gfx11 (RDNA3 and RDNA3.5), run only on gfx1151 so far.
// Lanes l and l ^ 16 supply the same complete K row. Accumulator element v holds row 2*v + l/16, column l%16.
// Keep that ordering across K steps and exchange rows only at the interface boundary.

namespace tela_hip::wmma {

typedef int I8Frag __attribute__((ext_vector_type(4)));
typedef _Float16 F16Frag __attribute__((ext_vector_type(16)));
typedef short Bf16Frag __attribute__((ext_vector_type(16)));

template <class Frag>
__device__ __forceinline__ Frag load_row(const void* p, int half) {
  Frag v;
  __builtin_memcpy(&v, static_cast<const char*>(p) - half, sizeof v);
  return v;
}

__device__ __forceinline__ I8Frag load_i8(const void* p, int half) { return load_row<I8Frag>(p, half); }
__device__ __forceinline__ I8Frag load_i8(std::uint32_t addr, int half) {
  return load_i8(tela_hip_shared_ptr(addr), half);
}
__device__ __forceinline__ F16Frag load_f16(const void* p, int half) { return load_row<F16Frag>(p, half); }

__device__ __forceinline__ I8Frag i8_from_half(v2i v, int half) {
  const v2i peer{__shfl_xor(v[0], 16), __shfl_xor(v[1], 16)};
  return half ? I8Frag{peer[0], peer[1], v[0], v[1]} : I8Frag{v[0], v[1], peer[0], peer[1]};
}

__device__ __forceinline__ Bf16Frag bf16_from_half(uint4 v, int half) {
  const I8Frag x = __builtin_bit_cast(I8Frag, v);
  v8i both;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int peer = __shfl_xor(x[i], 16);
    both[i] = half ? peer : x[i];
    both[i + 4] = half ? x[i] : peer;
  }
  return __builtin_bit_cast(Bf16Frag, both);
}

__device__ __forceinline__ v8i mma_s8(I8Frag a, I8Frag b, v8i d) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, d, false);
}
__device__ __forceinline__ v8i mma_s8u8(I8Frag a, I8Frag b, v8i d) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, false, b, d, false);
}
__device__ __forceinline__ v8i mma_u8s8(I8Frag a, I8Frag b, v8i d) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a, true, b, d, false);
}
__device__ __forceinline__ v8f mma_f16(F16Frag a, F16Frag b, v8f d) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, d);
}
__device__ __forceinline__ v8f mma_bf16(Bf16Frag a, Bf16Frag b, v8f d) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, d);
}

template <class Acc>
__device__ __forceinline__ Acc rows(Acc d) {
  const bool high = (__builtin_amdgcn_mbcnt_lo(~0u, 0u) & 16u) != 0;
  Acc out;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const auto peer = __shfl_xor(high ? d[i] : d[i + 4], 16);
    out[2 * i] = high ? peer : d[i];
    out[2 * i + 1] = high ? d[i + 4] : peer;
  }
  return out;
}

template <class Acc>
__device__ __forceinline__ Acc from_rows(Acc d) {
  const bool high = (__builtin_amdgcn_mbcnt_lo(~0u, 0u) & 16u) != 0;
  Acc out;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const auto peer = __shfl_xor(high ? d[2 * i] : d[2 * i + 1], 16);
    out[i] = high ? peer : d[2 * i];
    out[i + 4] = high ? d[2 * i + 1] : peer;
  }
  return out;
}

}  // namespace tela_hip::wmma
