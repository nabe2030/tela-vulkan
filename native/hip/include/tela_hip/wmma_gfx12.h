#pragma once
// tela-rocm (new file): RDNA4 (gfx1200, gfx1201) implementation of the interface in wmma.h, which includes this file.
//
// Register layout of v_wmma_*_16x16x16_* on gfx1201, checked on an RX 9070:
//   A (16 x 16, row-major): lane l holds row l % 16, K [8 * (l / 16), 8 * (l / 16) + 8)
//   B (16 x 16, stored N x K): lane l holds column l % 16, the same K
//   D (16 x 16): lane l, element v holds row 8 * (l / 16) + v, column l % 16, which is already the canonical order
// So an operand is exactly the lane's own half row, and `half` is not needed to load it.

namespace tela_hip::wmma {

typedef v2i I8Frag;
typedef _Float16 F16Frag __attribute__((ext_vector_type(8)));
typedef __bf16 Bf16Frag __attribute__((ext_vector_type(8)));

__device__ __forceinline__ I8Frag load_i8(const void* p, int /*half*/) { return *static_cast<const v2i*>(p); }
__device__ __forceinline__ I8Frag load_i8(std::uint32_t addr, int /*half*/) {
  return *static_cast<const v2i*>(tela_hip_shared_ptr(addr));
}
__device__ __forceinline__ F16Frag load_f16(const void* p, int /*half*/) { return *static_cast<const F16Frag*>(p); }

__device__ __forceinline__ I8Frag i8_from_half(v2i v, int /*half*/) { return v; }
__device__ __forceinline__ Bf16Frag bf16_from_half(uint4 v, int /*half*/) {
  Bf16Frag f;
  __builtin_memcpy(&f, &v, sizeof v);
  return f;
}

__device__ __forceinline__ v8i mma_s8(I8Frag a, I8Frag b, v8i d) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, d, false);
}
__device__ __forceinline__ v8i mma_s8u8(I8Frag a, I8Frag b, v8i d) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, false, b, d, false);
}
__device__ __forceinline__ v8i mma_u8s8(I8Frag a, I8Frag b, v8i d) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a, true, b, d, false);
}
__device__ __forceinline__ v8f mma_f16(F16Frag a, F16Frag b, v8f d) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, d);
}
__device__ __forceinline__ v8f mma_bf16(Bf16Frag a, Bf16Frag b, v8f d) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, d);
}

template <class Acc>
__device__ __forceinline__ Acc rows(Acc d) { return d; }
template <class Acc>
__device__ __forceinline__ Acc from_rows(Acc d) { return d; }

}  // namespace tela_hip::wmma
