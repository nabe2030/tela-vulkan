#pragma once
// tela-rocm (new file): the interface in wmma.h without matrix instructions, for GPU families that have no file of their
// own. It works on any wave32 GPU and is much slower than a family file. Fragments and D use the layout of
// wmma_gfx12.h: a lane holds its own half row, and D is always in the canonical order.
//
// Integer results are exact. Float sums use one fmaf per K in ascending order, so their last bits can differ from the
// matrix instructions'.

// The byte dot products the GPU has: 2 = any signedness (gfx11 and later), 1 = signed x signed only (gfx10 except gfx1010
// and gfx1013), 0 = none. The hip_wmma_generic_* tests set it lower, to run the other two versions on a newer GPU.
#if !defined(TELA_HIP_WMMA_GENERIC_DOT)
#if defined(__GFX11__) || defined(__GFX12__)
#define TELA_HIP_WMMA_GENERIC_DOT 2
#elif defined(__GFX10__) && !defined(__gfx1010__) && !defined(__gfx1013__)
#define TELA_HIP_WMMA_GENERIC_DOT 1
#else
#define TELA_HIP_WMMA_GENERIC_DOT 0
#endif
#endif

namespace tela_hip::wmma {

typedef v2i I8Frag;
typedef int F16Frag __attribute__((ext_vector_type(4)));   // 8 fp16 as pairs
typedef int Bf16Frag __attribute__((ext_vector_type(4)));  // 8 bf16 as pairs

__device__ __forceinline__ I8Frag load_i8(const void* p, int /*half*/) { return *static_cast<const v2i*>(p); }
__device__ __forceinline__ I8Frag load_i8(std::uint32_t addr, int /*half*/) {
  return *static_cast<const v2i*>(tela_hip_shared_ptr(addr));
}
__device__ __forceinline__ F16Frag load_f16(const void* p, int /*half*/) { return *static_cast<const F16Frag*>(p); }

__device__ __forceinline__ I8Frag i8_from_half(v2i v, int /*half*/) { return v; }
__device__ __forceinline__ Bf16Frag bf16_from_half(uint4 v, int /*half*/) {
  return Bf16Frag{int(v.x), int(v.y), int(v.z), int(v.w)};
}

namespace generic {

template <bool is_signed>
__device__ __forceinline__ int byte_at(int x, int i) {
  return is_signed ? int(static_cast<signed char>(x >> (8 * i))) : int((unsigned(x) >> (8 * i)) & 0xFFu);
}
#if TELA_HIP_WMMA_GENERIC_DOT == 1
// gfx11 and later have no sdot4, which matters only when a test picks this version there.
__device__ __forceinline__ int sdot4(int a, int b, int d) {
#if defined(__GFX11__) || defined(__GFX12__)
  return __builtin_amdgcn_sudot4(true, a, true, b, d, false);
#else
  return __builtin_amdgcn_sdot4(a, b, d, false);
#endif
}
#endif
template <bool a_signed, bool b_signed>
struct AddI8 {
  __device__ __forceinline__ int operator()(int a, int b, int d) const {
#if TELA_HIP_WMMA_GENERIC_DOT == 2
    return __builtin_amdgcn_sudot4(a_signed, a, b_signed, b, d, false);
#elif TELA_HIP_WMMA_GENERIC_DOT == 1
    // Signed x signed only: u = (u - 128) + 128 for an unsigned operand.
    if (a_signed && b_signed) return sdot4(a, b, d);
    const int s = a_signed ? a : b, u = a_signed ? b : a;
    return sdot4(s, u ^ int(0x80808080u), d) + int(unsigned(sdot4(s, 0x01010101, 0)) << 7);
#else
    unsigned sum = unsigned(d);  // unsigned: the sums wrap
#pragma unroll
    for (int i = 0; i < 4; ++i) sum += unsigned(byte_at<a_signed>(a, i) * byte_at<b_signed>(b, i));
    return int(sum);
#endif
  }
};
struct AddF16 {
  __device__ __forceinline__ float operator()(int a, int b, float d) const {
    __half2 x, y;
    __builtin_memcpy(&x, &a, sizeof x);
    __builtin_memcpy(&y, &b, sizeof y);
    return fmaf(__high2float(x), __high2float(y), fmaf(__low2float(x), __low2float(y), d));
  }
};
struct AddBf16 {
  __device__ __forceinline__ float operator()(int a, int b, float d) const {
    d = fmaf(__int_as_float(int(unsigned(a) << 16)), __int_as_float(int(unsigned(b) << 16)), d);
    return fmaf(__int_as_float(int(unsigned(a) & 0xFFFF0000u)), __int_as_float(int(unsigned(b) & 0xFFFF0000u)), d);
  }
};

// Adds row v of this lane's 8 rows of D. That row of A is in lane v of the lane's group of 8, which DPP8 reads without
// the wait of a shuffle.
template <int v, class Add, int n, class Acc>
__device__ __forceinline__ void add_row(const int (&a)[n], const int (&b)[n], Acc& d) {
#pragma unroll
  for (int w = 0; w < n; ++w) d[v] = Add{}(int(__builtin_amdgcn_mov_dpp8(unsigned(a[w]), v * 011111111)), b[w], d[v]);
}

// Lane l gathers its whole column of B and one whole row of A, 8 (l / 16) + l % 8, so each group of 8 lanes has the 8 rows
// of A that its D elements need. K [0, 8) of row or column r is in lane r and K [8, 16) in lane r + 16.
template <int words, class Add, class Frag, class Acc>
__device__ __forceinline__ Acc mma(Frag a, Frag b, Acc d) {
  const int lane = int(__lane_id()), upper = lane >> 4, row = 8 * upper + (lane & 7);
  int ra[2 * words], cb[2 * words];
#pragma unroll
  for (int w = 0; w < words; ++w) {
    ra[w] = __shfl_sync(0xffffffffu, int(a[w]), row);
    ra[words + w] = __shfl_sync(0xffffffffu, int(a[w]), row + 16);
    const int other = __shfl_xor_sync(0xffffffffu, int(b[w]), 16);
    cb[w] = upper ? other : b[w];
    cb[words + w] = upper ? b[w] : other;
  }
  add_row<0, Add>(ra, cb, d);
  add_row<1, Add>(ra, cb, d);
  add_row<2, Add>(ra, cb, d);
  add_row<3, Add>(ra, cb, d);
  add_row<4, Add>(ra, cb, d);
  add_row<5, Add>(ra, cb, d);
  add_row<6, Add>(ra, cb, d);
  add_row<7, Add>(ra, cb, d);
  // Pins the sums here. The compiler otherwise moves them past the kernel's next stores, and every gathered row stays in
  // a register until then, which spills.
  asm volatile("" : "+v"(d));
  return d;
}

}  // namespace generic

__device__ __forceinline__ v8i mma_s8(I8Frag a, I8Frag b, v8i d) { return generic::mma<2, generic::AddI8<true, true>>(a, b, d); }
__device__ __forceinline__ v8i mma_s8u8(I8Frag a, I8Frag b, v8i d) { return generic::mma<2, generic::AddI8<true, false>>(a, b, d); }
__device__ __forceinline__ v8i mma_u8s8(I8Frag a, I8Frag b, v8i d) { return generic::mma<2, generic::AddI8<false, true>>(a, b, d); }
__device__ __forceinline__ v8f mma_f16(F16Frag a, F16Frag b, v8f d) { return generic::mma<4, generic::AddF16>(a, b, d); }
__device__ __forceinline__ v8f mma_bf16(Bf16Frag a, Bf16Frag b, v8f d) { return generic::mma<4, generic::AddBf16>(a, b, d); }

template <class Acc>
__device__ __forceinline__ Acc rows(Acc d) { return d; }
template <class Acc>
__device__ __forceinline__ Acc from_rows(Acc d) { return d; }

}  // namespace tela_hip::wmma
