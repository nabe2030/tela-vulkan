// tela-rocm (new file): checks a GPU family's WMMA code (hip/include/tela_hip/wmma_<family>.h) against the interface in
// wmma.h: every load and mma_* function on random operands, two 16-entry K steps, both D orders. All expected values are
// exact in fp32.
#include "common/gpu_support.h"
#include "common/test_support.h"
#include "tela_hip/wmma.h"

#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace {

namespace wm = tela_hip::wmma;
using check::require;
using test_gpu::DeviceBuf;

constexpr int n = 16, k = 32, cases = 9;
const char* const names[cases] = {"mma_s8, pointer load",   "mma_s8, LDS address load", "mma_s8u8, i8_from_half",
                                  "mma_u8s8, i8_from_half", "mma_s8, sums that wrap",   "mma_f16",
                                  "mma_bf16",               "mma_bf16, from_rows",      "rows of zero"};

// a, b: [n][k] bytes. fa, fb: the same shape in fp16; ba, bb in bf16. out: [cases][n][n].
__global__ void __launch_bounds__(32) wmma_kernel(const std::int8_t* a, const std::int8_t* b, const __half* fa,
                                                  const __half* fb, const __nv_bfloat16* ba, const __nv_bfloat16* bb,
                                                  float* out) {
  __shared__ __align__(16) std::int8_t sm[2][n * k];
  const int lane = threadIdx.x, row = lane & 15, half = 8 * (lane >> 4);
  for (int i = lane; i < n * k; i += 32) sm[0][i] = a[i], sm[1][i] = b[i];
  __syncthreads();
  const std::uint32_t la = __cvta_generic_to_shared(sm[0]), lb = __cvta_generic_to_shared(sm[1]);

  wm::v8i s[5] = {};
  // Distinct initial values expose lane and element permutations even before the first product.
  for (int v = 0; v < 8; ++v) s[4][v] = 0x7fffffff - (lane + 32 * v);
  s[4] = wm::from_rows(s[4]);
  wm::v8f f[4] = {};
  for (int v = 0; v < 8; ++v) f[2][v] = float(1 + lane + 32 * v);
  f[2] = wm::from_rows(f[2]);
  for (int k0 = 0; k0 < k; k0 += 16) {
    const int at = row * k + k0 + half;
    const wm::v2i ha = *reinterpret_cast<const wm::v2i*>(a + at), hb = *reinterpret_cast<const wm::v2i*>(b + at);
    s[0] = wm::mma_s8(wm::load_i8(a + at, half), wm::load_i8(b + at, half), s[0]);
    s[1] = wm::mma_s8(wm::load_i8(la + at, half), wm::load_i8(lb + at, half), s[1]);
    s[2] = wm::mma_s8u8(wm::i8_from_half(ha, half), wm::i8_from_half(hb, half), s[2]);
    s[3] = wm::mma_u8s8(wm::i8_from_half(ha, half), wm::i8_from_half(hb, half), s[3]);
    s[4] = wm::mma_s8(wm::load_i8(a + at, half), wm::load_i8(b + at, half), s[4]);
    f[0] = wm::mma_f16(wm::load_f16(fa + at, 2 * half), wm::load_f16(fb + at, 2 * half), f[0]);
    const uint4 va = *reinterpret_cast<const uint4*>(ba + at), vb = *reinterpret_cast<const uint4*>(bb + at);
    f[1] = wm::mma_bf16(wm::bf16_from_half(va, 2 * half), wm::bf16_from_half(vb, 2 * half), f[1]);
    f[2] = wm::mma_bf16(wm::bf16_from_half(va, 2 * half), wm::bf16_from_half(vb, 2 * half), f[2]);
  }
  for (int c = 0; c < 5; ++c) s[c] = wm::rows(s[c]);
  for (int c = 0; c < 4; ++c) f[c] = wm::rows(f[c]);
  // Integer sums are stored as their bits.
  for (int v = 0; v < 8; ++v) {
    const int at = (half + v) * n + row;
    for (int c = 0; c < 5; ++c) out[c * n * n + at] = __int_as_float(s[c][v]);
    for (int c = 0; c < 4; ++c) out[(5 + c) * n * n + at] = f[c][v];
  }
}

}  // namespace

int main() {
  return test_gpu::run("hip_wmma", [] {
    std::mt19937 rng(20261227);
    std::vector<std::int8_t> a(n * k), b(n * k);
    std::vector<__half> fa(n * k), fb(n * k);
    std::vector<__nv_bfloat16> ba(n * k), bb(n * k);
    for (int i = 0; i < n * k; ++i) {
      a[i] = std::int8_t(rng()), b[i] = std::int8_t(rng());
      fa[i] = __float2half(float(a[i]) / 8), fb[i] = __float2half(float(b[i]) / 8);
      ba[i] = __float2bfloat16(float(a[i]) / 8), bb[i] = __float2bfloat16(float(b[i]) / 8);
    }
    DeviceBuf<std::int8_t> da(a), db(b);
    DeviceBuf<__half> dfa(fa), dfb(fb);
    DeviceBuf<__nv_bfloat16> dba(ba), dbb(bb);
    DeviceBuf<float> dout(cases * n * n);
    wmma_kernel<<<1, 32>>>(da.ptr, db.ptr, dfa.ptr, dfb.ptr, dba.ptr, dbb.ptr, dout.ptr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto got = dout.download();

    // The exact products lie on a 1/64 grid. On gfx11 even direct FP16 and BF16 WMMA
    // instructions round some sums (up to 2^-14 on this fixture). Allow 1/128 of one grid
    // step there. Keep zero, all integer cases, generic code and other architectures exact.
    bool native_gfx11 = false;
#if !defined(TELA_HIP_WMMA_GENERIC)
    int device = 0;
    CUDA_CHECK(hipGetDevice(&device));
    // The chips for which wmma.h picks wmma_gfx11.h.
    for (const char* arch : {"gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152"})
      native_gfx11 |= tela_hip_is_arch(arch, device);
#endif

    for (int r = 0; r < n; ++r)
      for (int c = 0; c < n; ++c) {
        std::int32_t ss = 0, su = 0, us = 0;
        for (int i = 0; i < k; ++i) {
          const std::int32_t x = a[r * k + i], y = b[c * k + i];
          ss += x * y, su += x * (y & 255), us += (x & 255) * y;
        }
        const int index = 16 * (r / 8) + c + 32 * (r % 8);
        const std::int32_t wrapped = std::int32_t(std::uint32_t(ss) + (0x7fffffffu - index));
        const float fs = float(ss) / 64, want_f[4] = {fs, fs, fs + float(1 + index), 0.f};
        const std::int32_t want_i[5] = {ss, ss, su, us, wrapped};
        for (int t = 0; t < cases; ++t) {
          const float g = got[t * n * n + r * n + c];
          std::int32_t bits;
          std::memcpy(&bits, &g, sizeof bits);
          const float tolerance = native_gfx11 && t >= 5 && t < 8 && want_f[t - 5] != 0.f ? 0x1p-13f : 0.f;
          require(t < 5 ? bits == want_i[t] : std::abs(g - want_f[t - 5]) <= tolerance,
                  std::string(names[t]) + ": wrong value at row " + std::to_string(r) + ", column " + std::to_string(c));
        }
      }
  });
}
