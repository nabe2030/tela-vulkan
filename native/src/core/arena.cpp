#include "core/arena.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "core/capacity.h"
#include "core/capacity_host.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_raii.h"
#include "core/math.h"

namespace tela {
namespace {

bool is_overlapping(const Slot& a, const Slot& b) { return a.first <= b.last && b.first <= a.last; }

struct ArenaAllocOom {};

}

namespace arena {

Placement pack_slots(std::span<const Slot> slots, std::size_t align_bytes) {
  if (!is_pow2(align_bytes))
    throw std::invalid_argument("arena::pack_slots: alignment must be a power of two");
  for (const Slot& slot : slots) {
    if (slot.first > slot.last) throw std::invalid_argument("arena::pack_slots: a slot ends before it starts");
    if (slot.align_bytes != 0 && !is_pow2(slot.align_bytes))
      throw std::invalid_argument("arena::pack_slots: slot alignment must be a power of two");
  }

  std::vector<std::size_t> order(slots.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return slots[a].bytes != slots[b].bytes ? slots[a].bytes > slots[b].bytes : slots[a].first < slots[b].first;
  });

  Placement result;
  result.offsets.assign(slots.size(), 0);
  std::vector<std::size_t> placed;
  placed.reserve(slots.size());
  std::vector<std::size_t> rivals;
  rivals.reserve(slots.size());
  for (std::size_t i : order) {
    if (slots[i].bytes == 0) continue;
    const std::size_t slot_align = slots[i].align_bytes != 0 ? slots[i].align_bytes : align_bytes;
    rivals.clear();
    for (std::size_t j : placed)
      if (is_overlapping(slots[i], slots[j])) rivals.push_back(j);
    std::sort(rivals.begin(), rivals.end(), [&](std::size_t a, std::size_t b) { return result.offsets[a] < result.offsets[b]; });
    std::size_t offset = 0;
    for (std::size_t j : rivals) {
      const std::size_t aligned = checked::align_up(offset, slot_align);
      if (slots[i].bytes <= result.offsets[j] && aligned <= result.offsets[j] - slots[i].bytes) break;
      offset = std::max(offset, result.offsets[j] + slots[j].bytes);
    }
    offset = checked::align_up(offset, slot_align);
    const std::size_t end = checked::add(offset, slots[i].bytes);
    result.offsets[i] = offset;
    result.peak = std::max(result.peak, end);
    placed.push_back(i);
  }
  return result;
}

}

Arena::~Arena() noexcept { release(); }

void Arena::resize(std::size_t bytes) {
  if (!try_resize(bytes)) CUDA_CHECK(cudaErrorMemoryAllocation);
}

#if defined(TELA_HIP) && defined(TELA_HIP_WDDM_ARENA)
// tela-rocm: under WDDM, one hipMalloc of a few GB lands in system memory once VRAM fragments, and kernels then
// read it at PCIe speed. The arena reserves one virtual range and backs it with 64 MiB pieces that fit VRAM holes.
// The ledger is charged for the whole pieces, which is what the range holds in VRAM.
namespace {
constexpr std::size_t k_piece_bytes = std::size_t(64) << 20;

void unmap_pieces(std::byte* base, std::size_t reserved, std::vector<void*>& pieces) noexcept {
  for (std::size_t i = 0; i < pieces.size(); ++i) {
    (void)hipMemUnmap(base + i * k_piece_bytes, k_piece_bytes);
    (void)hipMemRelease(static_cast<hipMemGenericAllocationHandle_t>(pieces[i]));
  }
  pieces.clear();
  (void)hipMemAddressFree(base, reserved);
}

void map_pieces(std::byte* base, std::size_t reserved, int device, std::vector<void*>& pieces) {
  hipMemAllocationProp prop{};
  prop.type = hipMemAllocationTypePinned;
  prop.location.type = hipMemLocationTypeDevice;
  prop.location.id = device;
  pieces.reserve(reserved / k_piece_bytes);
  for (std::size_t off = 0; off < reserved; off += k_piece_bytes) {
    hipMemGenericAllocationHandle_t piece = nullptr;
    const hipError_t created = hipMemCreate(&piece, k_piece_bytes, &prop, 0);
    if (cuda::classify_vmm_error(static_cast<int>(created)) == cuda::VmmErrorKind::exhausted) {
      (void)hipGetLastError();
      throw ArenaAllocOom{};
    }
    CUDA_CHECK(created);
    const hipError_t mapped = hipMemMap(base + off, k_piece_bytes, 0, piece, 0);
    if (mapped != hipSuccess) (void)hipMemRelease(piece);
    CUDA_CHECK(mapped);
    pieces.push_back(piece);
  }
  hipMemAccessDesc access{};
  access.location = prop.location;
  access.flags = hipMemAccessFlagsProtReadWrite;
  CUDA_CHECK(hipMemSetAccess(base, reserved, &access, 1));
}
}

bool Arena::try_resize(std::size_t bytes) {
  if (bytes == capacity_) return true;
  release();
  if (bytes == 0) return true;
  int dev = -1;
  CUDA_CHECK(hipGetDevice(&dev));
  const std::size_t reserved = checked::align_up(bytes, k_piece_bytes);
  admission::Ledger::Grant grant;
  try { grant = cuda::reserve_device_vram(dev, reserved); } catch (const admission::Exhausted&) { return false; }
  void* va = nullptr;
  std::vector<void*> pieces;
  try {
    grant.back(
        [&] {
          CUDA_CHECK(hipMemAddressReserve(&va, reserved, k_piece_bytes, nullptr, 0));
          map_pieces(static_cast<std::byte*>(va), reserved, dev, pieces);
        },
        [&] { if (va) unmap_pieces(static_cast<std::byte*>(va), reserved, pieces); });
  } catch (const ArenaAllocOom&) { return false; }
  base_ = static_cast<std::byte*>(va);
  capacity_ = bytes;
  device_ = dev;
  grant_ = std::move(grant);
  pieces_ = std::move(pieces);
  return true;
}

void Arena::release() noexcept {
  std::byte* ptr = std::exchange(base_, nullptr);
  const int dev = std::exchange(device_, -1);
  const std::size_t bytes = std::exchange(capacity_, 0);
  if (!ptr) { grant_ = {}; return; }
  grant_.teardown([&] {
    gpu::NothrowDeviceGuard guard(dev);
    (void)hipDeviceSynchronize();  // teardown only: unmapping does not wait for in-flight kernels
    unmap_pieces(ptr, round_up(bytes, k_piece_bytes), pieces_);
  });
}
#else
bool Arena::try_resize(std::size_t bytes) {
  if (bytes == capacity_) return true;
  release();
  if (bytes == 0) return true;
  int dev = -1;
  CUDA_CHECK(cudaGetDevice(&dev));
  admission::Ledger::Grant grant;
  try { grant = cuda::reserve_device_vram(dev, bytes); } catch (const admission::Exhausted&) { return false; }
  void* memory = nullptr;
  try {
    grant.back([&] {
      gpu::DeviceGuard guard(dev);
      const cudaError_t err = cudaMalloc(&memory, bytes);
      if (cuda::classify_vmm_error(static_cast<int>(err)) == cuda::VmmErrorKind::exhausted) {
        (void)cudaGetLastError();
        throw ArenaAllocOom{};
      }
      CUDA_CHECK(err);
    });
  } catch (const ArenaAllocOom&) { return false; }
  base_ = static_cast<std::byte*>(memory);
  capacity_ = bytes;
  device_ = dev;
  grant_ = std::move(grant);
  return true;
}

void Arena::release() noexcept {
  std::byte* ptr = std::exchange(base_, nullptr);
  const int dev = std::exchange(device_, -1);
  capacity_ = 0;
  if (ptr) grant_.teardown([ptr, dev] { gpu::NothrowDeviceGuard guard(dev); (void)cudaFree(ptr); });
  else grant_ = {};
}
#endif

}
