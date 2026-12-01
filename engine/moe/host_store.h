#pragma once
// Pinned host copies of MoE experts that are not resident on the GPU (reusable).
// Pinned memory serves two purposes: the CPU computes those experts from it, and the GPU can stream them over PCIe
// at full speed (copies from a pageable mmap only reach ~5 GB/s under WSL; pinned reaches 16-19 GB/s).
// If pinned memory runs out, the remaining experts keep pointing at the fallback (mmap) source and are marked
// not streamable.
#include <cstdint>
#include <functional>
#include <vector>

namespace engine::moe {

class HostExpertStore {
 public:
  // Copies every (l, e) for which want(l, e) is true from src(l, e) into pinned blocks.
  HostExpertStore(int n_layers, int n_experts, size_t stride, const std::function<bool(int, int)>& want,
                  const std::function<const uint8_t*(int, int)>& src, size_t block_bytes = 256u << 20);
  ~HostExpertStore();
  HostExpertStore(const HostExpertStore&) = delete;
  HostExpertStore& operator=(const HostExpertStore&) = delete;

  const uint8_t* get(int l, int e) const { return ptr_[l * n_experts_ + e]; }
  bool pinned(int l, int e) const { return pinned_[l * n_experts_ + e] != 0; }
  size_t pinned_bytes() const { return pinned_bytes_; }
  int pinned_count() const { return pinned_count_; }
  double alloc_ms() const { return alloc_ms_; }
  double copy_ms() const { return copy_ms_; }

 private:
  int n_experts_;
  std::vector<const uint8_t*> ptr_;
  std::vector<uint8_t> pinned_;
  std::vector<void*> blocks_;
  size_t pinned_bytes_ = 0;
  int pinned_count_ = 0;
  double alloc_ms_ = 0, copy_ms_ = 0;
};

}  // namespace engine::moe
