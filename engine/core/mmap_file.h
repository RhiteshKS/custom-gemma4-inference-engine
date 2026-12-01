#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace engine {

// Read-only memory map of a whole file. `populate` pre-faults every page (MAP_POPULATE) so the
// first inference does not pay page-fault latency; use it for weights that are read every token.
class MappedFile {
 public:
  MappedFile() = default;
  MappedFile(const std::string& path, bool populate);
  ~MappedFile();
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  MappedFile(MappedFile&& o) noexcept { *this = static_cast<MappedFile&&>(o); }
  MappedFile& operator=(MappedFile&& o) noexcept;

  const uint8_t* data() const { return data_; }
  size_t size() const { return size_; }

  // Page-cache hints for a byte range (rounded out to whole pages): start asynchronous read-ahead, or drop the
  // range from this mapping (it is re-read on next access).
  void will_need(size_t offset, size_t len) const;
  void dont_need(size_t offset, size_t len) const;
  // Drops the range from the kernel page cache (posix_fadvise DONTNEED), not just from this mapping.
  void drop_cache(size_t offset, size_t len) const;

 private:
  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
  int fd_ = -1;  // kept open for page-cache hints
};

std::string read_text_file(const std::string& path);

}  // namespace engine
