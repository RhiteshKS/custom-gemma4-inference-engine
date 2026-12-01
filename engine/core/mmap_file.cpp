#include "engine/core/mmap_file.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace engine {

MappedFile::MappedFile(const std::string& path, bool populate) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("cannot open " + path);
  struct stat st{};
  ::fstat(fd, &st);
  size_ = static_cast<size_t>(st.st_size);
  int flags = MAP_PRIVATE | (populate ? MAP_POPULATE : 0);
  void* p = ::mmap(nullptr, size_, PROT_READ, flags, fd, 0);
  if (p == MAP_FAILED) {
    ::close(fd);
    throw std::runtime_error("mmap failed for " + path);
  }
  fd_ = fd;
  ::madvise(p, size_, MADV_HUGEPAGE);
  data_ = static_cast<const uint8_t*>(p);
}

static void advise(const uint8_t* base, size_t size, size_t offset, size_t len, int advice) {
  const size_t page = 4096;
  size_t a = offset / page * page, b = std::min(size, (offset + len + page - 1) / page * page);
  if (b > a) ::madvise(const_cast<uint8_t*>(base) + a, b - a, advice);
}

void MappedFile::will_need(size_t offset, size_t len) const { advise(data_, size_, offset, len, MADV_WILLNEED); }
void MappedFile::dont_need(size_t offset, size_t len) const { advise(data_, size_, offset, len, MADV_DONTNEED); }

void MappedFile::drop_cache(size_t offset, size_t len) const {
  advise(data_, size_, offset, len, MADV_DONTNEED);
  if (fd_ >= 0) ::posix_fadvise(fd_, static_cast<off_t>(offset), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
}

MappedFile::~MappedFile() {
  if (data_) ::munmap(const_cast<uint8_t*>(data_), size_);
  if (fd_ >= 0) ::close(fd_);
}

MappedFile& MappedFile::operator=(MappedFile&& o) noexcept {
  if (this != &o) {
    if (data_) ::munmap(const_cast<uint8_t*>(data_), size_);
    if (fd_ >= 0) ::close(fd_);
    data_ = o.data_;
    size_ = o.size_;
    fd_ = o.fd_;
    o.data_ = nullptr;
    o.size_ = 0;
    o.fd_ = -1;
  }
  return *this;
}

std::string read_text_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

}  // namespace engine
