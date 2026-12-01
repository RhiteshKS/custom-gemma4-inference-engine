#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace g4 {

// Gemma-4 BPE tokenizer, loaded from tokenizer.bin (tools/convert.py). Mirrors tools/tokenizer.py exactly:
// special tokens split first, " " -> U+2581, ranked BPE merges over each whole segment, <0xXX> byte fallback.
class Tokenizer {
 public:
  explicit Tokenizer(const std::string& path);

  std::vector<int> encode(const std::string& text) const;
  std::string decode(const std::vector<int>& ids) const;
  // Streaming decode: returns the text completed by appending `id` (holds back incomplete UTF-8 byte runs).
  std::string decode_piece(int id, std::string& pending_bytes) const;

  static std::string chat_prompt(const std::string& user, const std::string& system = "");

 private:
  void bpe(const std::string& text, std::vector<int>& out) const;

  std::vector<std::string> pieces_;
  std::unordered_map<std::string, int> vocab_;
  std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> merges_;  // (left<<32|right) -> (rank, merged)
  std::vector<std::pair<std::string, int>> specials_;                    // longest first
  int byte_ids_[256];
  std::vector<int16_t> byte_of_;  // id -> byte value for <0xXX> tokens, else -1
};

}  // namespace g4
