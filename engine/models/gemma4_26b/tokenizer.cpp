#include "engine/models/gemma4_26b/tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <queue>
#include <stdexcept>

#include "engine/core/mmap_file.h"

namespace g4 {

static const char kSpaceMark[] = "\xE2\x96\x81";  // U+2581

Tokenizer::Tokenizer(const std::string& path) {
  engine::MappedFile f(path, false);
  const uint8_t* p = f.data();
  auto u32 = [&]() { uint32_t v; std::memcpy(&v, p, 4); p += 4; return v; };
  uint32_t nv = u32();
  pieces_.resize(nv);
  byte_of_.assign(nv, -1);
  for (uint32_t i = 0; i < nv; i++) {
    uint32_t len = u32();
    pieces_[i].assign(reinterpret_cast<const char*>(p), len);
    p += len;
    vocab_.emplace(pieces_[i], static_cast<int>(i));
    const std::string& s = pieces_[i];
    if (s.size() == 6 && s.compare(0, 3, "<0x") == 0 && s[5] == '>') byte_of_[i] = static_cast<int16_t>(std::stoi(s.substr(3, 2), nullptr, 16));
  }
  uint32_t nm = u32();
  merges_.reserve(nm * 2);
  for (uint32_t r = 0; r < nm; r++) {
    uint32_t a = u32(), b = u32(), m = u32();
    merges_.emplace((uint64_t(a) << 32) | b, std::make_pair(r, m));
  }
  uint32_t ns = u32();
  for (uint32_t i = 0; i < ns; i++) {
    uint32_t id = u32(), len = u32();
    specials_.emplace_back(std::string(reinterpret_cast<const char*>(p), len), static_cast<int>(id));
    p += len;
  }
  std::sort(specials_.begin(), specials_.end(), [](auto& a, auto& b) { return a.first.size() > b.first.size(); });
  for (int b = 0; b < 256; b++) {
    char name[8];
    std::snprintf(name, sizeof(name), "<0x%02X>", b);
    byte_ids_[b] = vocab_.at(name);
  }
}

static int utf8_len(unsigned char c) {
  if (c < 0x80) return 1;
  if ((c >> 5) == 0x6) return 2;
  if ((c >> 4) == 0xE) return 3;
  if ((c >> 3) == 0x1E) return 4;
  return 1;
}

void Tokenizer::bpe(const std::string& raw, std::vector<int>& out) const {
  // normalise: " " -> U+2581
  std::string text;
  text.reserve(raw.size() * 2);
  for (char c : raw) {
    if (c == ' ') text += kSpaceMark; else text += c;
  }
  std::vector<int> sym;
  for (size_t i = 0; i < text.size();) {
    int n = utf8_len(static_cast<unsigned char>(text[i]));
    if (i + n > text.size()) n = 1;
    auto it = vocab_.find(text.substr(i, n));
    if (it != vocab_.end()) {
      sym.push_back(it->second);
    } else {
      for (int k = 0; k < n; k++) sym.push_back(byte_ids_[static_cast<unsigned char>(text[i + k])]);
    }
    i += n;
  }
  const int n = static_cast<int>(sym.size());
  if (n < 2) { out.insert(out.end(), sym.begin(), sym.end()); return; }
  std::vector<int> nxt(n), prv(n);
  std::vector<char> alive(n, 1);
  for (int i = 0; i < n; i++) { nxt[i] = i + 1 < n ? i + 1 : -1; prv[i] = i - 1; }
  struct Cand { uint32_t rank; int pos; int a, b; uint32_t merged; };
  auto cmp = [](const Cand& x, const Cand& y) { return x.rank > y.rank || (x.rank == y.rank && x.pos > y.pos); };
  std::priority_queue<Cand, std::vector<Cand>, decltype(cmp)> heap(cmp);
  auto push = [&](int i) {
    int j = nxt[i];
    if (j < 0) return;
    auto it = merges_.find((uint64_t(uint32_t(sym[i])) << 32) | uint32_t(sym[j]));
    if (it != merges_.end()) heap.push({it->second.first, i, sym[i], sym[j], it->second.second});
  };
  for (int i = 0; i + 1 < n; i++) push(i);
  while (!heap.empty()) {
    Cand c = heap.top();
    heap.pop();
    if (!alive[c.pos]) continue;
    int j = nxt[c.pos];
    if (j < 0 || sym[c.pos] != c.a || sym[j] != c.b) continue;
    sym[c.pos] = static_cast<int>(c.merged);
    alive[j] = 0;
    nxt[c.pos] = nxt[j];
    if (nxt[j] >= 0) prv[nxt[j]] = c.pos;
    if (prv[c.pos] >= 0) push(prv[c.pos]);
    push(c.pos);
  }
  for (int i = 0; i >= 0; i = nxt[i]) out.push_back(sym[i]);
}

std::vector<int> Tokenizer::encode(const std::string& text) const {
  std::vector<int> out;
  size_t start = 0, i = 0;
  while (i < text.size()) {
    bool matched = false;
    for (const auto& [s, id] : specials_) {
      if (text.compare(i, s.size(), s) == 0) {
        if (i > start) bpe(text.substr(start, i - start), out);
        out.push_back(id);
        i += s.size();
        start = i;
        matched = true;
        break;
      }
    }
    if (!matched) i++;
  }
  if (start < text.size()) bpe(text.substr(start), out);
  return out;
}

std::string Tokenizer::decode_piece(int id, std::string& pending) const {
  if (byte_of_[id] >= 0) {
    pending += static_cast<char>(byte_of_[id]);
    // emit once the pending bytes form complete UTF-8 characters
    size_t i = 0;
    while (i < pending.size()) {
      int n = utf8_len(static_cast<unsigned char>(pending[i]));
      if (i + n > pending.size()) return "";
      i += n;
    }
    std::string out;
    out.swap(pending);
    return out;
  }
  std::string out;
  out.swap(pending);
  const std::string& s = pieces_[id];
  for (size_t i = 0; i < s.size();) {
    if (s.compare(i, 3, kSpaceMark) == 0) { out += ' '; i += 3; } else { out += s[i++]; }
  }
  return out;
}

std::string Tokenizer::decode(const std::vector<int>& ids) const {
  std::string out, pending;
  for (int id : ids) out += decode_piece(id, pending);
  return out + pending;
}

std::string Tokenizer::chat_prompt(const std::string& user, const std::string& system) {
  auto trim = [](const std::string& s) {
    size_t a = s.find_first_not_of(" \t\n\r"), b = s.find_last_not_of(" \t\n\r");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
  };
  std::string p = "<bos>";
  if (!system.empty()) p += "<|turn>system\n" + trim(system) + "<turn|>\n";
  p += "<|turn>user\n" + trim(user) + "<turn|>\n";
  p += "<|turn>model\n<|channel>thought\n<channel|>";
  return p;
}

}  // namespace g4
