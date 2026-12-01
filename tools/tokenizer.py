"""Reference Gemma-4 tokenizer (pure Python), written from tokenizer.json's declared pipeline:

  1. split out special/added tokens (literal match, longest first)
  2. normalizer: " " -> "▁"
  3. pre-tokenizer: Split on " " -- a no-op after step 2, so BPE runs over each whole text segment
  4. BPE with ranked merges; characters missing from the vocab fall back to <0xXX> byte tokens
  decode: tokens -> strings, "▁" -> " ", consecutive <0xXX> bytes are re-assembled as UTF-8

The C++ tokenizer must reproduce this exactly; tests compare the two.
"""
import heapq
import json
import re


class Tokenizer:
    def __init__(self, tokenizer_json_path):
        t = json.load(open(tokenizer_json_path, encoding="utf-8"))
        m = t["model"]
        assert m["type"] == "BPE" and m["byte_fallback"]
        self.vocab = m["vocab"]
        self.id_to_tok = [None] * len(self.vocab)
        for s, i in self.vocab.items():
            self.id_to_tok[i] = s
        # merge rank keyed by (left_id, right_id) -> (rank, merged_id)
        self.merges = {}
        for rank, pair in enumerate(m["merges"]):
            a, b = pair if isinstance(pair, list) else pair.split(" ", 1)
            ia, ib, im = self.vocab.get(a), self.vocab.get(b), self.vocab.get(a + b)
            if ia is not None and ib is not None and im is not None:
                self.merges[(ia, ib)] = (rank, im)
        self.special = {a["content"]: a["id"] for a in t["added_tokens"]}
        pat = "|".join(re.escape(s) for s in sorted(self.special, key=len, reverse=True))
        self.special_re = re.compile(f"({pat})")
        self.byte_ids = [self.vocab[f"<0x{b:02X}>"] for b in range(256)]
        self.bos_id = self.special["<bos>"]

    # ---- encode ----
    def _bpe(self, text):
        syms = []
        for ch in text:
            i = self.vocab.get(ch)
            if i is not None:
                syms.append(i)
            else:
                syms.extend(self.byte_ids[b] for b in ch.encode("utf-8"))
        n = len(syms)
        if n < 2:
            return syms
        # doubly linked list over symbols + heap of candidate merges (rank, left_pos, left_id, right_id)
        prev = list(range(-1, n - 1))
        nxt = list(range(1, n + 1))
        nxt[-1] = -1
        alive = [True] * n
        heap = []

        def push(i):
            j = nxt[i]
            if j != -1:
                r = self.merges.get((syms[i], syms[j]))
                if r is not None:
                    heapq.heappush(heap, (r[0], i, syms[i], syms[j], r[1]))

        for i in range(n - 1):
            push(i)
        while heap:
            rank, i, a, b, merged = heapq.heappop(heap)
            j = nxt[i] if alive[i] else -1
            if j == -1 or syms[i] != a or syms[j] != b:
                continue  # stale entry
            syms[i] = merged
            alive[j] = False
            nxt[i] = nxt[j]
            if nxt[j] != -1:
                prev[nxt[j]] = i
            if prev[i] != -1:
                push(prev[i])
            push(i)
        out, i = [], 0
        while i != -1:
            out.append(syms[i])
            i = nxt[i]
        return out

    def encode(self, text, add_bos=False):
        ids = [self.bos_id] if add_bos else []
        for part in self.special_re.split(text):
            if not part:
                continue
            if part in self.special:
                ids.append(self.special[part])
            else:
                ids.extend(self._bpe(part.replace(" ", "▁")))
        return ids

    # ---- decode ----
    def decode(self, ids):
        out, pending = [], bytearray()
        for i in ids:
            s = self.id_to_tok[i]
            if len(s) == 6 and s.startswith("<0x") and s.endswith(">"):
                pending.append(int(s[3:5], 16))
                continue
            if pending:
                out.append(pending.decode("utf-8", errors="replace"))
                pending = bytearray()
            out.append(s.replace("▁", " "))
        if pending:
            out.append(pending.decode("utf-8", errors="replace"))
        return "".join(out)


def chat_prompt(user_message, system=None):
    """Gemma-4 chat template, thinking disabled, single user turn."""
    s = "<bos>"
    if system:
        s += "<|turn>system\n" + system.strip() + "<turn|>\n"
    s += "<|turn>user\n" + user_message.strip() + "<turn|>\n"
    s += "<|turn>model\n<|channel>thought\n<channel|>"
    return s
