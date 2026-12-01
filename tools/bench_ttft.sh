#!/bin/bash
# TTFT vs prompt length: builds prompts of ~N tokens from a repeated paragraph and reports the prefill breakdown.
D=$(cd "$(dirname "$0")" && pwd)
[ -n "$NO_BUILD" ] || bash "$D/build.sh" g4 2>&1 | grep -E "error" || true
PARA="The history of computing is a story of abstraction layered on abstraction. Early machines were programmed by rewiring panels; later, stored programs let the same hardware run many tasks. Compilers turned human-readable code into machine instructions, operating systems shared processors among many programs, and networks connected machines into systems larger than any single computer. "
for reps in 1 4 16 40; do
  f=$(mktemp)
  { for i in $(seq 1 $reps); do printf "%s" "$PARA"; done; printf "\n\nSummarize the text above in one sentence."; } > "$f"
  echo "== ~$((reps * 64)) tokens of context"
  bash "$D/g4.sh" --prompt-file "$f" --max-new 1 "$@" 2>&1 | grep -E "^\[prefill\]|TTFT"
  rm -f "$f"
done
