#!/bin/bash
# Fused decode kernels must generate the same greedy tokens as the unfused chain (graph path), and A/B their speed.
D=$(cd "$(dirname "$0")" && pwd)
fail=0
while IFS= read -r p; do
  [ -z "$p" ] && continue
  a=$(bash "$D/g4.sh" --prompt "$p" --max-new 96 2>&1 >/dev/null | grep "generated ids")
  b=$(bash "$D/g4.sh" --prompt "$p" --max-new 96 --no-fuse 2>&1 >/dev/null | grep "generated ids")
  if [ "$a" == "$b" ]; then echo "SAME  | ${p:0:60}"; else echo "DIFF  | ${p:0:60}"; echo " fused:   $a"; echo " unfused: $b"; fail=1; fi
done < <(head -n 3 "$D/heldout_prompts.txt")
echo "== speed A/B (alternating)"
for r in 1 2; do
  for f in "" "--no-fuse"; do
    echo "-- ${f:-fused}"
    # columns: [i] n+m tokens ttft <ms> ms decode <tok/s> tok/s
    bash "$D/g4.sh" --prompts-file "$D/heldout_prompts.txt" --max-new 128 $f 2>&1 | grep -E "^\[[0-9]" |
      awk '{t += $5; d += $8; n++; printf "%s/%s ", $5, $8} END {printf "| mean ttft %.0f ms, decode %.1f tok/s\n", t/n, d/n}'
  done
done
exit $fail
