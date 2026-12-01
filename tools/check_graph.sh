#!/bin/bash
# The graph path must generate exactly the same greedy tokens as the (validated) eager path.
D=$(cd "$(dirname "$0")" && pwd)
fail=0
while IFS= read -r p; do
  [ -z "$p" ] && continue
  a=$(bash "$D/g4.sh" --prompt "$p" --max-new 96 2>&1 >/dev/null | grep "generated ids")
  b=$(bash "$D/g4.sh" --prompt "$p" --max-new 96 --no-graph 2>&1 >/dev/null | grep "generated ids")
  if [ "$a" == "$b" ]; then echo "SAME  | ${p:0:60}"; else echo "DIFF  | ${p:0:60}"; echo " graph: $a"; echo " eager: $b"; fail=1; fi
done < <(head -n 3 "$D/heldout_prompts.txt")
exit $fail
