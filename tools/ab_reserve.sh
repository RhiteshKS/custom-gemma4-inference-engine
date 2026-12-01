#!/bin/bash
# A/B the VRAM left free after the expert pool: server TTFT sweep + held-out decode for each reserve (MB).
# Usage: bash tools/ab_reserve.sh [reserve_mb...]   (default: 384 192 128)
D=$(cd "$(dirname "$0")" && pwd)
export BUILD_DIR=${BUILD_DIR:-$HOME/build/gemma4-dev}
for R in ${@:-384 192 128}; do
  echo "######## vram reserve $R MB"
  bash "$D/bench_server.sh" --vram-reserve "$R"
  grep -E "\[chat\]" /tmp/g4_bench_server.log | sed -E 's/.*free VRAM ([0-9]+) MB/\1/' | sort -n | head -1 | sed 's/^/min free VRAM during requests: /;s/$/ MB/'
  NO_BUILD=1 bash "$D/g4.sh" --prompts-file "$D/heldout_prompts.txt" --max-new 128 --vram-reserve "$R" 2>&1 |
    grep -E "^\[" | sed -E 's/.*decode ([0-9.]+) tok.*/\1/' | awk '{s+=$1;n++} END {printf "held-out decode mean %.1f tok/s over %d prompts\n", s/n, n}'
done
