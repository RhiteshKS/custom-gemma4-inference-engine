#!/bin/bash
# Decode/TTFT benchmark on the held-out prompts (not used for expert calibration).
# Usage: bash tools/bench_decode.sh [extra g4 args, e.g. --no-graph]
D=$(cd "$(dirname "$0")" && pwd)
[ -n "$NO_BUILD" ] || bash "$D/build.sh" g4 2>&1 | grep -E "error" || true
bash "$D/g4.sh" --prompts-file "$D/heldout_prompts.txt" --max-new 128 "$@" 2>&1 | grep -E "^\[|cache|error|failed"
