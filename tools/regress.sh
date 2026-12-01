#!/bin/bash
# Full regression: unit tests, golden validation, graph==eager, fused==unfused, server (prefix cache), decode/TTFT
# benchmarks. Builds once at the start; sub-steps reuse those binaries (NO_BUILD) so sources can be edited while it
# runs. Usage: bash tools/regress.sh [quick]   (quick: skip the long-prompt TTFT sweep)
D=$(cd "$(dirname "$0")" && pwd)
B=${BUILD_DIR:-$HOME/build/gemma4-engine}
export LD_LIBRARY_PATH=${CUDA_HOME:-$HOME/resume-agent-runtime/cuda}/lib64:/usr/lib/wsl/lib
bash "$D/build.sh" 2>&1 | grep -E "error|warning" || true
export NO_BUILD=1
echo "== unit tests"
"$B/test_gemm" | tail -1
"$B/test_attention" | tail -1
echo "== golden"
bash "$D/validate.sh" 2>&1 | grep -E "experts:|generated|worst"
echo "== graph vs eager"
bash "$D/check_graph.sh"
echo "== server (prefix cache, streaming, CLI agreement)"
bash "$D/test_server.sh" 2>&1 | grep -vE "listening"
echo "== decode / TTFT (held-out prompts)"
bash "$D/bench_decode.sh"
if [ "$1" != "quick" ]; then
  echo "== TTFT vs prompt length"
  bash "$D/bench_ttft.sh" 2>&1 | grep -E "^==|TTFT|streamed"
fi
