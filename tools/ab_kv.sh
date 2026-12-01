#!/bin/bash
# A/B fp16 vs fp8 KV cache (dev build): golden accuracy, graph == eager, greedy reply agreement on the held-out prompts
# (fp8 vs fp16), server TTFT sweep + decode for each format.
D=$(cd "$(dirname "$0")" && pwd)
export BUILD_DIR=${BUILD_DIR:-$HOME/build/gemma4-dev} NO_BUILD=1
export LD_LIBRARY_PATH=${CUDA_HOME:-$HOME/resume-agent-runtime/cuda}/lib64:/usr/lib/wsl/lib
for fmt in fp16 fp8; do
  [ $fmt = fp8 ] && export G4_KV_FP8=1 || export G4_KV_FP8=0
  echo "######## KV $fmt"
  echo "== golden"
  bash "$D/validate.sh" 2>&1 | grep -E "experts:|generated|worst"
  echo "== graph vs eager"
  bash "$D/check_graph.sh"
  echo "== replies (256 tokens, held-out prompts)"
  PORT=8088
  "$BUILD_DIR/g4-server" --port $PORT > /tmp/g4_kv_$fmt.log 2>&1 &
  SP=$!
  python3 -I "$D/gen_texts.py" "http://127.0.0.1:$PORT" "$D/heldout_prompts.txt" 256 /tmp/kv_$fmt.json
  kill $SP; wait $SP 2>/dev/null
  grep -E "GPU expert cache|ready" /tmp/g4_kv_$fmt.log
  echo "== server TTFT sweep"
  bash "$D/bench_server.sh" | grep -vE "pinned host"
done
echo "######## fp8 vs fp16 replies"
python3 -I "$D/gen_texts.py" --compare /tmp/kv_fp16.json /tmp/kv_fp8.json
