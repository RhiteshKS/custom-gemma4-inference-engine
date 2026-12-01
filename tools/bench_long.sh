#!/bin/bash
# Global K=V cache layouts end to end: for each mode and context length, a fresh g4-server sized for that context
# (--ctx N + 320: the expert cache gets whatever VRAM the KV cache leaves), one long prompt, 128 greedy tokens.
# Records TTFT, decode tok/s, KV / expert / free VRAM, peak host RSS, reply text (compared with mode 0 afterwards).
# Usage: [SERVER_ARGS="..."] bash tools/bench_long.sh [modes] [lengths]     results: /tmp/bench_long.jsonl
D=$(cd "$(dirname "$0")" && pwd)
B=${BUILD_DIR:-$HOME/build/gemma4-dev}
export LD_LIBRARY_PATH=${CUDA_HOME:-$HOME/resume-agent-runtime/cuda}/lib64:/usr/lib/wsl/lib
MODES=${1:-"0 1 2"}
LENS=${2:-"128 1024 4096 8192 16384 32768 65536"}
OUT=/tmp/bench_long.jsonl
: > $OUT
PORT=8089
for n in $LENS; do
  for m in $MODES; do
    reps=1; [ $n -le 8192 ] && reps=2
    "$B/g4-server" --port $PORT --ctx $((n + 320)) --global-kv $m ${SERVER_ARGS:-} > /tmp/g4_long.log 2>&1 &
    SP=$!
    res=$(SERVER_PID=$SP python3 -I "$D/bench_long.py" "http://127.0.0.1:$PORT" $n $reps ${MAX:-128})
    kill $SP; wait $SP 2>/dev/null
    kv=$(grep -oE "KV cache: local [0-9]+ MB \+ global [0-9]+ MB" /tmp/g4_long.log | grep -oE "global [0-9]+" | grep -oE "[0-9]+")
    ex=$(grep -oE "GPU expert cache: [0-9]+" /tmp/g4_long.log | grep -oE "[0-9]+$")
    hit=$(grep -oE "expected hit rate [0-9.]+%" /tmp/g4_long.log | grep -oE "[0-9.]+%")
    echo "{\"mode\":$m,\"global_kv_mb\":${kv:-0},\"gpu_experts\":${ex:-0},\"hit\":\"$hit\",\"run\":$res}" >> $OUT
    python3 -I - "$m" "$res" "$kv" "$ex" "$hit" <<'EOF'
import json, sys
m, r, kv, ex, hit = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
print(f"mode {m}  ctx {r['prompt_tokens']:6d}  global KV {kv:>5} MB  experts {ex} ({hit})  TTFT {r['ttft_ms']:9.0f} ms "
      f"{r['ttft_runs']}  decode {r['decode_tok_s']:5.1f} tok/s  peak RSS {r['peak_rss_gb']:.2f} GB", flush=True)
EOF
    grep -iE "error|failed" /tmp/g4_long.log | head -3
  done
done
echo "== replies vs mode 0 (same context)"
python3 -I - $OUT <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
base = {r["run"]["target"]: r["run"]["text"] for r in rows if r["mode"] == 0}
for r in rows:
    if r["mode"] == 0 or r["run"]["target"] not in base:
        continue
    a, b = base[r["run"]["target"]], r["run"]["text"]
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    print(f"ctx {r['run']['target']:6d} mode {r['mode']}: identical {n}/{len(a)} chars{'  (same reply)' if a == b else ''}")
EOF
