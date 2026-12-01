#!/bin/bash
# Start g4-server from BUILD_DIR (default: baseline build), run bench_server.py, stop the server.
# Usage: BUILD_DIR=... bash tools/bench_server.sh [extra server args]
D=$(cd "$(dirname "$0")" && pwd)
B=${BUILD_DIR:-$HOME/build/gemma4-engine}
export LD_LIBRARY_PATH=${CUDA_HOME:-$HOME/resume-agent-runtime/cuda}/lib64:/usr/lib/wsl/lib
PORT=${PORT:-8086}
"$B/g4-server" --port "$PORT" "$@" > /tmp/g4_bench_server.log 2>&1 &
SP=$!
python3 -I "$D/bench_server.py" "http://127.0.0.1:$PORT" "${REPS:-3}"
kill $SP 2>/dev/null
wait $SP 2>/dev/null
grep -E "GPU expert cache|pinned host|ready|free VRAM" /tmp/g4_bench_server.log
