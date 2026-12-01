#!/bin/bash
# Starts g4-server, runs tools/server_test.py against it (turn-1 text must match the CLI), stops the server.
D=$(cd "$(dirname "$0")" && pwd)
B=${BUILD_DIR:-$HOME/build/gemma4-engine}
export LD_LIBRARY_PATH=${CUDA_HOME:-$HOME/resume-agent-runtime/cuda}/lib64:/usr/lib/wsl/lib
PORT=${PORT:-8085}
# reference: the CLI's greedy answer to the same first question
"$B/g4" --prompt "Explain what a mutex is in two sentences." --max-new 96 2>/dev/null > /tmp/g4_turn1.txt
"$B/g4-server" --port "$PORT" > /tmp/g4_server.log 2>&1 &
SP=$!
python3 -I "$D/server_test.py" "http://127.0.0.1:$PORT" /tmp/g4_turn1.txt
rc=$?
kill $SP 2>/dev/null
wait $SP 2>/dev/null
grep -E "ready|listening|error" /tmp/g4_server.log
exit $rc
