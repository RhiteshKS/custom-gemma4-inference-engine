#!/bin/bash
# Re-measure the machine: GPU probe + CPU DRAM bandwidth. Run plugged in.
set -e
D=$(cd "$(dirname "$0")" && pwd)
BUILD=${BUILD_DIR:-$HOME/build/gemma4-engine}
bash "$D/build.sh" probe cpubw > /dev/null
export LD_LIBRARY_PATH=${CUDA_HOME:-$HOME/resume-agent-runtime/cuda}/lib64:/usr/lib/wsl/lib
timeout 240 "$BUILD/probe"
for t in 8 12 16 24; do "$BUILD/cpubw" $t; done
