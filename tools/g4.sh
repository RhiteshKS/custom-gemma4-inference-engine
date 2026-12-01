#!/bin/bash
# Run the engine binary with the right library path. Usage: bash tools/g4.sh [g4 args...]
export LD_LIBRARY_PATH=${CUDA_HOME:-$HOME/resume-agent-runtime/cuda}/lib64:/usr/lib/wsl/lib
exec "${BUILD_DIR:-$HOME/build/gemma4-engine}/g4" "$@"
