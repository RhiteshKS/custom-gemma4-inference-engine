#!/bin/bash
# Configure + build in WSL. Usage: bash tools/build.sh [target...]
set -e
SRC=$(cd "$(dirname "$0")/.." && pwd)
CUDA=${CUDA_HOME:-$HOME/resume-agent-runtime/cuda}
BUILD=${BUILD_DIR:-$HOME/build/gemma4-engine}
export PATH=$CUDA/bin:$PATH
cmake -S "$SRC" -B "$BUILD" -DCMAKE_CUDA_COMPILER="$CUDA/bin/nvcc" \
  -DCUDAToolkit_ROOT="$CUDA" -DCMAKE_CUDA_HOST_COMPILER=g++-13 -DCMAKE_CXX_COMPILER=g++-13 > /dev/null
if [ $# -gt 0 ]; then
  cmake --build "$BUILD" -j 16 --target "$@"
else
  cmake --build "$BUILD" -j 16
fi
