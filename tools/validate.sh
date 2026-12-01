#!/bin/bash
# Build g4, run the golden prompt with exact-fp32 experts and with the fast quantized experts,
# and compare both against the numpy reference (~/golden/france.npz from tools/reference.py).
set -e
D=$(cd "$(dirname "$0")" && pwd)
BUILD=${BUILD_DIR:-$HOME/build/gemma4-engine}
[ -n "$NO_BUILD" ] || bash "$D/build.sh" g4 2>&1 | grep -E "error|warning" || true
export LD_LIBRARY_PATH=${CUDA_HOME:-$HOME/resume-agent-runtime/cuda}/lib64:/usr/lib/wsl/lib
PY=$HOME/venvs/gemma4/bin/python
for mode in exact fast; do
  echo "================ experts: $mode"
  [ $mode = exact ] && export G4_EXACT_EXPERTS=1 || export G4_EXACT_EXPERTS=0
  "$BUILD/g4" --max-new 2 --dump "$HOME/golden/france_$mode.bin" 2>&1 | grep -E "generated"
  $PY -I "$D/compare_golden.py" "$HOME/golden/france.npz" "$HOME/golden/france_$mode.bin"
done
