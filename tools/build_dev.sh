#!/bin/bash
# Build into the dev tree (~/build/gemma4-dev) so the baseline binaries in ~/build/gemma4-engine stay untouched for
# A/B comparisons. Usage: bash tools/build_dev.sh [target...]
export BUILD_DIR=$HOME/build/gemma4-dev
exec bash "$(cd "$(dirname "$0")" && pwd)/build.sh" "$@"
