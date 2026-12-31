#!/usr/bin/env bash
# Runs all checks that need no GPU. Usage: PROJ=/path/used/in/setup bash scripts/check.sh
set -euo pipefail

: "${PROJ:?Set PROJ to the directory used in scripts/setup.sh}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
SIF=$PROJ/containers/vllm-openai_v0.26.0.sif

apptainer exec --bind "$PWD:$PWD" "$SIF" python3 tests/checks/controller_defaults_check.py
bash tests/checks/preset_env_check.sh
bash tests/checks/default_path_check.sh
echo "All checks passed"
