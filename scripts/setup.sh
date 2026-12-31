#!/usr/bin/env bash
# Pulls the vLLM container and installs afd-plugin on top of it, both under $PROJ.
# Usage: PROJ=/path/with/space bash scripts/setup.sh
# Finished steps are skipped, so the script can be run again after a failure.
set -euo pipefail

: "${PROJ:?Set PROJ to a directory with space for the container and the model}"
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SIF=$PROJ/containers/vllm-openai_v0.26.0.sif
VENV=$PROJ/venv-afd-026
AFD_COMMIT=205bd770113aee7c9c098c55068ca2ce7c766d9c

command -v apptainer >/dev/null || { echo "Apptainer was not found. Install or load it first." >&2; exit 1; }
mkdir -p "$PROJ/containers" "$PROJ/hf_cache" "$ROOT/logs"

# The download cache would go to the home directory by default. The container is unpacked in APPTAINER_TMPDIR (default /tmp):
# use a local disk, because some network file systems reject file names in the container.
export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$PROJ/apptainer_cache}
# Limit the memory of the packing step; its default, a quarter of the machine's memory, can exceed a login node's per-user limit.
# (`apptainer pull` ignores this setting, so the container is made with `apptainer build`.)
export APPTAINER_MKSQUASHFS_ARGS=${APPTAINER_MKSQUASHFS_ARGS:--mem 1G}
mkdir -p "$APPTAINER_CACHEDIR"

echo "[1/3] vLLM container"
[ -f "$SIF" ] || apptainer build "$SIF" docker://vllm/vllm-openai:v0.26.0

echo "[2/3] afd-plugin"
[ -d "$PROJ/afd-plugin/.git" ] || git clone https://github.com/vllm-project/afd-plugin.git "$PROJ/afd-plugin"
git -C "$PROJ/afd-plugin" checkout --quiet "$AFD_COMMIT"

echo "[3/3] Python environment"
[ -x "$VENV/bin/pip" ] || apptainer exec --bind "$PROJ:$PROJ" "$SIF" python3 -m venv --system-site-packages "$VENV"
apptainer exec --bind "$PROJ:$PROJ" "$SIF" env SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_AFD_PLUGIN=0.0.0+local \
    "$VENV/bin/pip" install --no-deps -e "$PROJ/afd-plugin"
sed "1s|.*|#!$VENV/bin/python3|" "$ROOT/configs/container/vllm-cli-wrapper" > "$VENV/bin/vllm"
chmod +x "$VENV/bin/vllm"

echo "Setup finished in $PROJ. You can delete the download cache: $APPTAINER_CACHEDIR"
