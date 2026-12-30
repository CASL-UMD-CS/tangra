#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
# Example: one 2-node AFD server pair (FFN on node 1, attention on node 0) with the G2c codec or the rate controller,
# followed by a single completion request. TEMPLATE -- edit the #SBATCH lines for your cluster.
# Not run in this exact form; the launcher it uses is the one of the evaluated runs with configurable paths. See docs/LAUNCH.md.
# On H3 export TANGRA_SITE_PROFILE=h3 before submitting.
#SBATCH --account=CHANGE_ME
#SBATCH --partition=CHANGE_ME
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
: "${TANGRA_ROOT:?export TANGRA_ROOT=<this repository>}"
: "${PROJ:?export PROJ=<dir with containers/, venv-afd-026/, hf_cache/> (or TANGRA_SITE_ENV)}"
export AFD_TRANSPORT=${AFD_TRANSPORT:-ib}                   # ib | eth
export AFD_MODEL_PATH=${AFD_MODEL_PATH:?local snapshot dir of the model (downloaded beforehand; jobs run offline)}
export AFD_MODEL_KEY=${AFD_MODEL_KEY:?ds_v2_lite | ds16b | qwen3_30b | qwen36_35b | mixtral (selects the cost entry)}
CONFIG=${CONFIG:-rip88}                                     # a preset of tangra/launcher/lib_presets.sh, e.g. rip88 | rip68 | rip66 | tangra | bf16 | fwd8 | dfp8f | dfp8b | rotq | rotqfold (README.md)
source "$TANGRA_ROOT/tangra/launcher/lib_afd_common.sh"
source "$TANGRA_ROOT/tangra/launcher/lib_presets.sh"
OUTDIR=${OUTDIR:-$PWD/results/example_$SLURM_JOB_ID}; mkdir -p "$OUTDIR"
preset_apply "$CONFIG" "$OUTDIR"                             # sets BITS and exports the codec / controller env of CONFIG
afd_launch_pair "$BITS" both "$GRAPH_FLAGS_FULL" "$DBO_ON" "$CONFIG" 8000 29600 0
[ "${READY:-0}" = "1" ] || { echo "server pair not ready; see $OUTDIR/${CONFIG}_{attn,ffn}.log"; afd_kill_pair; exit 1; }
curl -s "http://$HOST:8000/v1/completions" -H 'Content-Type: application/json' \
     -d "{\"model\": \"$AFD_MODEL_PATH\", \"prompt\": \"The capital of France is\", \"max_tokens\": 16, \"temperature\": 0}"
echo
afd_kill_pair
