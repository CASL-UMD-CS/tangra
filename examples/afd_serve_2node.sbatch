#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
# Example: one 2-node AFD server pair (FFN on node 1, attention on node 0) with the G2c codec or the rate controller,
# followed by a single completion request. TEMPLATE -- edit the #SBATCH lines for your cluster.
# Layout: 1 attention GPU and 1 FFN GPU, unless AFD_{ATTN,FFN}_{DP,TP} are set. KEEP_RUNNING=1: keep serving after the request.
# The launcher is the one of the evaluated runs with configurable paths. See docs/LAUNCH.md; tested layout: README.md.
# On a RoCE cluster export TANGRA_SITE_PROFILE=h1, on H3 TANGRA_SITE_PROFILE=h3, before submitting. Run `mkdir -p logs` first.
#SBATCH --account=CHANGE_ME
#SBATCH --partition=CHANGE_ME
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
export TANGRA_ROOT=${TANGRA_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository, or export TANGRA_ROOT
[ -f "$TANGRA_ROOT/tangra/launcher/lib_afd_common.sh" ] || { echo "$TANGRA_ROOT is not the Tangra repository: submit from it, or export TANGRA_ROOT"; exit 1; }
[ -n "${PROJ:-}${TANGRA_SITE_ENV:-}" ] || { echo "export PROJ=<dir with containers/, venv-afd-026/, hf_cache/>, or TANGRA_SITE_ENV=<file that sets it>"; exit 1; }
export AFD_TRANSPORT=${AFD_TRANSPORT:-ib}                   # ib | eth
# Model: DeepSeek-V2-Lite from the model cache by default. For another one export AFD_MODEL_PATH=<its local snapshot dir> (downloaded
# beforehand; jobs run offline) and AFD_MODEL_KEY=ds_v2_lite | ds16b | qwen3_30b | qwen36_35b | mixtral (selects the cost entry).
[ -z "${AFD_MODEL_PATH:-}" ] || export AFD_MODEL_KEY=${AFD_MODEL_KEY:?needed with AFD_MODEL_PATH: ds_v2_lite | ds16b | qwen3_30b | qwen36_35b | mixtral}
HTTP_PORT=${HTTP_PORT:-8000} AFD_PORT=${AFD_PORT:-29600}      # change them if another job on the same nodes uses these ports
CONFIG=${CONFIG:-rip88}                                     # a preset of tangra/launcher/lib_presets.sh, e.g. rip88 | rip68 | rip66 | tangra | bf16 | fwd8 | dfp8f | dfp8b | rotq | rotqfold (README.md)
source "$TANGRA_ROOT/tangra/launcher/lib_afd_common.sh"
source "$TANGRA_ROOT/tangra/launcher/lib_presets.sh"
export AFD_MODEL_PATH=$MODEL_PATH
[ -d "$AFD_MODEL_PATH" ] || { echo "model not found ('$AFD_MODEL_PATH'): download it into $HF_HOME, or export AFD_MODEL_PATH"; exit 1; }
# Layout: attention / FFN GPUs = DP x TP of each role (docs/LAUNCH.md); --gres must match.
AFD_ATTN_DP=${AFD_ATTN_DP:-1} AFD_ATTN_TP=${AFD_ATTN_TP:-1} AFD_FFN_DP=${AFD_FFN_DP:-1} AFD_FFN_TP=${AFD_FFN_TP:-1}
source "$TANGRA_ROOT/tangra/launcher/lib_afd_topo.sh"
OUTDIR=${OUTDIR:-$PWD/results/example_$SLURM_JOB_ID}; mkdir -p "$OUTDIR"
preset_apply "$CONFIG" "$OUTDIR"                             # sets BITS and exports the codec / controller env of CONFIG
afd_launch_topo "$BITS" both "$GRAPH_FLAGS_FULL" "$DBO_ON" "$CONFIG" "$HTTP_PORT" "$AFD_PORT" 0
[ "${READY:-0}" = "1" ] || { echo "server pair not ready; see $OUTDIR/${CONFIG}_{attn,ffn}.log"; afd_kill_pair; exit 1; }
curl -s "http://$HOST:$HTTP_PORT/v1/completions" -H 'Content-Type: application/json' \
     -d "{\"model\": \"$AFD_MODEL_PATH\", \"prompt\": \"The capital of France is\", \"max_tokens\": 16, \"temperature\": 0}"
echo
if [ "${KEEP_RUNNING:-0}" = 1 ]; then
    echo "Serving at http://$HOST:$HTTP_PORT until the job ends. Stop it with: scancel $SLURM_JOB_ID"
    wait -n "$ATTN_SRUN_PID" "$FFN_SRUN_PID"
    echo "a server stopped; see $OUTDIR/${CONFIG}_{attn,ffn}.log"
fi
afd_kill_pair
