# Tangra

Tangra is a serving system for mixture-of-experts (MoE) models under attention–FFN disaggregation (AFD), where attention and
the FFN experts run on separate GPU pools and every MoE layer sends activations to the FFN GPUs and expert outputs back.
Tangra compresses both directions of that transfer and can choose the precision of each direction at every step.

It has two parts:
- **Riptide, the codec.** Hadamard rotation plus per-token integer quantization (8 or 6 bits) in Triton, with
  - separate precisions for the forward (attention to FFN) and return (FFN to attention) directions;
  - the attention-side encode fused into the residual-add + RMSNorm kernel;
  - the inverse rotation folded once into the router and expert weights, so the precision can change between steps without
    reloading weights. The uncompressed mode of the controller therefore sends rotated BF16 ("16/16").
- **The rate controller (v4).** For each kind of step (decode-only or mixed, by batch size) it learns which mode
  (forward/return precision pair: 16/16, 8/8, 6/8, 6/6) is fastest, and keeps the average calibrated quality cost within a
  budget (default 0.11).

Tangra runs on vLLM 0.26.0 with [afd-plugin](https://github.com/vllm-project/afd-plugin) (commit 205bd77). It patches both at
import time and does not modify their files.

## Requirements and supported setups
- **Hardware:** Linux nodes with NVIDIA GPUs, and a Slurm cluster. The launcher starts one server pair on two nodes (attention
  on one, FFN on the other) and connects them with NCCL over InfiniBand (`AFD_TRANSPORT=ib`, default) or Ethernet
  (`AFD_TRANSPORT=eth`).
  - Evaluated platforms (named as in the paper): H1 (A6000, RoCE), H2 (A100, InfiniBand), H3 (H100, InfiniBand). H3 needs the
    site profile `h3` (`TANGRA_SITE_PROFILE=h3`, `configs/site/h3.sh`).
  - DeepEP-8 and DeepEP-8/8 need GPUs with FP8 support (compute capability 8.9 or higher, e.g. H100).
- **Software:**
  - Apptainer (used: 1.3.6), to run the `vllm/vllm-openai:v0.26.0` image. The image contains vLLM 0.26.0, torch 2.11.0,
    CUDA 13.0, NCCL 2.28.9, triton 3.6.0 and Python 3.12, which runs the servers.
  - afd-plugin at commit 205bd770113aee7c9c098c55068ca2ce7c766d9c, installed into a venv on top of the image (Install, below).
  - Python 3.8 or newer for running Tangra's Python files outside the image (e.g. the CPU checks).
- **Models:** DeepSeek-V2-Lite, DeepSeek-MoE-16B, Qwen3-30B-A3B, Qwen3.6-35B-A3B, Mixtral-8x7B (through
  `tangra/afd/afd_mixtral.py`). The codec kernels support hidden size 2048 and 4096 only.
- **Layouts:** one node per role; within a role either DP1 x TPn or DPn x TP1 (DP > 1 with TP > 1 makes vLLM enable
  sequence-parallel MoE, which afd-plugin rejects), and at least as many attention ranks as FFN ranks. `afd_launch_pair`
  starts 2A2F-TP (DP1 x TP2 on each side); `afd_launch_topo` starts other layouts, e.g. 4A4F-TP, 4A2F, 4A1F-DP
  (`docs/LAUNCH.md`).

## Install
Full instructions: `docs/SETUP.md`. In short, with `PROJ` a directory of your choice:
```bash
git clone <this repository> tangra && cd tangra
apptainer pull $PROJ/containers/vllm-openai_v0.26.0.sif docker://vllm/vllm-openai:v0.26.0   # (1)
SIF=$PROJ/containers/vllm-openai_v0.26.0.sif
git clone https://github.com/vllm-project/afd-plugin.git $PROJ/afd-plugin
git -C $PROJ/afd-plugin checkout 205bd770113aee7c9c098c55068ca2ce7c766d9c
apptainer exec --bind $PROJ:$PROJ $SIF python3 -m venv --system-site-packages $PROJ/venv-afd-026
apptainer exec --bind $PROJ:$PROJ $SIF env SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_AFD_PLUGIN=0.0.0+local \
    $PROJ/venv-afd-026/bin/pip install --no-deps -e $PROJ/afd-plugin
sed "1s|.*|#!$PROJ/venv-afd-026/bin/python3|" configs/container/vllm-cli-wrapper > $PROJ/venv-afd-026/bin/vllm
chmod +x $PROJ/venv-afd-026/bin/vllm
```
Download the models into `$PROJ/hf_cache` (`HF_HOME`) before starting servers; the servers run offline.

(1) Not run in the release check: the check reused an existing copy of this image. Every other line above was run on a
login node (no GPU) in a fresh clone.

## Starting a server
`examples/afd_serve_2node.sbatch` starts one server pair (2 nodes, 2 GPUs each: attention DP1 x TP2, FFN DP1 x TP2), sends
one completion request and stops. Edit its `#SBATCH` lines for your cluster, then:
```bash
export TANGRA_ROOT=$PWD PROJ=<dir with containers/, venv-afd-026/, hf_cache/>
export AFD_MODEL_PATH=$PROJ/hf_cache/hub/models--deepseek-ai--DeepSeek-V2-Lite/snapshots/<rev>/ AFD_MODEL_KEY=ds_v2_lite
CONFIG=rip88 sbatch examples/afd_serve_2node.sbatch        # (2)
```
(2) **Needs GPUs. Not run on this repository layout.** The presets themselves are checked on CPU
(`tests/checks/preset_env_check.sh`, below).

`CONFIG` selects a preset of `tangra/launcher/lib_presets.sh`:

| Method | `CONFIG` | What is sent forward / back |
|---|---|---|
| Riptide-8/8 (fixed precision) | `rip88` | INT8 / INT8 |
| Riptide-6/8 (fixed precision) | `rip68` | INT6 / INT8 |
| Riptide-6/6 (fixed precision) | `rip66` | INT6 / INT6 |
| Tangra with the rate controller | `tangra` | per step: rotated BF16, 8/8, 6/8 or 6/6; budget 0.11. `rc_b<B>` = budget B, `rc_m<k>` = mode k fixed |
| Uncompressed BF16 | `bf16` | BF16 / BF16, no codec |
| Fwd-8 | `fwd8` | INT8 (Riptide's forward codec) / BF16 |
| DeepEP-8 | `dfp8f` | FP8 (DeepEP's cast) / BF16. H3 only |
| DeepEP-8/8 | `dfp8b` | FP8 / FP8 (DeepEP's cast in both directions; our extension). H3 only |
| RotQ | `rotq` | INT8 / INT8, separate codec kernels, inverse rotation on the receiver |
| RotQ+Fold | `rotqfold` | INT8 / INT8, separate codec kernels, forward inverse rotation folded into the router and expert input weights |

All methods use the same NCCL point-to-point transport and hook points; only the codec differs. Notes:
- On H3 add `TANGRA_SITE_PROFILE=h3` (GPU Direct RDMA off, vLLM's `fuse_allreduce_rms` pass off; see `configs/site/h3.sh`).
- Model-specific server flags go in `AFD_EXTRA_ARGS` (Qwen3.6-35B-A3B needs `--language-model-only`; DeepSeek-MoE-16B needs
  `--tokenizer <its tokenizer dir>`). Other layouts (e.g. 4 attention + 4 FFN GPUs for Mixtral) use `afd_launch_topo`
  (`tangra/launcher/lib_afd_topo.sh`) with `AFD_{ATTN,FFN}_{DP,TP}`; see `docs/LAUNCH.md`.
- Settings of the evaluated runs (graph mode, DBO, batch limits, start-up limits): `docs/LAUNCH.md`.

## Tests
CPU checks, no GPU (all run in the release check):
```bash
python3 tests/checks/controller_defaults_check.py   # controller defaults without the launcher (Python >= 3.8)
bash tests/checks/preset_env_check.sh               # every CONFIG preset exports exactly its settings
PROJ=<dir with containers/, venv-afd-026/> bash tests/checks/default_path_check.sh   # needs Apptainer, the image and the venv
```
The first two were run with the image's Python (`apptainer exec $SIF python3 ...`, `bash`), the third on a login node.

GPU tests of the codec kernels (`tangra/codec/tests/test_core.py`, `test_g2.py`; run from `tangra/codec/`, 1 GPU). **Not run on
this repository layout.**

## Repository layout

| Path | What |
|---|---|
| `tangra/codec/` | Riptide: `profiling/g_kernels.py` holds the served Triton kernels; the rest is the offline harness (perplexity, folding, transfer benchmark) and its GPU tests (`tangra/codec/README.md`). |
| `tangra/afd/` | Runtime patches of vLLM / afd-plugin loaded through `sitecustomize.py`: codec wrapper (incl. the DeepEP baseline), side-stream sends, workspace lock, Mixtral AFD port, env-gated diagnostics. `third_party/`: DeepEP's FP8 cast functions (MIT). |
| `tangra/controller/` | The rate controller (v4), `afd_rate_ctl.py`. |
| `tangra/launcher/` | Slurm launch helpers (2-node pair, other DP/TP layouts, presets). |
| `configs/controller/` | `rc_quality_l0_v1.env`: calibrated per-model quality costs (the controller's default). |
| `configs/site/` | Platform profiles (`h3.sh`). |
| `configs/container/` | Notes on the image and the afd-plugin venv. |
| `examples/` | The 2-node launch template. |
| `tests/checks/` | CPU checks. |
| `docs/` | Setup, launch, integration, checks, third-party code and licenses. |

## License
Apache License 2.0 (`LICENSE`), Copyright 2026 The Tangra Authors. Code taken from or derived from vLLM, afd-plugin and
DeepEP keeps its original notices; see `docs/THIRD_PARTY.md` and `docs/licenses/`.
