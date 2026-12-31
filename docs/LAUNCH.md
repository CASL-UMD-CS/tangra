# Launching on a Slurm cluster

## Topology
- **Placement:** FFN on node 1, attention on node 0, NCCL point-to-point between them.
- **Addresses:** rendezvous and HTTP bind to each node's `ib0` address; with the `h1` site profile (RoCE), to the address of the
  RoCE interface.
- **Transport:** `AFD_TRANSPORT=ib` (default) uses InfiniBand verbs; `AFD_TRANSPORT=eth` uses NCCL sockets over Ethernet
  (`NCCL_IB_DISABLE=1`).
- **`afd_launch_pair`** (`tangra/launcher/lib_afd_common.sh`) starts one pair with 2 GPUs per role (DP1 x TP2). Other layouts
  (4A1F, 4A2F with attention DP, 4A4F) go through `afd_launch_topo` (`tangra/launcher/lib_afd_topo.sh`) with
  `AFD_{ATTN,FFN}_{DP,TP}`.
- **Unsupported:** DP > 1 together with TP > 1 in one role is rejected by the plugin.

## Example
`examples/afd_serve_2node.sbatch` is a template. Submitted from the repository, it needs only `PROJ`; `TANGRA_ROOT` and the model
(DeepSeek-V2-Lite in `$PROJ/hf_cache`) have defaults. To set them yourself:
```
export TANGRA_ROOT=$PWD PROJ=/path/to/proj
export AFD_MODEL_PATH=$PROJ/hf_cache/hub/models--deepseek-ai--DeepSeek-V2-Lite/snapshots/<rev>/ AFD_MODEL_KEY=ds_v2_lite
CONFIG=rip88 sbatch --account=<acct> --partition=<gpu partition> examples/afd_serve_2node.sbatch
```
- **Before the first `sbatch`:** `mkdir -p logs` (the script's `--output` directory; Slurm does not create it).
- **Layout:** 2 GPUs per node by default. Set any of `AFD_{ATTN,FFN}_{DP,TP}` for another layout and match `--gres`; unset ones keep
  the defaults DP1, TP2. One GPU per node: `AFD_ATTN_DP=1 AFD_ATTN_TP=1 AFD_FFN_DP=1 AFD_FFN_TP=1` and `--gres=gpu:1`.
- **Ports:** `HTTP_PORT` (default 8000) and `AFD_PORT` (default 29600). Change them if another job on the same nodes uses them.
- **Resources:** the script asks for 32 CPUs per node and sets no `--mem`. DeepSeek-V2-Lite with one GPU per node also started with
  4 CPUs and 9 GB of host memory per node.
- **Tested in this release:** see `README.md`, "Supported setups".

## Configs (`tangra/launcher/lib_presets.sh`, `preset_apply`)
- `bf16`: no codec.
- Riptide at a fixed precision: `rip88` (8/8), `rip68` (6/8), `rip66` (6/6); `rip0`: rotated BF16. All with folding, the fused
  attention-side kernel and the tile table.
- `fwd8` (Fwd-8): Riptide's forward codec at 8 bits, BF16 return.
- `dfp8f` (DeepEP-8) / `dfp8b` (DeepEP-8/8): DeepEP's FP8 cast functions forward only / in both directions
  (`AFD_CODEC_BASELINE=deepep_fp8`, `AFD_CODEC_ROTATE=0`, `AFD_DEEPEP_MODE=compiled`). FP8 GPUs only (H3); the codec stops
  at start-up if it is combined with folding, fusion, the tile table or the controller.
- `rotq` (RotQ) / `rotqfold` (RotQ+Fold): 8/8 with separate encode / decode kernels and the default tile of 4 rows; the
  inverse rotation runs on the receiver (`rotq`) or, for the forward direction, is folded into the router and expert input weights (`rotqfold`, `AFD_CODEC_FOLD=1`).
- `tangra`: the rate controller, budget 0.11.
- `rc_b<B>`: the controller with budget B. `rc_m<k>`: the controller forced to mode k.
- Controller baselines and overhead experiments: `heur` (needs `PRESET_HEUR_CROSSOVER`), `oracle` (needs `PRESET_ORACLE_TABLE`, built by
  `preset_oracle_table` from forced runs), `rc_alt<N>`. Without the variable, `heur` / `oracle` stop with an error by design.
- Every controller config runs with the evaluated settings: budget-aware tie-break (`AFD_RC_TIE_BUDGET=1`) and costs from
  `configs/controller/rc_quality_l0_v1.env`. These are also the controller's own defaults, so a controller started without
  this launcher behaves the same. Check the `[afd-rc]` start-up lines: `tie_budget=1` and `from .../rc_quality_l0_v1.env`.
- `tests/checks/preset_env_check.sh` checks on CPU that each preset exports exactly these settings.

## Settings of the evaluated timing runs
- `cudagraph_mode FULL_DECODE_ONLY`, capture sizes `[1,2,4,...,256]` (`GRAPH_FLAGS_FULL`); DBO on (`DBO_ON`).
- `--max-num-seqs 256`; `AFD_EXTRA_ARGS="--no-enable-prefix-caching --max-num-batched-tokens 2048"` (8192 for the
  larger-batch H3 runs); `AFD_FFN_WS_LOCK=1`.
- Rendezvous timeout 600 s; start-up limit `AFD_READY_MIN=15`.
- Identical flags on both transports.
- Runs on H3: the `h3` site profile (`TANGRA_SITE_PROFILE=h3`, `docs/SETUP.md`).
