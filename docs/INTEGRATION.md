# Codec and controller integration

## How it hooks in
- **Runtime patch, not a fork.** `tangra/afd/` and `tangra/controller/` are put on `PYTHONPATH` (the launcher does this; the modules import each other by flat name, so they are not installed as a package, see `pyproject.toml`), and `sitecustomize.py` patches vLLM 0.26.0 and afd-plugin at import time.
- **No upstream edits.** Neither vLLM nor afd-plugin is modified on disk.
- **Wrapper:** `codec_wrapper.py` replaces `P2pNcclAFDConnector` send/recv with two custom ops, `tangra_encode_send` and `tangra_recv_decode`, over fixed, preallocated wire buffers.
  - With `AFD_CODEC_FUSE_ATTN=1`, the attention side fuses add + RMSNorm + encode.
  - With `AFD_CODEC_FOLD=1`, the FFN folds the Hadamard rotation into its input weights.
- **All layers are coded.** Every AFD boundary is coded, including **dense layer 0 of the DeepSeek models**. There is no layer filter.
- **Supported hidden sizes:** 2048 and 4096. The wrapper reads the size from the model config and raises on any other.

## Codec settings (environment)

| Variable | Meaning |
|---|---|
| `AFD_CODEC_BITS` | 0 = off (plain BF16); 8 / 6 = quantized; 16 = rotated BF16 (controller mode 0) |
| `AFD_CODEC_BITS_FWD`, `AFD_CODEC_BITS_RET` | Per-direction widths |
| `AFD_CODEC_DIRECTION` | `both` / `fwd` / `ret` |
| `AFD_CODEC_FOLD`, `AFD_CODEC_FUSE_ATTN`, `AFD_CODEC_BM_TABLE`, `AFD_CODEC_SCRUB` | The G2c ("Riptide") configuration, as set by `tangra/launcher/lib_presets.sh` (`preset_apply rip88`). Without them (`rotq`) the codec runs as separate encode / decode kernels with the receiver-side inverse rotation; `AFD_CODEC_FOLD=1` alone gives `rotqfold` |
| `AFD_CODEC_PATH` | Directory holding `g_kernels.py` (default `tangra/codec/profiling`) |
| `AFD_CODEC_BASELINE` | `deepep_fp8`: DeepEP's `per_token_cast_to_fp8` / `per_token_cast_back` (`tangra/afd/third_party/deepep_math.py`) instead of Riptide inside the same codec ops and wire buffers; E4M3 values plus one fp32 scale per 128 channels per token. Directions as for Riptide (`AFD_CODEC_BITS_RET=0`: BF16 return). Needs `AFD_CODEC_ROTATE=0` and no folding, fusion, tile table or controller |
| `AFD_DEEPEP_MODE` | `compiled` (default; DeepEP's functions as released, `torch.compile`) or `eager` (the same functions with Dynamo bypassed; not used in the evaluated runs) |
| `AFD_CODEC_ROTATE` | `0` = no Hadamard rotation (required by `AFD_CODEC_BASELINE`) |

Debug features (`AFD_CODEC_CHECKSUM*`, `AFD_CODEC_GDEBUG*`, `AFD_CODEC_PROBE`, `AFD_PROF`, `AFD_STEP_LOG`, `AFD_XFER_*`) are off by default.

## Rate controller (reference: v4)
- **Enable:** `AFD_RATE_CONTROLLER=1`.
- **Modes:** 0 = rotated BF16 16/16, 1 = 8/8, 2 = 6/8 (forward 6, return 8), 3 = 6/6.
- **Policy:** `AFD_RC_POLICY=budget` with `AFD_RC_BUDGET` (dPPL %, relative to mode 0), 0.11 in preset `tangra`, with the budget-aware tie-break `AFD_RC_TIE_BUDGET=1`.
- **Quality costs:** `AFD_RC_QUALITY_FILE` (default `configs/controller/rc_quality_l0_v1.env`), entry
  `AFD_RC_QUALITY_<AFD_MODEL_KEY>`; `AFD_RC_QUALITY="q0,q1,q2,q3"` overrides the file. A model without an entry is limited to
  modes 0 and 1, with a warning. The controller prints the loaded vector at start-up.
- **Defaults = the configuration of the evaluated controller runs:** `AFD_RC_TIE_BUDGET=1` (set `0` to disable), costs from `rc_quality_l0_v1.env`,
  `AFD_RC_EXPLORE=10`, `AFD_RC_REF_ADJ=1`, `AFD_RC_TIE_BYTES=1`, `AFD_RC_ROBUST_SEED=1`. The launcher's controller configs set
  the first two explicitly as well. `tests/checks/controller_defaults_check.py` checks the defaults on CPU.
- **Not defaults:** `AFD_RC_GUARD`, `AFD_RC_EPS_CONV`, policies `table` / `heuristic` / `lists` and `AFD_RC_ALTERNATE` are
  baselines and ablations of the evaluation.
