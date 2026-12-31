# Tangra codec (Riptide)

The boundary codec of Tangra: the fused Triton codec, weight folding, the transfer benchmark and the perplexity / bootstrap
evaluation harness used for the offline quality results. Results, activation dumps, checkpoints and logs are not
included. This directory was a separate repository and is now part of Tangra.

Run everything from this directory (`tangra/codec/`): the tests and scripts import `profiling/` by relative path. Scripts write
to `results/codec_2026-09/...`, which is ignored by git.

## Files

| File | What | Run |
|---|---|---|
| `profiling/g_kernels.py` | Fused Triton codec: Hadamard (d=2048) + per-token absmax INT-b + packing. G1 standalone `encode`/`decode`; G2c placement kernels (`add_rmsnorm_kernel` with encode / decode+add+RMSNorm, `combine_kernel` MoE combine+encode); G2a/G2b GEMM-epilogue kernels, folded-weight prologue, rANS and packing-layout kernels; `fast-hadamard-transform` paths and PyTorch references | G |
| `profiling/run_g.py` | G0–G4 benchmarks: roofline, standalone codec, fusion placements, entropy coding, packing layouts | G |
| `profiling/run_h.py` | H1 (BF16- vs FP32-accumulated rotation) and H2 (weight folding W' = W·H: unfolded runtime vs folded BF16 vs folded FP32). Contains the folding code, codec hooks, explicit MoE forward, per-layer fold error and the paired bootstrap | H |
| `profiling/transfer_bench.py` | GPU-to-GPU transfer benchmark (link warm-up, ≥150 ms windows, peer copy + NCCL, fits α + s/β) | F |
| `profiling/run_d.py` | Spike-protection / per-layer allocation quality runs | D |
| `profiling/run_d_report.py` | Run D paired bootstrap per cell and pooled | D |
| `profiling/bootstrap_compare.py` | Per-cell paired bootstrap over scheme outputs | A–D |
| `profiling/bidir_codec.py` | Shared harness: `load_model`, `moe_map`, `run_loss` (perplexity), `CaseStore` (resumable per-case results), bidirectional codec hooks | A; used by D, H |
| `profiling/codec_feasibility.py` | Reference codec (`rot_quant`, `rot_symbols`) and routing helpers | used by D, H |
| `profiling/layer_alloc.py` | `greedy_alloc` per-layer bit allocation | B; used by D |
| `profiling/run_e1.py` | `load_eval`: held-out evaluation samples for wikitext / gsm8k / sharegpt | E; used by H |
| `profiling/sharegpt_chat.py` | ShareGPT loader with chat template | S |
| `profiling/orion_emulation.py` | Earlier emulation code. Only here because the harness imports `MODEL_NAMES`, `load_data`, `resolve_model_path`, `find_moe_module`, `fwht` from it | May profiling |
| `tests/test_core.py` | G1 codec correctness vs reference | G |
| `tests/test_g2.py` | G2 placement kernels and folded-prologue correctness | G |

## Serving kernel used by Tangra (AFD)

`profiling/g_kernels.py`, without its two license-header lines, is byte-identical (sha256 574aff78f2e6...) to the `g_kernels.py`
loaded by every evaluated served run that prints a kernel hash. It adds the BITS=16 path (rotated BF16, no quantization: `_pack_bf16` / `_unpack_bf16` and the
`BITS == 16` branches in encode / decode / add_rmsnorm / combine) to the earlier codec; every BITS < 16 path is unchanged. The
serving wrapper (`tangra/afd/codec_wrapper.py`) imports `g_kernels` from `AFD_CODEC_PATH`, which the launcher sets to
`tangra/codec/profiling`.

## Environment

- Python deps: `torch`, `triton`, `transformers`, `datasets`, `huggingface_hub`, `scipy`, `numpy`, `tqdm`,
  `fast-hadamard-transform` (build for your GPU arch). Optional: `nvidia-nvcomp-cu12` (run_g G3 only), `lz4`.
- `HF_HOME` must point at an HF cache containing the models (`hub/models--...`) and datasets.
  `orion_emulation.py` sets `TRANSFORMERS_OFFLINE=1` and `HF_DATASETS_OFFLINE=1` by default, so
  pre-download into that cache or override the variables.

## Usage

```bash
python tests/test_core.py && python tests/test_g2.py            # kernel correctness (1 GPU; setup: docs/EVALUATION.md)
python profiling/run_g.py --stages g0 g1 g2 g3 g4                # kernel benchmarks (1 GPU)
python profiling/transfer_bench.py                               # transfer α/β (2 GPUs)
python profiling/run_h.py --sanity --model qwen                  # no-quant equivalence checks
python profiling/run_h.py --model qwen --dataset wikitext        # H1 + H2 cases (resumable)
python profiling/run_h.py --report
python profiling/run_d.py --model deepseek --dataset wikitext
python profiling/run_d.py --summarize && python profiling/run_d_report.py
```
