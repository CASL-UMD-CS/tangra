# Tangra codec (Riptide)

The codec that compresses the activations sent between the attention and FFN servers.

| File | Contents |
|---|---|
| `profiling/g_kernels.py` | The Triton kernels: Hadamard rotation, per-token INT-b quantization and packing. Contains the separate encode and decode kernels, and the ones fused with add, RMSNorm and the MoE combine step. Serving loads this file |
| `profiling/reference_codec.py` | A PyTorch reference of the codec, used by the tests |
| `profiling/transfer_bench.py` | GPU-to-GPU transfer benchmark with peer copy and NCCL. It fits a latency and a bandwidth |
| `tests/test_core.py` | Checks encode, decode and packing against the reference |
| `tests/test_g2.py` | Checks the fused kernels and weight folding |

## Run

Run everything from this directory (`tangra/codec/`). Set up the tests as in [docs/EVALUATION.md](../../docs/EVALUATION.md).

```bash
python3 tests/test_core.py && python3 tests/test_g2.py   # one GPU
python3 profiling/transfer_bench.py                      # two GPUs; writes results/transfer_bench.json
```

## Kernels used in serving

The launcher sets `AFD_CODEC_PATH` to `tangra/codec/profiling`, and `tangra/afd/codec_wrapper.py` imports `g_kernels` from there.
Without its two license-header lines, `g_kernels.py` is byte-identical (sha256 574aff78f2e6...) to the file loaded by every
evaluated served run that prints a kernel hash. `BITS=16` is the rotated BF16 mode, which does not quantize.
