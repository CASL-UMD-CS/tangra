<h1 align="center">Tangra</h1>

<p align="center"><b>Faster mixture-of-experts serving by compressing the traffic between attention GPUs and expert GPUs.</b></p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#results">Results</a> ·
  <a href="#choose-a-method">Methods</a> ·
  <a href="#troubleshooting">Troubleshooting</a> ·
  <a href="#citation">Citation</a>
</p>

Attention-FFN disaggregation (AFD) runs the attention layers and the experts of a mixture-of-experts (MoE) model on separate GPUs. Every MoE layer then crosses the network twice. Tangra compresses both directions and can change the precision of each direction at every step.

<p align="center">
  <img src="assets/overview.png" width="85%" alt="(a) In one MoE layer, activations go forward to the FFN GPUs and expert outputs return, both compressed. (b) The rate controller picks one pair of forward and return bit widths at every step.">
</p>

- **Up to 2.17× faster** median time per output token than uncompressed BF16.
- **Up to 2.03× higher** output-token throughput.
- **No retraining.** Tangra works with the released model weights.
- **No vLLM fork.** Tangra patches vLLM 0.26.0 and [afd-plugin](https://github.com/vllm-project/afd-plugin) when they load, and does not modify their files.

## Results

<p align="center">
  <img src="assets/speedup.png" width="85%" alt="Speedup in median time per output token relative to BF16 for four LongBench settings.">
</p>

The chart shows the speedup in median time per output token (TPOT) on LongBench. Riptide-6/8 means 6 bits forward and 8 bits back. Fwd-8 compresses only the forward direction. Long prompts and many users gain the most, because their messages are large. Short prompts at low load gain little. The paper reports every setting.

## How it works

**Riptide, the codec**, applies a Hadamard rotation and then quantizes each token to 8 or 6 bits.
- The forward and return directions have separate precisions.
- On the attention side, encoding runs inside the residual-add and RMSNorm kernel.
- The inverse rotation is folded once into the router and expert weights, so the precision can change between steps without reloading weights.

**The rate controller** learns which pair of precisions is fastest for each kind of step. It keeps the average calibrated quality cost within a budget that you can set. The default budget is 0.11.

## Quick start

**You need**
- a Slurm cluster with [Apptainer](https://apptainer.org)
- two nodes with NVIDIA GPUs, connected by InfiniBand or RoCE

### 1. Get the code

```bash
git clone https://github.com/CASL-UMD-CS/tangra.git
cd tangra
```

### 2. Choose where to install

Pick a directory that both nodes can read. It needs space for the container and the model.

```bash
export PROJ=/path/to/your/project
```

### 3. Install

This script downloads the vLLM container and installs afd-plugin on top of it. The separate commands are in [docs/SETUP.md](docs/SETUP.md).

```bash
bash scripts/setup.sh
```

### 4. Check the installation

No GPU is needed.

```bash
bash scripts/check.sh
```

### 5. Download a model

We use DeepSeek-V2-Lite here. The `hf` command is in the container.

```bash
apptainer exec --bind $PROJ:$PROJ $PROJ/containers/vllm-openai_v0.26.0.sif \
    env HF_HOME=$PROJ/hf_cache hf download deepseek-ai/DeepSeek-V2-Lite
```

### 6. Run Tangra

Open `examples/afd_serve_2node.sbatch` and set the `#SBATCH` lines for your cluster. Then submit it from the repository folder. It uses two GPUs per node and finds DeepSeek-V2-Lite under `$PROJ/hf_cache`.

```bash
CONFIG=tangra sbatch examples/afd_serve_2node.sbatch
```

On RoCE, add the RoCE network profile. Set your interface and device names if they differ from the defaults in `configs/site/h1.sh`:

```bash
TANGRA_SITE_PROFILE=h1 CONFIG=tangra sbatch examples/afd_serve_2node.sbatch
```

With one GPU per node:

```bash
export AFD_ATTN_DP=1 AFD_ATTN_TP=1 AFD_FFN_DP=1 AFD_FFN_TP=1
CONFIG=tangra sbatch --gres=gpu:1 examples/afd_serve_2node.sbatch
```

The job starts an attention server on one node and an FFN server on the other. It sends one request, prints the reply and stops. The reply of a test run, shortened:

```text
{"object":"text_completion", ... "text":" Paris.\nThe currency of France is the Euro.\nThe languages spoken in", ... "usage":{"prompt_tokens":5,"total_tokens":21,"completion_tokens":16, ...
```

The server logs are in `results/example_<job id>/`. With `CONFIG=tangra`, the `mode_counts` lines of `tangra_attn.log` show which modes the rate controller used.

### 7. Compare with no compression

```bash
CONFIG=bf16 sbatch examples/afd_serve_2node.sbatch
```

## Choose a method

| I want to | `CONFIG` | Sent forward / back |
|---|---|---|
| Let Tangra choose at every step | `tangra` | rotated BF16, 8/8, 6/8 or 6/6 |
| Compress the most | `rip66` | INT6 / INT6 |
| Compress more on the way forward | `rip68` | INT6 / INT8 |
| Compress with the smallest quality change | `rip88` | INT8 / INT8 |
| Run without compression | `bf16` | BF16 / BF16 |

To change the quality budget, use `CONFIG=rc_b<B>`, where `<B>` is the budget.

<details>
<summary>Baselines and ablation variants from the paper</summary>

| Method | `CONFIG` | Sent forward / back |
|---|---|---|
| Fwd-8 | `fwd8` | INT8 with Riptide's forward codec / BF16 |
| DeepEP-8 | `dfp8f` | FP8 with DeepEP's codec / BF16. Needs an FP8 GPU such as H100 |
| DeepEP-8/8 | `dfp8b` | FP8 / FP8, our extension of DeepEP's codec. Needs an FP8 GPU such as H100 |
| RotQ | `rotq` | INT8 / INT8, separate codec kernels, inverse rotation on the receiver |
| RotQ+Fold | `rotqfold` | INT8 / INT8, separate codec kernels, forward inverse rotation folded into the weights |

</details>

## Supported setups

| | |
|---|---|
| **Models** | DeepSeek-V2-Lite, DeepSeek-MoE-16B, Qwen3-30B-A3B, Qwen3.6-35B-A3B, Mixtral-8x7B |
| **Hardware in the paper** | RTX A6000 with RoCE, A100 with InfiniBand, H100 with InfiniBand |
| **Software** | vLLM 0.26.0 container, afd-plugin at commit 205bd77, Apptainer 1.3.6 |
| **Layouts** | One node for attention and one for FFN, with at least as many attention GPUs as FFN GPUs |
| **Tested with this release** | DeepSeek-V2-Lite on two nodes with one RTX A6000 each and RoCE (one attention GPU, one FFN GPU), every `CONFIG` in the two tables above except `dfp8f` and `dfp8b` |

- The release test checked that the servers start, the replies are readable and the messages have the expected size. It did not measure speed. DeepEP-8 and DeepEP-8/8 were not tested on GPUs in this release.

- On H100, set `TANGRA_SITE_PROFILE=h3`.
- Qwen3.6-35B-A3B needs `AFD_EXTRA_ARGS="--language-model-only"`. DeepSeek-MoE-16B needs `AFD_EXTRA_ARGS="--tokenizer <its tokenizer dir>"`.
- Other layouts, and the exact settings of the paper's runs, are in [docs/LAUNCH.md](docs/LAUNCH.md).

## Troubleshooting

| Problem | Fix |
|---|---|
| The job prints `Device "ib0" does not exist` and an empty `NODE0_IB=` | The node has no InfiniBand interface. On RoCE, set `TANGRA_SITE_PROFILE=h1`. The message still appears, and the line `site profile h1: addresses ...` follows it |
| A port is already in use | Another job on the node uses port 8000 or 29600. Set `HTTP_PORT` and `AFD_PORT` to other values |
| The job leaves no output | Run `scripts/setup.sh`, which creates the `logs/` folder, or create it yourself |
| The container cannot find the model | A model folder outside `PROJ` must also be in `TANGRA_BIND`; see [docs/SETUP.md](docs/SETUP.md) |
| There is no Apptainer module on your cluster | Set `TANGRA_APPTAINER_MODULE=` (empty) |
| Building `fast_hadamard_transform` runs out of memory (GPU tests only) | Build with `NVCC_THREADS=1 MAX_JOBS=1`; see [docs/EVALUATION.md](docs/EVALUATION.md) |
| A server stops with `Stale file handle` in `triton/compiler` | Both nodes share one Triton cache. Leave `TRITON_CACHE_DIR` unset, or set it to a local disk |
| With `CONFIG=tangra`, the server logs show a `JSONDecodeError` traceback at start-up | It comes from vLLM's usage reporting. The servers still work, so you can ignore it |
| `datasets` fails to import (GPU tests only) | Install `"datasets<5"` |

## Repository layout

| Path | Contents |
|---|---|
| `tangra/codec/` | Riptide kernels, offline quality tools and GPU tests |
| `tangra/controller/` | The rate controller |
| `tangra/afd/` | Patches for vLLM and afd-plugin, Mixtral support and the DeepEP baseline |
| `tangra/launcher/` | Launch helpers and the `CONFIG` presets |
| `configs/` | Calibrated quality costs, site profiles and container files |
| `examples/` | The two-node example |
| `scripts/` | Setup and check scripts |
| `tests/checks/` | Checks that need no GPU |
| `docs/` | Setup, launch and integration guides, and third-party licenses |

## Citation

```bibtex
@article{umeike2026tangra,
  title  = {Tangra: Adaptive Bidirectional Activation Compression for Attention--FFN Disaggregated MoE Serving},
  author = {Umeike, Johnson and Song, Lindsey and Sharma, Shubh and Asgari, Bahar},
  year   = {2026}
}
```

## License

Tangra is released under the [Apache License 2.0](LICENSE). Copyright 2026 The Tangra Authors. Code from vLLM, afd-plugin and DeepEP keeps its original notices. See [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).
