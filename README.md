<h1 align="center">Tangra</h1>

<p align="center"><b>Faster mixture-of-experts serving by compressing the traffic between attention GPUs and expert GPUs.</b></p>

<p align="center">
  <a href="#try-the-codec-on-one-gpu">Demo</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#results">Results</a> ·
  <a href="#choose-a-method">Methods</a> ·
  <a href="#main-options">Options</a> ·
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

## Try the codec on one GPU

This demo encodes and decodes random activations with the Riptide kernels. It needs a clone of this repository, one GPU, PyTorch and Triton, but no Slurm and no model.

```bash
python3 examples/codec_demo.py
```

```text
1024 tokens, hidden size 2048, random normal activations
BF16   4,194,304 bytes
INT8   2,101,248 bytes   0.501 of BF16   relative error 0.84 %
INT6   1,576,960 bytes   0.376 of BF16   relative error 3.39 %
```

We ran it in the vLLM container of the Quick start, which has PyTorch 2.11.0 and Triton 3.6.0.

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

Pick a directory that both nodes can read. It needs about 50 GB for the container, its download cache and the model.

```bash
export PROJ=/path/to/your/project
```

### 3. Install

This script downloads the vLLM container and installs afd-plugin on top of it. Apptainer unpacks the container in `/tmp` and needs about 30 GB there; if that is too small, set `APPTAINER_TMPDIR` to another local disk. The separate commands are in [docs/SETUP.md](docs/SETUP.md).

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

Open `examples/afd_serve_2node.sbatch` and set the `#SBATCH` lines for your cluster. Then submit it from the repository folder. It uses one GPU per node and finds DeepSeek-V2-Lite under `$PROJ/hf_cache`.

```bash
CONFIG=tangra sbatch examples/afd_serve_2node.sbatch
```

On RoCE, add the RoCE network profile. Set your interface and device names if they differ from the defaults in `configs/site/h1.sh`:

```bash
TANGRA_SITE_PROFILE=h1 CONFIG=tangra sbatch examples/afd_serve_2node.sbatch
```

For more GPUs per node, see [docs/LAUNCH.md](docs/LAUNCH.md).

The job starts an attention server on one node and an FFN server on the other. It sends one request, prints the reply and stops. The reply of a test run, shortened:

```text
{"object":"text_completion", ... "text":" Paris.\nThe currency of France is the Euro.\nThe languages spoken in", ... "usage":{"prompt_tokens":5,"total_tokens":21,"completion_tokens":16, ...
```

The server logs are in `results/example_<job id>/`. With `CONFIG=tangra`, the `mode_counts` lines of `tangra_attn.log` show which modes the rate controller used.

### 7. Compare with no compression

```bash
CONFIG=bf16 sbatch examples/afd_serve_2node.sbatch
```

## Serve your own prompts

`KEEP_RUNNING=1` keeps the servers up until the job's time limit. On RoCE, add `TANGRA_SITE_PROFILE=h1` as above.

```bash
KEEP_RUNNING=1 CONFIG=tangra sbatch examples/afd_serve_2node.sbatch
```

When the servers are ready, the job's output in `logs/` shows `Serving at http://<address>:8000`. Send requests to that address from a machine that can reach the nodes:

```bash
curl http://<address>:8000/v1/completions -H 'Content-Type: application/json' \
    -d '{"prompt": "The three primary colors are", "max_tokens": 32, "temperature": 0}'
```

Stop the servers with `scancel <job id>`.

## Use another model

Download the model as in step 5. Then set its folder and its key, and any extra flags from the table:

```bash
export AFD_MODEL_PATH=$(ls -d $PROJ/hf_cache/hub/models--Qwen--Qwen3-30B-A3B/snapshots/*/) AFD_MODEL_KEY=qwen3_30b
CONFIG=tangra sbatch examples/afd_serve_2node.sbatch
```

| Model | `AFD_MODEL_KEY` | `AFD_EXTRA_ARGS` |
|---|---|---|
| `deepseek-ai/DeepSeek-V2-Lite` (default) | `ds_v2_lite` | none |
| `deepseek-ai/deepseek-moe-16b-base` | `ds16b` | `--tokenizer <folder>`, see below |
| `Qwen/Qwen3-30B-A3B` | `qwen3_30b` | none |
| `Qwen/Qwen3.6-35B-A3B` | `qwen36_35b` | `--language-model-only` |
| `mistralai/Mixtral-8x7B-v0.1` | `mixtral` | none |

The last three models do not fit on one 48 GB GPU per node. Set a larger layout as in [docs/LAUNCH.md](docs/LAUNCH.md).

DeepSeek-MoE-16B needs a corrected copy of its tokenizer, because the container's version of Transformers drops the spaces. With `AFD_MODEL_PATH` set to the model:

```bash
mkdir -p $PROJ/ds16b_tokenizer && cp $AFD_MODEL_PATH/tokenizer*.json $PROJ/ds16b_tokenizer/
sed -i 's/LlamaTokenizerFast/PreTrainedTokenizerFast/' $PROJ/ds16b_tokenizer/tokenizer_config.json
export AFD_EXTRA_ARGS="--tokenizer $PROJ/ds16b_tokenizer"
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

## Main options

Set these as environment variables before `sbatch`.

| Variable | What it does | Default |
|---|---|---|
| `PROJ` | Folder with the container, afd-plugin and the models | none, required |
| `CONFIG` | Compression method, from the tables above | `rip88` |
| `KEEP_RUNNING` | `1` keeps the servers up after the first request | `0` |
| `AFD_ATTN_DP`, `AFD_ATTN_TP` | Attention GPUs = DP × TP | `1`, `1` |
| `AFD_FFN_DP`, `AFD_FFN_TP` | FFN GPUs = DP × TP | `1`, `1` |
| `AFD_MODEL_PATH` | Folder of the model snapshot | DeepSeek-V2-Lite in `$HF_HOME` |
| `AFD_MODEL_KEY` | Selects the model's quality costs. Required with `AFD_MODEL_PATH` | `ds_v2_lite` |
| `AFD_EXTRA_ARGS` | Extra `vllm serve` flags for both servers | none |
| `AFD_TRANSPORT` | `ib` for InfiniBand or RoCE, `eth` for TCP over Ethernet | `ib` |
| `TANGRA_SITE_PROFILE` | Cluster settings: `h1` for RoCE, `h3` for the paper's H100 cluster | none |
| `HTTP_PORT`, `AFD_PORT` | Ports for requests and for connecting the two servers | `8000`, `29600` |
| `AFD_READY_MIN` | Minutes to wait for the servers to start | `15` |
| `OUTDIR` | Folder for the server logs | `results/example_<job id>` |
| `HF_HOME` | Model cache | `$PROJ/hf_cache` |
| `TANGRA_BIND` | Folders visible in the container | the repository and `PROJ` |
| `TRITON_CACHE_DIR` | Cache of compiled codec kernels, on a local disk | `/tmp/tangra_triton_cache_<uid>` |

The quality budget is part of `CONFIG`: `tangra` uses 0.11, and `rc_b0.25` uses 0.25. More settings are in [docs/SETUP.md](docs/SETUP.md) and [docs/INTEGRATION.md](docs/INTEGRATION.md).

## Reproduce the paper

This repository has the servers, the codec and the controller. It does not include everything needed to repeat the paper's measurements; each part below says what is missing.

**Latency and throughput.** Start each method with the server settings of the paper:

```bash
export AFD_EXTRA_ARGS="--no-enable-prefix-caching --max-num-batched-tokens 2048" AFD_FFN_WS_LOCK=1
KEEP_RUNNING=1 CONFIG=bf16 sbatch examples/afd_serve_2node.sbatch
```

If you already set `AFD_EXTRA_ARGS` for your model, add these flags to it. Some H100 runs used 8192 instead of 2048. Missing: the scripts and prompt files that send the load and compute the results.

**Controller.** Use the same settings with a controller `CONFIG`: `tangra`, `rc_b<B>` for budget `<B>`, or `rc_m0` to `rc_m3` for one fixed mode. Every decision is written to `rc_decisions.csv` in the results folder.

```bash
KEEP_RUNNING=1 CONFIG=rc_b0.25 sbatch examples/afd_serve_2node.sbatch
```

Missing: the changing-load and trace-replay clients, and the analysis scripts.

**Perplexity.** `run_h.py` measures the effect of the 6-bit codec and of weight folding on perplexity. It supports DeepSeek-MoE-16B (`deepseek`) and Qwen1.5-MoE (`qwen`). Set it up as in [tangra/codec/README.md](tangra/codec/README.md), then:

```bash
cd tangra/codec
python3 profiling/run_h.py --model deepseek --dataset wikitext && python3 profiling/run_h.py --report
```

Missing: the perplexity script for the paper's five models and for the baselines. The measured costs that the controller uses are in `configs/controller/rc_quality_l0_v1.env`.

## Supported setups

| | |
|---|---|
| **Models** | DeepSeek-V2-Lite, DeepSeek-MoE-16B, Qwen3-30B-A3B, Qwen3.6-35B-A3B, Mixtral-8x7B |
| **Hardware in the paper** | RTX A6000 with RoCE, A100 with InfiniBand, H100 with InfiniBand |
| **Software** | vLLM 0.26.0 container, afd-plugin at commit 205bd77, Apptainer 1.3.6 |
| **Layouts** | One node for attention and one for FFN, with at least as many attention GPUs as FFN GPUs |
| **Tested with this release** | DeepSeek-V2-Lite on two nodes with one RTX A6000 each and RoCE. For every `CONFIG` except `dfp8f` and `dfp8b` (DeepEP), the servers start, the replies are readable and the message sizes are correct |

On H100, set `TANGRA_SITE_PROFILE=h3` if the servers hang or crash at start-up. The paper's H100 runs used it.

## Troubleshooting

| Problem | Fix |
|---|---|
| The job prints `Device "ib0" does not exist` and an empty `NODE0_IB=` | The node has no InfiniBand interface. On RoCE, set `TANGRA_SITE_PROFILE=h1`. The message still appears, and the line `site profile h1: addresses ...` follows it |
| A port is already in use | Another job on the node uses port 8000 or 29600. Set `HTTP_PORT` and `AFD_PORT` to other values |
| The job leaves no output | Run `scripts/setup.sh`, which creates the `logs/` folder, or create it yourself |
| `scripts/setup.sh` stops with `mksquashfs command failed: exit status 137` | The packing step ran out of memory. Run the script on a machine that allows you more memory |
| `scripts/setup.sh` stops with `invalid argument` while it unpacks the container | Set `APPTAINER_TMPDIR` to a folder on a local disk. Some network file systems reject the container's file names |
| The container cannot find the model | A model folder outside `PROJ` must also be in `TANGRA_BIND`; see [docs/SETUP.md](docs/SETUP.md) |
| The job prints `Unable to locate a modulefile for 'apptainer/1.3.6'` | You can ignore it if `apptainer` works without a module. Otherwise set `TANGRA_APPTAINER_MODULE` to your module's name. Set it to empty to hide the message |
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
| `examples/` | The two-node example and the one-GPU codec demo |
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
