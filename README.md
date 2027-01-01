<h1 align="center">Tangra</h1>

<p align="center"><b>Faster mixture-of-experts serving via adaptive bidirectional compression between attention and FFN GPU pools.</b></p>

<p align="center">Johnson Umeike, Lindsey Song, Shubh Sharma, Bahar Asgari</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.50965"><b>Paper</b></a> |
  <a href="https://jumeike.github.io/tangra/"><b>Project page</b></a>
</p>

<p align="center">
  <a href="#results">Results</a> |
  <a href="#how-it-works">How it works</a> |
  <a href="#demo">Demo</a> |
  <a href="#quick-start">Quick start</a> |
  <a href="#options">Options</a> |
  <a href="#troubleshooting">Troubleshooting</a> |
  <a href="#citation">Citation</a>
</p>

Attention–FFN disaggregation (AFD) places the attention layers and feed-forward experts of a mixture-of-experts (MoE) model on separate GPU pools. As a result, every MoE layer crosses the network twice. Tangra compresses both directions and can adjust each direction's precision per step.

Tangra has two components:

- **Riptide**, a bidirectional codec that compresses both forward and return transfers using one rotated format and one set of folded weights.
- **Rate controller**, a CPU-side controller on the attention node that picks the fastest precision mode per step within a quality budget.

<p align="center">
  <img src="assets/riptide.gif" width="100%" alt="Animation of one token in one MoE layer. The attention GPU rotates the activation, quantizes it to 6 bits and sends it. The FFN GPU runs the experts on the rotated values and returns their output at 8 bits. The attention GPU rotates the output back and adds the residual.">
</p>

The animation traces one token through a single MoE layer at 6 bits forward and 8 bits return, using a synthetic 16-value example. Reported byte counts correspond to Mixtral-8x7B (hidden size 4,096).

- **Up to 2.2× faster** median time per output token than uncompressed BF16.
- **Up to 2.03× higher** output-token throughput.
- **No retraining.** Tangra works with the released model weights.
- **No vLLM fork.** Tangra patches vLLM 0.26.0 and [afd-plugin](https://github.com/vllm-project/afd-plugin) when they load, and does not modify their files.

## Results

<p align="center">
  <img src="assets/speedup.png" width="85%" alt="Speedup in median time per output token relative to BF16 for four LongBench settings.">
</p>

The chart shows the speedup in median time per output token (TPOT) on LongBench. Riptide-6/8 means 6 bits forward and 8 bits return. Fwd-8 compresses only the forward direction. Long prompts and many users gain the most because their messages are large. Short prompts at low concurrency show minimal gains. Full results across all settings appear in the paper.

The paper calls the three hardware setups H1, H2, and H3:

| Name in the paper | GPU | GPU memory | Network |
|:---:|---|---|---|
| H1 | NVIDIA RTX A6000 | 48 GB | RoCE |
| H2 | NVIDIA A100 | 40 GB | HDR 200 InfiniBand |
| H3 | NVIDIA H100 | 80 GB | HDR 200 InfiniBand |

The paper's results were measured with GPUDirect RDMA disabled because it was unavailable or unreliable on our clusters. On your cluster, NCCL uses it automatically when it is supported, unless you set `TANGRA_SITE_PROFILE=h3`.

## How it works

<p align="center">
  <img src="assets/overview.png" width="100%" alt="(a) Eight numbered steps in one MoE layer. The attention GPU encodes the activation in one fused kernel and sends it. The FFN GPU decodes it, runs the router and the experts, encodes the output and sends it back. The attention GPU decodes the output and passes it to the next layer. The rate controller runs on the CPU of the attention node and sends its mode to both workers. (b) It picks one pair of forward and return bit widths for every step.">
</p>

**Riptide, the codec**, compresses both directions. The numbers match part (a) of the figure.

| Step | What happens |
|:---:|---|
| ① | **Encode on the attention GPU.** One kernel adds the residual, applies RMSNorm, rotates the values with a Hadamard transform, quantizes them to 8 or 6 bits, and packs them into the send buffer. |
| ② | **Send forward.** The packed values and one scale per token cross the network. |
| ③ | **Receive.** The message arrives in the receive buffer of the FFN GPU. |
| ④ | **Decode.** The FFN GPU unpacks the values and multiplies them by the scale. The values stay rotated. |
| ⑤ | **Run the router and the experts.** The router selects the top-k experts for each token (k = 2 for Mixtral-8x7B), and their outputs are summed. Because the inverse rotation is folded into the weights once at load time, precision can change between steps without reloading weights. |
| ⑥ | **Encode the output.** The summed output is rotated, quantized, and packed. The return direction has its own precision. |
| ⑦ | **Send the return message.** The packed output returns to the attention GPU. |
| ⑧ | **Decode and continue.** One kernel unpacks the output, rotates it back, adds the residual, and applies the next RMSNorm. The result goes to attention in the next layer. |

**The rate controller** runs on the CPU of the attention node. A mode is one pair of forward and return precisions. The controller learns the fastest mode for each step type and size online and sends the selected mode to the attention and FFN workers. It keeps the average calibrated quality cost within a budget that you can set. The default quality budget is 0.11.

## Demo

### Try the Riptide codec on one GPU

This demo shows how to encode and decode random activations with the Riptide kernels. It requires one GPU, PyTorch, and Triton (no Slurm or model needed). Tested with PyTorch 2.11.0 and Triton 3.6.0, both included in the vLLM container from [Quick start](#quick-start).

```bash
python3 examples/codec_demo.py
```

Results for 1,024 tokens with hidden size 2,048 and random normal activations:

| Format | Size (bytes) | Size relative to BF16 | Relative error |
|:---|---:|---:|---:|
| BF16 | 4,194,304 | 1.000 | – |
| INT8 | 2,101,248 | 0.501 | 0.84% |
| INT6 | 1,576,960 | 0.376 | 3.39% |

## Quick start

### Prerequisites

- A Slurm cluster with [Apptainer](https://apptainer.org)
- Two nodes with NVIDIA GPUs, connected by InfiniBand or RoCE

### 1. Get the code

```bash
git clone https://github.com/CASL-UMD-CS/tangra.git
cd tangra
```

### 2. Choose where to install

Pick a directory that both nodes can read. It needs about 50 GB for the container, its download cache, and the model.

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

Use this command if your nodes are connected by RoCE. Set your interface and device names if they differ from the defaults in `configs/site/h1.sh`:

```bash
TANGRA_SITE_PROFILE=h1 CONFIG=tangra sbatch examples/afd_serve_2node.sbatch
```

Use this command if your nodes are connected by InfiniBand. It uses the default network settings (`AFD_TRANSPORT=ib`), which expect an `ib0` interface:

```bash
CONFIG=tangra sbatch examples/afd_serve_2node.sbatch
```

For more GPUs per node, see [docs/LAUNCH.md](docs/LAUNCH.md).

The job starts an attention server on one node and an FFN server on the other. It sends one request, prints the reply, and stops. The reply of a test run, shortened:

```text
{"object":"text_completion", ... "text":" Paris.\nThe currency of France is the Euro.\nThe languages spoken in", ... "usage":{"prompt_tokens":5,"total_tokens":21,"completion_tokens":16, ...
```

The server logs are in `results/example_<job id>/`. With `CONFIG=tangra`, the `mode_counts` lines of `tangra_attn.log` show which modes the rate controller used.

### 7. Compare with no compression

On RoCE, add `TANGRA_SITE_PROFILE=h1` to this command and to every later `sbatch` command.

```bash
CONFIG=bf16 sbatch examples/afd_serve_2node.sbatch
```

### Serve your own prompts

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

### Use another model

Download the model as in step 5. Then set its folder, its key, and any extra flags from the table:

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

DeepSeek-MoE-16B needs a corrected copy of its tokenizer because the container's version of Transformers drops the spaces. With `AFD_MODEL_PATH` set to the model:

```bash
mkdir -p $PROJ/ds16b_tokenizer && cp $AFD_MODEL_PATH/tokenizer*.json $PROJ/ds16b_tokenizer/
sed -i 's/LlamaTokenizerFast/PreTrainedTokenizerFast/' $PROJ/ds16b_tokenizer/tokenizer_config.json
export AFD_EXTRA_ARGS="--tokenizer $PROJ/ds16b_tokenizer"
```

## Options

### Choose a method

| I want to | `CONFIG` | Forward / return |
|---|---|---|
| Let Tangra choose at every step | `tangra` | rotated BF16, 8/8, 6/8, or 6/6 |
| Compress the most | `rip66` | INT6 / INT6 |
| Compress the forward direction more | `rip68` | INT6 / INT8 |
| Compress with the smallest quality change | `rip88` | INT8 / INT8 |
| Run without compression | `bf16` | BF16 / BF16 |

Rotated BF16 is Tangra's uncompressed 16/16 mode. It uses the same folded weights as 8/8, 6/8, and 6/6, while `bf16` runs the original model without rotation.

To change the quality budget, use `CONFIG=rc_b<B>`, where `<B>` is the budget. The controller writes every decision to `rc_decisions.csv` in the results folder.

<details>
<summary>Baselines and ablation variants from the paper</summary>

| Method | `CONFIG` | Forward / return |
|---|---|---|
| Fwd-8 | `fwd8` | INT8 with Riptide's forward codec / BF16 |
| DeepEP-8 | `dfp8f` | FP8 with DeepEP's codec / BF16. Needs an FP8 GPU such as H100 |
| DeepEP-8/8 | `dfp8b` | FP8 / FP8, our extension of DeepEP's codec. Needs an FP8 GPU such as H100 |
| RotQ | `rotq` | INT8 / INT8, separate codec kernels, inverse rotation on the receiver |
| RotQ+Fold | `rotqfold` | INT8 / INT8, separate codec kernels, forward inverse rotation folded into the weights |

</details>

### Main options

Set these as environment variables before `sbatch`.

| Variable | What it does | Default |
|---|---|---|
| `PROJ` | Folder with the container, afd-plugin, and the models | none, required |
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

## Supported setups

| | |
|---|---|
| **Models** | DeepSeek-V2-Lite, DeepSeek-MoE-16B, Qwen3-30B-A3B, Qwen3.6-35B-A3B, Mixtral-8x7B |
| **Hardware in the paper** | H1, H2, and H3, listed under [Results](#results) |
| **Software** | vLLM 0.26.0 container, afd-plugin at commit 205bd77, Apptainer 1.3.6 |
| **Layouts** | One node for attention and one for FFN, with at least as many attention GPUs as FFN GPUs |

On H100, set `TANGRA_SITE_PROFILE=h3` if the servers hang or crash at start-up. The paper's H100 runs used it.

## Troubleshooting

| Problem | Fix |
|---|---|
| The job prints `Device "ib0" does not exist` and an empty `NODE0_IB=` | The node has no InfiniBand interface. On RoCE, set `TANGRA_SITE_PROFILE=h1`. The warning is then harmless. Confirm that the line `site profile h1: addresses ...` follows it |
| A port is already in use | Another job on the node uses port 8000 or 29600. Set `HTTP_PORT` and `AFD_PORT` to other values |
| The job leaves no output | Run `scripts/setup.sh`, which creates the `logs/` folder, or create it yourself |
| `scripts/setup.sh` stops with `mksquashfs command failed: exit status 137` | The packing step ran out of memory. Run the script on a machine that allows you more memory |
| `scripts/setup.sh` stops with `invalid argument` while it unpacks the container | Set `APPTAINER_TMPDIR` to a folder on a local disk. Some network file systems reject the container's file names |
| The container cannot find the model | A model folder outside `PROJ` must also be in `TANGRA_BIND`; see [docs/SETUP.md](docs/SETUP.md) |
| The job prints `Unable to locate a modulefile for 'apptainer/1.3.6'` | You can ignore it if `apptainer` works without a module. Otherwise set `TANGRA_APPTAINER_MODULE` to your module's name. Set it to empty to hide the message |
| Building `fast_hadamard_transform` runs out of memory (GPU tests only) | Build with `NVCC_THREADS=1 MAX_JOBS=1`; see [docs/EVALUATION.md](docs/EVALUATION.md) |
| A server stops with `Stale file handle` in `triton/compiler` | Both nodes share one Triton cache. Leave `TRITON_CACHE_DIR` unset, or set it to a local disk |
| With `CONFIG=tangra`, the server logs show a `JSONDecodeError` traceback at start-up | It comes from vLLM's usage reporting. The servers still work, so you can ignore it |

## Repository layout

| Path | Contents |
|---|---|
| `tangra/codec/` | Riptide kernels, a transfer benchmark, and GPU tests |
| `tangra/controller/` | The rate controller |
| `tangra/afd/` | Patches for vLLM and afd-plugin, Mixtral support, and the DeepEP baseline |
| `tangra/launcher/` | Launch helpers and the `CONFIG` presets |
| `configs/` | Calibrated quality costs, site profiles, and container files |
| `examples/` | The two-node example and the one-GPU codec demo |
| `scripts/` | Setup and check scripts |
| `tests/checks/` | Checks that need no GPU |
| `docs/` | Setup, launch, and integration guides, and third-party licenses |

## Citation

```bibtex
@misc{umeike2026tangra,
  title  = {Tangra: Adaptive Bidirectional Activation Compression for Attention--FFN Disaggregated MoE Serving},
  author = {Umeike, Johnson and Song, Lindsey and Sharma, Shubh and Asgari, Bahar},
  year   = {2026},
  eprint = {2612.50965},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DC},
  url    = {https://arxiv.org/abs/2612.50965}
}
```

## License

Tangra is released under the [Apache License 2.0](LICENSE). Copyright 2026 The Tangra Authors. Code from vLLM, afd-plugin, and DeepEP keeps its original notices. See [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).

## Acknowledgement

Tangra builds on [vLLM](https://github.com/vllm-project/vllm) and [afd-plugin](https://github.com/vllm-project/afd-plugin). The DeepEP baselines use code from [DeepEP](https://github.com/deepseek-ai/DeepEP). Riptide's use of rotation and weight folding is inspired by [QuaRot](https://arxiv.org/abs/2404.00456), [SpinQuant](https://arxiv.org/abs/2405.16406), and [SliceGPT](https://arxiv.org/abs/2401.15024).
