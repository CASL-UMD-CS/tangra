# Third-party code, dependencies and data

This repository is licensed under the Apache License 2.0 (`LICENSE`), Copyright 2026 The Tangra Authors; every file of our own
code carries the SPDX header `Apache-2.0` / `Copyright 2026 The Tangra Authors`. Versions are those inside the container used
for every run (`vllm/vllm-openai:v0.26.0`, image sha256
e9bbd8ff81ae6191c6b4c7a3a423773fecdfb42c672026d23b6136e4d74b933f).

## Code taken from or derived from upstream projects

| File | Upstream origin | Upstream license | What this repository does |
|---|---|---|---|
| `tangra/afd/afd_mixtral.py` | Contains a copy of `MixtralModel` from vLLM v0.26.0 `vllm/model_executor/models/mixtral.py`, and follows the structure of afd-plugin 205bd77 `afd_plugin/model_executor/models/qwen3_moe.py` | Apache-2.0 (vLLM; the vLLM file itself is adapted from Hugging Face Transformers / EleutherAI GPT-NeoX code under Apache-2.0); Apache-2.0 (afd-plugin) | The upstream copyright headers are reproduced at the top of the file, with a statement of the changes (AFD layers, role-filtered weight loading). |
| `tangra/afd/codec_wrapper.py` | Re-implements decoder-layer forward passes of afd-plugin 205bd77 (`AFDDeepseekV2DecoderLayer`, `deepseek_v2.py`) and vLLM v0.26.0 (`Qwen3MoeDecoderLayer`, `Qwen3NextDecoderLayer`, `MixtralDecoderLayer`); its `P2pNcclAFDConnector` methods follow the structure of afd-plugin 205bd77 `afd_plugin/connectors/gpu/p2p.py` | Apache-2.0 (both) | The header of each upstream file is quoted at the top of the file, with a statement of the changes (codec ops instead of the plugin's BF16 send / receive; int32 wire buffers). |
| `tangra/controller/afd_rate_ctl.py` | Its replacement of `vllm.v1.worker.dp_utils._run_ar` is derived from vLLM v0.26.0 `vllm/v1/worker/dp_utils.py` | Apache-2.0 | The upstream header is quoted at the top of the file, with a statement of the changes (extra all-reduce row, per-step mode decision). |
| `tangra/afd/sitecustomize.py`, other `tangra/afd/afd_*.py`, the rest of `afd_rate_ctl.py` | Runtime patches of vLLM / afd-plugin internals (they wrap or replace upstream functions at import time and cite the upstream lines in comments) | Apache-2.0 (upstream) | Own code. Checked by comparing every function body in `tangra/afd/` and `tangra/controller/` with same-named functions in vLLM 0.26.0 and afd-plugin 205bd77 (statement lines, comments ignored): besides the files listed above, only the standard import-hook `find_spec` pattern (4-5 lines) matched. A name-based check, not a full clone search. |
| `tangra/afd/third_party/deepep_math.py` | An unmodified copy of `deep_ep/utils/math.py` from DeepEP (github.com/deepseek-ai/DeepEP), commit b306af06afd412c88e51e71802951606e40b7358 (file sha256 ed0dfb4b...) | MIT, Copyright (c) 2025 DeepSeek | Kept byte-identical, without an added header; DeepEP's `LICENSE` at that commit is beside it (`tangra/afd/third_party/DEEPEP_LICENSE`) and in `docs/licenses/DeepEP_LICENSE.txt`. From DeepEP: `per_token_cast_to_fp8` and `per_token_cast_back`, the only two functions Tangra calls (the file's other helpers are unused). Ours (`codec_wrapper.py`, `AFD_CODEC_BASELINE=deepep_fp8`): the hook points, the int32 wire layout of values and scales, the transport, the warm-up self-check, and the use of the same two functions for the return direction (DeepEP-8/8; DeepEP itself compresses only the forward direction). |
| `configs/container/vllm-cli-wrapper` | pip-generated console-script entry point for `vllm.entrypoints.cli.main` | — | Shebang replaced by a placeholder. |
| `tangra/codec/` | Own code (Triton kernels; Hadamard via the Sylvester construction). Merged in from the separate codec repository at commit 87653d9. | — | Covered by this repository's license. |

**NOTICE files:** neither upstream project has one at the versions used. The vLLM v0.26.0 source tree (tag `v0.26.0`, commit
568afb3a13806beb53bb2e6bd518269357b237c0) contains `LICENSE` (Apache-2.0) and `vllm/third_party/flash_linear_attention/LICENSE`,
and no `NOTICE` file anywhere in the tree. afd-plugin at 205bd770113aee7c9c098c55068ca2ce7c766d9c contains only `LICENSE`: Apache-2.0, followed by a third-party notice (MIT,
Copyright 2025 Huawei Technologies Co., Ltd.) that covers only its Ascend CAM operators under `csrc/npu/ascend_kernels/afd_async_*/`
and their PyTorch bindings; no file this repository derives from is under that notice. Both were
checked in the source trees fetched from GitHub. Copies of the two upstream licenses: `docs/licenses/vllm-v0.26.0_LICENSE.txt`
and `docs/licenses/afd-plugin_LICENSE.txt`. DeepEP at b306af06 has one `LICENSE` (MIT, Copyright (c) 2025 DeepSeek) at the top
of its tree; it was read from the source tree fetched from GitHub and is copied unchanged.

## Runtime dependencies (not included)

| Package | Version | License (package metadata) |
|---|---|---|
| vLLM | 0.26.0 | Apache-2.0 |
| afd-plugin (vllm-project/afd-plugin) | commit 205bd770113aee7c9c098c55068ca2ce7c766d9c, installed from its public repository (`docs/SETUP.md`) | Apache-2.0 |
| torch | 2.11.0+cu130 | BSD-3-Clause |
| triton | 3.6.0 | *license field empty in the metadata; not verified* |
| transformers | 5.14.1 | Apache 2.0 |
| NCCL (nvidia-nccl-cu13) | 2.28.9 | LicenseRef-NVIDIA-Proprietary (dependency only; not redistributed) |
| lm-eval (optional) | 0.4.13 | MIT |
| py-spy (optional, diagnostics) | 0.4.2 | *license field empty in the metadata; not verified* |

## Models and datasets (not redistributed)
- **Models:** DeepSeek-V2-Lite, DeepSeek-MoE-16B, Qwen3-30B-A3B, Qwen3.6-35B-A3B, Mixtral-8x7B; downloaded by the user.
- **Datasets / traces:** WikiText, ShareGPT, GSM8K, HumanEval, LongBench, Azure LLM inference traces. None is included.
- Their licenses and redistribution terms are not checked here.
