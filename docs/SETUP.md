# Setup

Everything GPU-side runs inside an Apptainer image of `vllm/vllm-openai:v0.26.0`, with a venv that adds afd-plugin.
`PROJ` below is a directory of your choice holding the image, the venv and the model cache. `scripts/setup.sh` runs steps 1
and 2 and creates `logs/`. Details of the image and venv: `configs/container/README.md`.

## 1. Image
```bash
mkdir -p $PROJ/containers
APPTAINER_CACHEDIR=$PROJ/apptainer_cache APPTAINER_MKSQUASHFS_ARGS="-mem 1G" apptainer build \
    $PROJ/containers/vllm-openai_v0.26.0.sif docker://vllm/vllm-openai:v0.26.0
```
The evaluated runs used the image with sha256 e9bbd8ff81ae6191c6b4c7a3a423773fecdfb42c672026d23b6136e4d74b933f.
Versions in the image: vLLM 0.26.0, torch 2.11.0+cu130, CUDA 13.0, NCCL 2.28.9, triton 3.6.0, transformers 5.14.1.

## 2. afd-plugin (from its public repository, pinned to 205bd77)
afd-plugin is not copied into this repository. Install it into a venv layered on the image:
```bash
SIF=$PROJ/containers/vllm-openai_v0.26.0.sif
git clone https://github.com/vllm-project/afd-plugin.git $PROJ/afd-plugin
git -C $PROJ/afd-plugin checkout 205bd770113aee7c9c098c55068ca2ce7c766d9c
apptainer exec --bind $PROJ:$PROJ $SIF python3 -m venv --system-site-packages $PROJ/venv-afd-026
apptainer exec --bind $PROJ:$PROJ $SIF env SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_AFD_PLUGIN=0.0.0+local \
    $PROJ/venv-afd-026/bin/pip install --no-deps -e $PROJ/afd-plugin
sed "1s|.*|#!$PROJ/venv-afd-026/bin/python3|" configs/container/vllm-cli-wrapper > $PROJ/venv-afd-026/bin/vllm
chmod +x $PROJ/venv-afd-026/bin/vllm
```
- `--no-deps` is required: without it pip tries to build vLLM from source.
- `SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_AFD_PLUGIN` is required: the image has no `git`, so setuptools-scm cannot read
  the version from the checkout. `0.0.0+local` is the version the evaluated runs' venv recorded.
- Optional: `lm-eval==0.4.13` (accuracy evaluation) and `py-spy` (stack dumps) in the same venv.

## 3. Models (downloaded before any job; jobs run offline)
- Set `HF_HOME=$PROJ/hf_cache` and download the snapshots; make sure no `*.incomplete` files remain. For example, with the `hf`
  command of the image: `apptainer exec --bind $PROJ:$PROJ $SIF env HF_HOME=$PROJ/hf_cache hf download deepseek-ai/DeepSeek-V2-Lite`.
- If the model cache is outside `PROJ`, add its directory to `TANGRA_BIND` (step 5), or the servers cannot see it.
- Served models: DeepSeek-V2-Lite, DeepSeek-MoE-16B (pass its tokenizer with `--tokenizer`), Qwen3-30B-A3B,
  Qwen3.6-35B-A3B (needs `--language-model-only`, via `AFD_EXTRA_ARGS`) and Mixtral-8x7B (our AFD port, `tangra/afd/afd_mixtral.py`).

## 4. This repository
- `git clone` it. There are no submodules: the codec is in `tangra/codec/`.
- The serving kernels are `tangra/codec/profiling/g_kernels.py`, imported through `AFD_CODEC_PATH`, which the launcher sets.

## 5. Environment for the launcher
- `TANGRA_ROOT=<this repository>` and `PROJ=<dir with containers/, venv-afd-026/, hf_cache/>`, or put your site's settings
  (`PROJ`, `HF_HOME`, caches) in a file and set `TANGRA_SITE_ENV=<that file>`.
  - Everything exported in the job's environment reaches the servers (srun `--export=ALL`, apptainer without `--cleanenv`).
    The evaluated runs also exported `VLLM_DISABLE_COMPILE_CACHE=1` (the compile cache never hit on H2 / H3 and exceeded
    a file-count quota there).
- Optional overrides: `TANGRA_SIF`, `TANGRA_VENV`, `TANGRA_BIND`, `TANGRA_CODEC_PATH`; `TANGRA_APPTAINER_MODULE` (module name,
  empty for none; default `apptainer/1.3.6`). If `apptainer` is already on the `PATH`, set `TANGRA_APPTAINER_MODULE=`.
- `TANGRA_BIND` replaces the default bind list, so it must name every directory the servers read: this repository, `PROJ` and
  the model cache, e.g. `TANGRA_BIND=$TANGRA_ROOT:$TANGRA_ROOT,$PROJ:$PROJ,$HF_HOME:$HF_HOME`.
- `TRITON_CACHE_DIR`: cache of the compiled codec kernels, default `/tmp/tangra_triton_cache_<uid>` on each node. Keep it on a
  node-local disk: with a cache shared by both nodes, the first start can fail with `Stale file handle`.
- Platform-specific settings live in site profiles, `configs/site/<name>.sh`, chosen with `TANGRA_SITE_PROFILE=<name>`
  (unset or `none` = no profile; a profile is never selected automatically).
  - `h1` (the H1 platform: A6000 nodes, RoCE; also the starting point for other RoCE clusters): takes the node addresses from
    the RoCE interface instead of `ib0` and sets NCCL's device and GID index. Set `TANGRA_ROCE_IFACE` (default `bond0`),
    `TANGRA_ROCE_HCA` (default `mlx5_bond_0`) and, if needed, `TANGRA_ROCE_GID` for your cluster.
  - `h3` (the H3 platform: H100 nodes, InfiniBand): `NCCL_NET_GDR_LEVEL=LOC` (GPU Direct RDMA off; NCCL traffic through the
    GPU that shares a PCIe switch with the IB card failed or hung there) and vLLM's `fuse_allreduce_rms` compilation pass off
    (it crashed the attention server at start-up there). Neither is a general H100 requirement.
- If `TANGRA_ROOT` lies inside `PROJ`, set `TANGRA_BIND=$PROJ:$PROJ` (a nested bind may be rejected by Apptainer; not tested).
