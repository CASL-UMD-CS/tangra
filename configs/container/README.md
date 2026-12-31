# Container

No custom Dockerfile is built here. We pull the upstream `vllm/vllm-openai`
image and run the `afd-plugin` on top of it via a venv layered with
`--system-site-packages`. On hosts whose glibc is too old for the prebuilt
vLLM 0.26.0 wheels (manylinux_2_31+; e.g. RHEL 8), the image is the simplest way
to run it.

## Pull (on a machine with internet access; compute nodes may have none)

```bash
module load apptainer/1.3.6      # or however Apptainer is provided on your system
apptainer --config $PROJ/.apptainer/apptainer.conf pull \
    $PROJ/containers/vllm-openai_v0.26.0.sif docker://vllm/vllm-openai:v0.26.0
```

The custom `--config` (a copy of the system `apptainer.conf` with
`mksquashfs procs` capped, e.g. to 8) may be needed: the default `procs = 0`
(use all available) can exceed a per-user process limit, and the pull then
fails with `mksquashfs: Failed to create thread`.

Point `APPTAINER_CACHEDIR` under `$PROJ` (`scripts/setup.sh` does): the default is
in `$HOME`, which may be too small for the image. The image is unpacked in
`APPTAINER_TMPDIR` (default `/tmp`). Use a local disk for it: some network file
systems reject file names that contain `:`, and the pull then fails with
`invalid argument`.

If the packing step is killed (`mksquashfs command failed: exit status 137`), it
used more memory than you are allowed. `scripts/setup.sh` limits it to 1 GB with
`APPTAINER_MKSQUASHFS_ARGS="-mem 1G"` and `apptainer build`; `apptainer pull`
ignores that setting.

## venv

```bash
git clone https://github.com/vllm-project/afd-plugin.git $PROJ/afd-plugin
git -C $PROJ/afd-plugin checkout 205bd770113aee7c9c098c55068ca2ce7c766d9c
apptainer exec --bind $PROJ:$PROJ $SIF python3 -m venv --system-site-packages $PROJ/venv-afd-026
apptainer exec --bind $PROJ:$PROJ $SIF env SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_AFD_PLUGIN=0.0.0+local \
    $PROJ/venv-afd-026/bin/pip install --no-deps -e $PROJ/afd-plugin
```

`afd-plugin` comes from its public repository, pinned to commit 205bd77 (the
version every run of the paper used; it targets vLLM 0.26.0). `--no-deps` is required since a plain
`pip install -e .` would try to resolve and build `vllm` itself from source
(no prebuilt wheel exists for this glibc, same problem as above).

The image has no `git`, so setuptools-scm cannot infer the plugin's version
from the checkout (`LookupError: setuptools-scm was unable to detect version`);
the `SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_AFD_PLUGIN=0.0.0+local` above
avoids that (it is the version the paper's venv recorded).

A `vllm` CLI wrapper is placed in `venv-afd-026/bin/vllm` with its shebang
pointed at the venv's own python (not the container's `/usr/bin/python3`,
which the container's own `/usr/local/bin/vllm` script uses and which cannot
see the editable `afd_plugin` install living in the venv's site-packages).

Install it from the template in this folder (its shebang is a placeholder):

```bash
sed "1s|.*|#!$PROJ/venv-afd-026/bin/python3|" configs/container/vllm-cli-wrapper > $PROJ/venv-afd-026/bin/vllm
chmod +x $PROJ/venv-afd-026/bin/vllm
```
