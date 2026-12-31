# Checks

## CPU checks (no GPU)

| Check | What it verifies | Needs |
|---|---|---|
| `python3 tests/checks/controller_defaults_check.py` | Run directly (no launcher), the controller loads `configs/controller/rc_quality_l0_v1.env` and has the budget-aware tie-break on, for all five models; `AFD_RC_TIE_BUDGET=0` and `AFD_RC_QUALITY_FILE` still override. | Python >= 3.8 |
| `bash tests/checks/preset_env_check.sh` | Every `CONFIG` preset of the README (`preset_apply`) exports exactly its codec / controller settings, also when applied after another preset in the same shell. | bash |
| `PROJ=... bash tests/checks/default_path_check.sh` | Through the launcher (`preset_apply`), every module of the default path resolves inside this repository (afd-plugin from the venv) and the controller sees the evaluated settings, for every config and model. Prints one JSON line per case. | the image and the afd-plugin venv (`docs/SETUP.md`), Apptainer |

## GPU tests of the codec
`tangra/codec/tests/test_core.py` and `test_g2.py` check the Triton kernels against PyTorch references (1 GPU; run from
`tangra/codec/`). Both print the differences between the kernels and the references; read them, since a large
difference does not stop the tests (only the PyTorch references themselves are checked with assertions). In the release
check at most about 1 in 10,000 symbols of the Triton kernels differed from the FP32 reference. The BF16 reference (`bf16-ref`)
and the `fht` path rotate in BF16 and differ more, by up to 7 %. The last lines are `ALL CORE TESTS PASSED` and `G2 TESTS DONE`.

They import `datasets` and `fast_hadamard_transform`, which the image does not have. Install them into a separate venv, so the
serving venv stays as evaluated (`SIF` and `PROJ` as in `docs/SETUP.md`):
```bash
V=$PROJ/venv-codec-tests
apptainer exec --bind $PROJ:$PROJ $SIF python3 -m venv --system-site-packages $V
apptainer exec --bind $PROJ:$PROJ $SIF $V/bin/pip install wheel datasets==4.8.5   # datasets 5 does not work with the image's huggingface_hub
apptainer exec --bind $PROJ:$PROJ $SIF env CUDA_HOME=/usr/local/cuda MAX_JOBS=1 NVCC_THREADS=1 $V/bin/pip install \
    --no-build-isolation --no-deps \
    https://github.com/Dao-AILab/fast-hadamard-transform/archive/e7706faf8d1c3b9f241e36860640ad1dac644ede.tar.gz
cd tangra/codec                                                                    # on a node with a GPU
for t in test_core test_g2; do
    apptainer exec --nv --bind $PROJ:$PROJ,$TANGRA_ROOT:$TANGRA_ROOT $SIF $V/bin/python3 tests/$t.py
done
```
`MAX_JOBS=1 NVCC_THREADS=1` keeps the build within a small memory limit, e.g. on a login node.

## DeepEP baseline self-check (at server start)
With `AFD_CODEC_BASELINE=deepep_fp8`, every rank runs DeepEP's cast and cast-back at each warm-up size before CUDA-graph
capture and prints one line, `[afd-baseline] ... deepep_fp8 mode=compiled self-check PASS: worst rel L2 err ...`; it stops the
server if the round-trip error is 5 % or more. Check that every rank prints PASS.
