# Checks

## CPU checks (no GPU)

| Check | What it verifies | Needs |
|---|---|---|
| `python3 tests/checks/controller_defaults_check.py` | Run directly (no launcher), the controller loads `configs/controller/rc_quality_l0_v1.env` and has the budget-aware tie-break on, for all five models; `AFD_RC_TIE_BUDGET=0` and `AFD_RC_QUALITY_FILE` still override. | Python >= 3.8 |
| `bash tests/checks/preset_env_check.sh` | Every `CONFIG` preset of the README (`preset_apply`) exports exactly its codec / controller settings, also when applied after another preset in the same shell. | bash |
| `PROJ=... bash tests/checks/default_path_check.sh` | Through the launcher (`preset_apply`), every module of the default path resolves inside this repository (afd-plugin from the venv) and the controller sees the evaluated settings, for every config and model. Prints one JSON line per case. | the image and the afd-plugin venv (`docs/SETUP.md`), Apptainer |

## GPU tests of the codec
`tangra/codec/tests/test_core.py` and `test_g2.py` check the Triton kernels against PyTorch references (1 GPU; run from
`tangra/codec/`). Not run on this repository layout.

## DeepEP baseline self-check (at server start)
With `AFD_CODEC_BASELINE=deepep_fp8`, every rank runs DeepEP's cast and cast-back at each warm-up size before CUDA-graph
capture and prints one line, `[afd-baseline] ... deepep_fp8 mode=compiled self-check PASS: worst rel L2 err ...`; it stops the
server if the round-trip error is 5 % or more. Check that every rank prints PASS.
