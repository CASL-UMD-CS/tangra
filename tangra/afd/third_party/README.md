# Third-party code

| File | Origin | License |
|---|---|---|
| `deepep_math.py` | An unmodified copy of `deep_ep/utils/math.py` from DeepEP (https://github.com/deepseek-ai/DeepEP), commit b306af06afd412c88e51e71802951606e40b7358 (sha256 of the file: ed0dfb4bf98937694a04c162fa1e19fa42df4cd0f92fcb25cb1ec09511eded1f). | MIT License, Copyright (c) 2025 DeepSeek. Full text: `DEEPEP_LICENSE` (DeepEP's `LICENSE` at that commit). |

Tangra calls only two functions of this file, `per_token_cast_to_fp8` and `per_token_cast_back`, for the DeepEP-8 and
DeepEP-8/8 baselines (`AFD_CODEC_BASELINE=deepep_fp8` in `../codec_wrapper.py`). Everything around them is Tangra's
own code: the hook points, the wire layout, the transport, the warm-up self-check, and the use of the same functions for the
return direction (DeepEP-8/8).
