# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
"""Encode and decode random activations with the Riptide kernels on one GPU. Needs PyTorch and Triton; no Slurm, no model.

Usage: python3 examples/codec_demo.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tangra", "codec", "profiling"))
import g_kernels as K

TOKENS, HIDDEN = 1024, 2048

torch.manual_seed(0)
x = torch.randn(TOKENS, HIDDEN, device="cuda").to(torch.bfloat16)
raw = x.numel() * x.element_size()
print(f"{TOKENS} tokens, hidden size {HIDDEN}, random normal activations")
print(f"BF16   {raw:>9,} bytes")
for bits in (8, 6):
    wire, symbols, scales = K.encode(x, bits)                # wire = packed symbols + one FP32 scale per token
    y = K.decode(symbols, scales, bits, TOKENS)
    size = wire.numel() * wire.element_size()
    err = ((y.float() - x.float()).norm() / x.float().norm()).item()
    print(f"INT{bits}   {size:>9,} bytes   {size / raw:.3f} of BF16   relative error {100 * err:.2f} %")
