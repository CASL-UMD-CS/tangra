# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
"""
PyTorch reference of the Riptide codec: Hadamard rotation, then per-token absmax INT-b.
Used by tests/test_core.py to check the Triton kernels in g_kernels.py. Not used in serving.
"""

import math

import torch


def fwht(x: torch.Tensor) -> torch.Tensor:
    """
    Normalized fast Walsh-Hadamard transform along the last dim.
    Zero-pads to the next power of two; orthogonal and self-inverse at the padded size.
    """
    d = x.shape[-1]
    n = 1 << (d - 1).bit_length()
    if n != d:
        x = torch.nn.functional.pad(x, (0, n - d))
    lead = x.shape[:-1]
    h = 1
    while h < n:
        x = x.reshape(*lead, n // (2 * h), 2, h)
        a, b = x[..., 0, :], x[..., 1, :]
        x = torch.stack((a + b, a - b), dim=-2)
        h *= 2
    return x.reshape(*lead, n) / math.sqrt(n)


def rot_symbols(x, b):
    """x: (n, d). Returns integer symbols q (n, n_pad), per-token scale (n, 1), rotated r."""
    r = fwht(x.float())
    maxv = 2 ** (b - 1) - 1
    scale = r.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10) / maxv
    q = torch.round(r / scale).clamp(-maxv - 1, maxv)
    return q, scale, r


def rot_quant(x, b):
    """Quantize-dequantize along the last dim with rotation; returns tensor like x."""
    d = x.shape[-1]
    q, scale, _ = rot_symbols(x.reshape(-1, d), b)
    return fwht(q * scale)[..., :d].reshape(x.shape).to(x.dtype)
