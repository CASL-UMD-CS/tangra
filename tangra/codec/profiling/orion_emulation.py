# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
"""
ORION-style selective activation compression emulation for MoE models.

Importance is coverage-based (not H2O fixed-budget):
  keep the minimum tokens whose cumulative attention mass >= coverage target.
  This matches the α80 metric from run_profiling.py.

Five compression schemes are evaluated:
  int8           — quantize low-importance tokens to INT8 (per-token scale)
  eviction       — drop low-importance tokens entirely, zero-fill on receive
  topk_sparse    — sparse format for low-importance tokens (sweep k_ratio)
  mixed_precision— three-tier: FP16 / INT8 / INT4 by importance rank
  netzip         — lz4-compress upper bytes of low-importance token activations

Two opt-in schemes (not part of "all") quantize the important tokens as well:
  high_int8      — every token INT8 per-token (control)
  rot_high_int8  — LOW INT8; HIGH Walsh-Hadamard rotated → INT8 → inverse rotation
  rot_all_int8   — every token rotated → INT8 → inverse rotation (no mask used)
  rot_all_int4_low — every token rotated; HIGH → INT8, LOW → INT4; inverse rotation
  rand_int4_low  — as rot_all_int4_low, but HIGH is a random set of the same size
  mag_int4_low   — as rot_all_int4_low, but HIGH is the top-k tokens by hidden-state L2 norm
  rot_all_int4   — every token rotated → INT4 → inverse rotation (no mask used)
  rot_all_int{2,3}_low, rand_int{2,3}_low — INT2/INT3 versions of the above (LOW at 2/3 bits)
  oracle_int{2,3,4}_low — as rot_all_int*_low, but HIGH = top-k tokens by oracle damage
                   ||INT-b reconstruction error|| × ||dLoss/d(MoE input)||, k matched to the
                   importance mask. Uses gradients from an extra clean forward+backward pass
                   per sample — not deployable; bounds what any selector can buy.

--policy selects the importance mask:
  mass — OrionMass: coverage-based (cumulative attention mass), swept over COVERAGE_SWEEP
  rank — OrionRank: fixed-budget top-k by attention column-sum (the h2o mask in
         orion_policy_comparison.py), swept over its KBUDGET_SWEEP

Usage:
    python profiling/orion_emulation.py --model mixtral
    python profiling/orion_emulation.py --model mixtral --schemes int8 eviction
    python profiling/orion_emulation.py --model deepseek --dataset gsm8k
"""

import os
import sys
import time
import json
import warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import argparse
import functools
import math
import types
import numpy as np
import torch
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import lz4.frame
    HAS_LZ4 = True
except ImportError:
    HAS_LZ4 = False
    warnings.warn("lz4 not installed — netzip scheme will be skipped. pip install lz4")


# ──────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────
MODEL_NAMES = {
    "mixtral": "mistralai/Mixtral-8x7B-v0.1",
    "deepseek": "deepseek-ai/deepseek-moe-16b-base",
    "qwen":     "Qwen/Qwen1.5-MoE-A2.7B",
}
MODEL_TRUST_REMOTE_CODE = {"mixtral": False, "deepseek": True, "qwen": False}

# Coverage = fraction of cumulative attention mass the important tokens must cover
COVERAGE_SWEEP = [0.70, 0.75, 0.80, 0.85, 0.90]
K_RATIOS       = [0.25, 0.50, 0.75]   # for topk_sparse
ALL_SCHEMES    = ["int8", "eviction", "topk_sparse", "mixed_precision", "netzip"]
EXTRA_SCHEMES  = ["high_int8", "rot_high_int8", "rot_all_int8", "rot_all_int4_low",
                  "rand_int4_low", "mag_int4_low", "rot_all_int4",
                  "rot_all_int2_low", "rand_int2_low", "oracle_int2_low",
                  "rot_all_int3_low", "rand_int3_low", "oracle_int3_low",
                  "oracle_int4_low"]
                                                  # opt-in only; not included in "all"


# ──────────────────────────────────────────────────────────────
# Args
# ──────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="ORION multi-scheme emulation")
    parser.add_argument("--model",   choices=["mixtral", "deepseek", "qwen"], required=True)
    parser.add_argument("--dataset", choices=["wikitext", "sharegpt", "gsm8k"], default="wikitext")
    parser.add_argument("--num_samples", type=int, default=200)
    parser.add_argument("--max_length",  type=int, default=512)
    parser.add_argument("--schemes", nargs="+", default=["all"],
                        choices=["all"] + ALL_SCHEMES + EXTRA_SCHEMES,
                        help="Which schemes to run (default: all)")
    parser.add_argument("--policy", choices=["mass", "rank"], default="mass",
                        help="mass = OrionMass coverage mask; rank = OrionRank fixed-budget top-k")
    parser.add_argument("--output_dir", type=str, default="results/profiling_2026-05/orion_emulation")
    return parser.parse_args()


# ──────────────────────────────────────────────────────────────
# Model path resolution
# ──────────────────────────────────────────────────────────────
def resolve_model_path(hf_model_id: str, hf_home: str) -> str:
    dir_name = "models--" + hf_model_id.replace("/", "--")
    snapshots_dir = os.path.join(hf_home, "hub", dir_name, "snapshots")
    if not os.path.isdir(snapshots_dir):
        raise FileNotFoundError(f"No snapshots for {hf_model_id} at {snapshots_dir}")
    hashes = [d for d in os.listdir(snapshots_dir)
              if os.path.isdir(os.path.join(snapshots_dir, d))]
    if not hashes:
        raise FileNotFoundError(f"Snapshot dir empty: {snapshots_dir}")
    best = max(hashes, key=lambda h: os.path.getmtime(os.path.join(snapshots_dir, h)))
    resolved = os.path.join(snapshots_dir, best)
    print(f"Resolved {hf_model_id} → {resolved}")
    return resolved


# ──────────────────────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────────────────────
def _enc(tokenizer, text, max_length):
    e = tokenizer(text, max_length=max_length, truncation=True,
                  padding=False, return_tensors="pt")
    return e if e["input_ids"].shape[1] >= 64 else None


def load_wikitext_data(tokenizer, num_samples, max_length):
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test",
                      cache_dir=os.path.join(os.environ["HF_HOME"], "datasets"))
    samples = []
    for item in ds:
        enc = _enc(tokenizer, item["text"].strip(), max_length)
        if enc:
            samples.append(enc)
        if len(samples) >= num_samples:
            break
    print(f"Loaded {len(samples)} wikitext-2 samples")
    return samples


def load_sharegpt_data(tokenizer, num_samples, max_length):
    ds = load_dataset("RyokoAI/ShareGPT52K", split="train",
                      cache_dir=os.path.join(os.environ["HF_HOME"], "datasets"))
    samples = []
    for item in ds:
        if len(samples) >= num_samples:
            break
        text = " ".join(t["value"] for t in item["conversations"]
                        if isinstance(t, dict) and isinstance(t.get("value"), str))
        if len(text) >= 100:
            enc = _enc(tokenizer, text, max_length)
            if enc:
                samples.append(enc)
    print(f"Loaded {len(samples)} ShareGPT samples")
    return samples[:num_samples]


def load_gsm8k_data(tokenizer, num_samples, max_length):
    ds = load_dataset("gsm8k", "main", split="train",
                      cache_dir=os.path.join(os.environ["HF_HOME"], "datasets"))
    samples = []
    for item in ds:
        if len(samples) >= num_samples:
            break
        text = item["question"] + " " + item["answer"]
        if len(text) >= 100:
            enc = _enc(tokenizer, text, max_length)
            if enc:
                samples.append(enc)
    print(f"Loaded {len(samples)} GSM8K samples")
    return samples[:num_samples]


def load_data(tokenizer, dataset, num_samples, max_length):
    loaders = {"wikitext": load_wikitext_data,
               "sharegpt": load_sharegpt_data,
               "gsm8k":    load_gsm8k_data}
    return loaders[dataset](tokenizer, num_samples, max_length)


# ──────────────────────────────────────────────────────────────
# Quantization helpers
# ──────────────────────────────────────────────────────────────
def quantize_per_token(x: torch.Tensor, bits: int) -> torch.Tensor:
    """
    Simulate quantization to `bits`-bit integers per token, then dequantize.
    Per-token scaling: each token vector gets its own scale factor.
    x: (..., hidden_dim)
    """
    max_val = 2 ** (bits - 1) - 1   # 127 for INT8, 7 for INT4
    x_f = x.float()
    scale = x_f.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-10) / max_val
    q = (x_f / scale).round().clamp(-max_val - 1, max_val)
    return (q * scale).to(x.dtype)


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


def netzip_compress_decompress(low_cpu: torch.Tensor, element_size: int):
    """
    Compress low-importance token activations with lz4 on upper bytes.
    Returns (reconstructed_tensor_on_cpu, compressed_total_bytes, lz4_ratio).
    lz4 is lossless → reconstructed == low_cpu exactly.
    """
    raw = low_cpu.contiguous().view(torch.uint8).flatten()    # 1-D byte view
    upper = raw[1::2].numpy().tobytes()   # more structured (sign+exp bits)
    lower = raw[0::2].numpy().tobytes()   # less structured (mantissa bits)

    compressed_upper = lz4.frame.compress(upper)
    lz4_ratio = len(compressed_upper) / max(len(upper), 1)

    decompressed_upper = lz4.frame.decompress(compressed_upper)
    reassembled = bytearray(len(upper) + len(lower))
    reassembled[0::2] = lower
    reassembled[1::2] = decompressed_upper

    reconstructed = (torch.frombuffer(reassembled, dtype=torch.uint8)
                     .clone()
                     .view(low_cpu.dtype)
                     .reshape(low_cpu.shape))

    comp_bytes = len(compressed_upper) + len(lower)
    return reconstructed, comp_bytes, lz4_ratio


# ──────────────────────────────────────────────────────────────
# Coverage-based importance mask (with tier splits for mixed precision)
# ──────────────────────────────────────────────────────────────
def compute_masks(attn: torch.Tensor, coverage: float) -> dict:
    """
    Coverage-based importance mask + tier masks for mixed precision.

    attn: (1, heads, seq_q, seq_k) on CPU
    Returns dict with mask, tier2_mask, tier3_mask, counts.
    """
    imp = attn[0].float().mean(dim=0).sum(dim=0)   # (seq,) column-sum importance
    imp = imp / (imp.sum() + 1e-9)

    sorted_indices = torch.argsort(imp, descending=True)
    cumulative = torch.cumsum(imp[sorted_indices], dim=0)

    n_imp = int((cumulative < coverage * cumulative[-1]).sum()) + 1
    n_imp = max(1, min(n_imp, len(imp)))
    n_low = len(imp) - n_imp

    mask = torch.zeros(len(imp), dtype=torch.bool)
    mask[sorted_indices[:n_imp]] = True

    # Split non-important tokens evenly by importance rank into tier2 (INT8) / tier3 (INT4)
    n_tier2 = n_low // 2
    n_tier3 = n_low - n_tier2
    tier2_mask = torch.zeros(len(imp), dtype=torch.bool)
    tier3_mask = torch.zeros(len(imp), dtype=torch.bool)
    if n_tier2 > 0:
        tier2_mask[sorted_indices[n_imp: n_imp + n_tier2]] = True
    if n_tier3 > 0:
        tier3_mask[sorted_indices[n_imp + n_tier2:]] = True

    return {
        "mask":         mask,         # Tier 1: keep at model dtype
        "tier2_mask":   tier2_mask,   # Tier 2: INT8
        "tier3_mask":   tier3_mask,   # Tier 3: INT4
        "sorted_indices": sorted_indices,
        "n_imp":   n_imp,
        "n_low":   n_low,
        "n_tier2": n_tier2,
        "n_tier3": n_tier3,
    }


def compute_rank_masks(attn: torch.Tensor, k_budget: float) -> dict:
    """
    OrionRank: fixed-budget top-k by attention column-sum (orion_policy_comparison._h2o_mask),
    returned in the same format as compute_masks (tier splits included).
    """
    from orion_policy_comparison import _h2o_mask   # lazy: that module imports this one
    mask = _h2o_mask(attn, k_budget)["mask"]
    seq = len(mask)
    imp = attn[0].float().mean(dim=0).sum(dim=0)
    sorted_indices = torch.argsort(imp, descending=True)
    n_imp = int(mask.sum())
    n_low = seq - n_imp
    n_tier2 = n_low // 2
    tier2_mask = torch.zeros(seq, dtype=torch.bool)
    tier3_mask = torch.zeros(seq, dtype=torch.bool)
    tier2_mask[sorted_indices[n_imp: n_imp + n_tier2]] = True
    tier3_mask[sorted_indices[n_imp + n_tier2:]] = True
    return {"mask": mask, "tier2_mask": tier2_mask, "tier3_mask": tier3_mask,
            "sorted_indices": sorted_indices, "n_imp": n_imp, "n_low": n_low,
            "n_tier2": n_tier2, "n_tier3": n_low - n_tier2}


def _clip_mask_info(mi: dict, seq: int) -> dict:
    """Clip all mask tensors in mask_info to actual sequence length."""
    out = {}
    for k, v in mi.items():
        if isinstance(v, torch.Tensor) and v.dim() == 1:
            out[k] = v[:seq]
        else:
            out[k] = v
    out["n_imp"]   = int(out["mask"].sum())
    out["n_low"]   = seq - out["n_imp"]
    out["n_tier2"] = int(out["tier2_mask"].sum())
    out["n_tier3"] = int(out["tier3_mask"].sum())
    return out


# ──────────────────────────────────────────────────────────────
# Compression scheme functions
# Each: (hidden, mask_info, hidden_dim, element_size, **kwargs)
#   → (modified_hidden, comp_bytes_this_layer, extra_dict)
# modified_hidden has compression+decompression applied so the model
# sees the precision-degraded FP tensor — matching real deployment.
# ──────────────────────────────────────────────────────────────

def scheme_int8(hidden, mi, hidden_dim, element_size, **_):
    """Quantize low-importance tokens to INT8 (per-token scale), dequantize."""
    h = hidden.clone()
    low = ~mi["mask"].to(hidden.device)
    if low.any():
        h[:, low, :] = quantize_per_token(hidden[:, low, :], bits=8)
    # Per-token scale is transmitted alongside compressed values: float32 = 4 bytes/token
    comp = (mi["n_imp"] * hidden_dim * element_size
            + mi["n_low"] * (hidden_dim * 1 + 4))  # INT8 values + 4-byte scale per token
    return h, comp, {}


def scheme_eviction(hidden, mi, hidden_dim, element_size, **_):
    """
    Drop low-importance tokens (zero-fill before expert dispatch).
    LOSSY: dropped tokens contribute nothing to expert output, affecting
    the residual addition and all subsequent layers.
    BW savings represent the theoretical ceiling for coverage-based schemes.
    """
    h = hidden.clone()
    low = ~mi["mask"].to(hidden.device)
    h[:, low, :] = 0.0
    comp = mi["n_imp"] * hidden_dim * element_size
    return h, comp, {}


def scheme_topk_sparse(hidden, mi, hidden_dim, element_size, k_ratio=0.25, **_):
    """
    Sparse format for low-importance tokens: keep only top-k dimensions.
    Important tokens sent at full precision.
    sparse_bytes = k × (2 bytes index + element_size value) per low token.
    """
    h = hidden.clone()
    low = ~mi["mask"].to(hidden.device)
    k = max(1, int(k_ratio * hidden_dim))

    if low.any():
        x = hidden[:, low, :]             # (1, n_low, hidden_dim)
        topk_idx = torch.topk(x.float().abs(), k, dim=-1).indices
        sparse = torch.zeros_like(x.float())
        sparse.scatter_(-1, topk_idx, x.float().gather(-1, topk_idx))
        h[:, low, :] = sparse.to(hidden.dtype)

    # Important tokens: full precision. Sparse low tokens: k indices (int16=2B) + k values
    comp = (mi["n_imp"] * hidden_dim * element_size          # full precision
            + mi["n_low"] * k * (2 + element_size))          # sparse: index + value per kept dim
    return h, comp, {"k": k}


def scheme_mixed_precision(hidden, mi, hidden_dim, element_size, **_):
    """
    Three-tier compression by importance rank:
      Tier 1 (important)               → keep at model dtype
      Tier 2 (top half of remainder)   → INT8  (1 byte/element + 4-byte scale/token)
      Tier 3 (bottom half of remainder)→ INT4  (0.5 bytes/element + 4-byte scale/token)
    INT4 packing assumes even hidden_dim (2 values packed per byte).
    """
    assert hidden_dim % 2 == 0, f"INT4 packing requires even hidden_dim, got {hidden_dim}"
    h = hidden.clone()
    dev = hidden.device
    t2 = mi["tier2_mask"].to(dev)
    t3 = mi["tier3_mask"].to(dev)

    if t2.any():
        h[:, t2, :] = quantize_per_token(hidden[:, t2, :], bits=8)
    if t3.any():
        h[:, t3, :] = quantize_per_token(hidden[:, t3, :], bits=4)

    # Scale is float32 (4 bytes) per token for both INT8 and INT4 tiers
    comp = (mi["n_imp"]   * hidden_dim * element_size
            + mi["n_tier2"] * (hidden_dim * 1   + 4)   # INT8 values + scale
            + mi["n_tier3"] * (hidden_dim * 0.5 + 4))  # INT4 packed values + scale
    return h, comp, {}


def scheme_netzip(hidden, mi, hidden_dim, element_size, **_):
    """
    LZ4-compress upper bytes of low-importance token activations (lossless).
    Upper bytes (sign+exponent) are structured and compress well;
    lower bytes (mantissa) are left uncompressed.
    ΔPPL should be ~0 since decompression is exact.
    """
    if not HAS_LZ4:
        comp = hidden.shape[1] * hidden_dim * element_size
        return hidden, comp, {}

    h = hidden.clone()
    low = ~mi["mask"].to(hidden.device)

    if not low.any():
        comp = mi["n_imp"] * hidden_dim * element_size
        return h, comp, {"lz4_ratio": 1.0}

    low_cpu = hidden[:, low, :].cpu().contiguous()
    reconstructed, comp_low_bytes, lz4_ratio = netzip_compress_decompress(
        low_cpu, element_size)
    h[:, low, :] = reconstructed.to(hidden.device)

    comp = mi["n_imp"] * hidden_dim * element_size + comp_low_bytes
    return h, comp, {"lz4_ratio": lz4_ratio}


def scheme_high_int8(hidden, mi, hidden_dim, element_size, **_):
    """
    Control for rot_high_int8: INT8 per-token for every token (LOW and HIGH alike),
    same quantizer as scheme_int8. Coverage-independent by construction.
    """
    h = quantize_per_token(hidden, bits=8)
    n_tok = mi["n_imp"] + mi["n_low"]
    comp = n_tok * (hidden_dim * 1 + 4)   # INT8 values + 4-byte scale per token
    return h, comp, {}


def scheme_rot_high_int8(hidden, mi, hidden_dim, element_size, **_):
    """
    LOW: INT8 per-token, unrotated (as scheme_int8).
    HIGH: Walsh-Hadamard rotate along hidden dim → INT8 per-token → dequantize →
    inverse rotation (the same transform). The rotation is fixed and known on both
    sides, so it adds no transmitted bytes.
    """
    h = hidden.clone()
    dev = hidden.device
    low = ~mi["mask"].to(dev)
    high = mi["mask"].to(dev)
    if low.any():
        h[:, low, :] = quantize_per_token(hidden[:, low, :], bits=8)
    if high.any():
        r = fwht(hidden[:, high, :].float())
        r = quantize_per_token(r, bits=8)
        h[:, high, :] = fwht(r)[..., :hidden_dim].to(hidden.dtype)
    n_tok = mi["n_imp"] + mi["n_low"]
    comp = n_tok * (hidden_dim * 1 + 4)
    return h, comp, {}


def scheme_rot_all_int8(hidden, mi, hidden_dim, element_size, **_):
    """
    Threat test: rotate every token, INT8 per-token, inverse-rotate. No importance mask.
    """
    r = quantize_per_token(fwht(hidden.float()), bits=8)
    h = fwht(r)[..., :hidden_dim].to(hidden.dtype)
    n_tok = mi["n_imp"] + mi["n_low"]
    comp = n_tok * (hidden_dim * 1 + 4)
    return h, comp, {}


def scheme_rot_all_int4_low(hidden, mi, hidden_dim, element_size, **_):
    """
    Rotate every token; HIGH → INT8 per-token, LOW → INT4 per-token; dequantize,
    inverse-rotate. INT4 packing assumes even hidden_dim.
    """
    assert hidden_dim % 2 == 0, f"INT4 packing requires even hidden_dim, got {hidden_dim}"
    dev = hidden.device
    high = mi["mask"].to(dev)
    low = ~high
    r = fwht(hidden.float())
    q = torch.empty_like(r)
    if high.any():
        q[:, high, :] = quantize_per_token(r[:, high, :], bits=8)
    if low.any():
        q[:, low, :] = quantize_per_token(r[:, low, :], bits=4)
    h = fwht(q)[..., :hidden_dim].to(hidden.dtype)
    comp = (mi["n_imp"] * (hidden_dim * 1 + 4)       # INT8 values + scale
            + mi["n_low"] * (hidden_dim * 0.5 + 4))  # INT4 packed values + scale
    return h, comp, {}


RAND_MASK_SEED = 1234
_rand_mask_gen = torch.Generator().manual_seed(RAND_MASK_SEED)


def _with_mask(mi, mask):
    out = dict(mi)
    out["mask"] = mask
    out["n_imp"] = int(mask.sum())
    out["n_low"] = len(mask) - out["n_imp"]
    return out


def scheme_rand_int4_low(hidden, mi, hidden_dim, element_size, **kw):
    """
    Control for rot_all_int4_low: identical, except HIGH is a uniformly random set of
    exactly mi["n_imp"] tokens (same count per layer per sample → identical bandwidth).
    Random draws come from one generator seeded with RAND_MASK_SEED.
    """
    seq = len(mi["mask"])
    idx = torch.randperm(seq, generator=_rand_mask_gen)[:mi["n_imp"]]
    mask = torch.zeros(seq, dtype=torch.bool)
    mask[idx] = True
    return scheme_rot_all_int4_low(hidden, _with_mask(mi, mask), hidden_dim, element_size, **kw)


def scheme_mag_int4_low(hidden, mi, hidden_dim, element_size, **kw):
    """
    Control for rot_all_int4_low: identical, except HIGH is the top-n_imp tokens by
    L2 norm of the incoming hidden state (same rule as the magnitude policy in
    orion_policy_comparison.py), with n_imp matched to the importance mask.
    """
    norms = hidden[0].float().norm(dim=-1).cpu()
    idx = torch.argsort(norms, descending=True)[:mi["n_imp"]]
    mask = torch.zeros(len(norms), dtype=torch.bool)
    mask[idx] = True
    return scheme_rot_all_int4_low(hidden, _with_mask(mi, mask), hidden_dim, element_size, **kw)


def scheme_rot_all_int4(hidden, mi, hidden_dim, element_size, **_):
    """Floor: rotate every token, INT4 per-token, inverse-rotate. No mask."""
    assert hidden_dim % 2 == 0, f"INT4 packing requires even hidden_dim, got {hidden_dim}"
    r = quantize_per_token(fwht(hidden.float()), bits=4)
    h = fwht(r)[..., :hidden_dim].to(hidden.dtype)
    n_tok = mi["n_imp"] + mi["n_low"]
    comp = n_tok * (hidden_dim * 0.5 + 4)
    return h, comp, {}


def _rot_mixed(hidden, mi, hidden_dim, low_bits):
    """Rotate every token; HIGH (mi["mask"]) → INT8, LOW → INT-low_bits; inverse-rotate."""
    assert hidden_dim * low_bits % 8 == 0, "packing requires hidden_dim*bits divisible by 8"
    high = mi["mask"].to(hidden.device)
    low = ~high
    r = fwht(hidden.float())
    q = torch.empty_like(r)
    if high.any():
        q[:, high, :] = quantize_per_token(r[:, high, :], bits=8)
    if low.any():
        q[:, low, :] = quantize_per_token(r[:, low, :], bits=low_bits)
    h = fwht(q)[..., :hidden_dim].to(hidden.dtype)
    comp = (mi["n_imp"] * (hidden_dim * 1 + 4)
            + mi["n_low"] * (hidden_dim * low_bits / 8 + 4))
    return h, comp


def _scheme_attn_low(hidden, mi, hidden_dim, element_size, low_bits=4, **_):
    """rot_all_int{b}_low: importance mask from the policy."""
    h, comp = _rot_mixed(hidden, mi, hidden_dim, low_bits)
    return h, comp, {}


def _scheme_rand_low(hidden, mi, hidden_dim, element_size, low_bits=4, **_):
    """rand_int{b}_low: random HIGH set, exactly mi["n_imp"] tokens."""
    seq = len(mi["mask"])
    idx = torch.randperm(seq, generator=_rand_mask_gen)[:mi["n_imp"]]
    mask = torch.zeros(seq, dtype=torch.bool)
    mask[idx] = True
    h, comp = _rot_mixed(hidden, _with_mask(mi, mask), hidden_dim, low_bits)
    return h, comp, {}


def _scheme_oracle_low(hidden, mi, hidden_dim, element_size, low_bits=4, **_):
    """
    oracle_int{b}_low: HIGH = top-n_imp tokens by damage_i = ||e_i|| * ||g_i||, where e_i is
    the token's INT-b reconstruction error (rotated domain; the rotation is orthogonal so the
    norm equals the original-domain norm) and g_i = dLoss/d(MoE input) from a clean
    forward+backward pass (mi["grad"]). Falls back to ||e_i|| alone if no gradient is attached.
    """
    r = fwht(hidden.float())[0]                                   # (seq, n)
    err = (quantize_per_token(r, bits=low_bits) - r).norm(dim=-1)
    g = mi.get("grad")
    used_grad = g is not None
    damage = err * g.float().norm(dim=-1).to(err.device) if used_grad else err
    idx = torch.argsort(damage.cpu(), descending=True)[:mi["n_imp"]]
    mask = torch.zeros(len(damage), dtype=torch.bool)
    mask[idx] = True
    h, comp = _rot_mixed(hidden, _with_mask(mi, mask), hidden_dim, low_bits)
    return h, comp, {"oracle_used_grad": float(used_grad)}


SCHEME_FNS = {
    "int8":             scheme_int8,
    "eviction":         scheme_eviction,
    "topk_sparse":      scheme_topk_sparse,
    "mixed_precision":  scheme_mixed_precision,
    "netzip":           scheme_netzip,
    "high_int8":        scheme_high_int8,
    "rot_high_int8":    scheme_rot_high_int8,
    "rot_all_int8":     scheme_rot_all_int8,
    "rot_all_int4_low": scheme_rot_all_int4_low,
    "rand_int4_low":    scheme_rand_int4_low,
    "mag_int4_low":     scheme_mag_int4_low,
    "rot_all_int4":     scheme_rot_all_int4,
}
for _b in (2, 3):
    SCHEME_FNS[f"rot_all_int{_b}_low"] = functools.partial(_scheme_attn_low, low_bits=_b)
    SCHEME_FNS[f"rand_int{_b}_low"] = functools.partial(_scheme_rand_low, low_bits=_b)
for _b in (2, 3, 4):
    SCHEME_FNS[f"oracle_int{_b}_low"] = functools.partial(_scheme_oracle_low, low_bits=_b)


# ──────────────────────────────────────────────────────────────
# Model helpers
# ──────────────────────────────────────────────────────────────
def _attn_fallback_hook(storage: dict, layer_idx: int):
    """Capture attention weights when output_attentions=True returns None."""
    def hook(module, input, output):
        try:
            if isinstance(output, (tuple, list)):
                for item in output:
                    if isinstance(item, torch.Tensor) and item.dim() == 4:
                        storage[layer_idx] = item.detach().cpu()
                        return
        except Exception as e:
            warnings.warn(f"Attn fallback hook layer {layer_idx}: {e}")
    return hook


def find_moe_module(model, model_type: str, layer_idx: int):
    """Return MoE dispatch module for a layer, or None for dense layers."""
    try:
        layer = model.model.layers[layer_idx]
    except (AttributeError, IndexError):
        return None
    if model_type == "mixtral":
        return getattr(layer, "block_sparse_moe", None)
    mlp = getattr(layer, "mlp", None)
    if mlp is None:
        return None
    for attr in ("gate", "router", "moe_gate"):
        if getattr(mlp, attr, None) is not None:
            return mlp
    return None   # dense MLP — skip


# ──────────────────────────────────────────────────────────────
# Forward passes
# ──────────────────────────────────────────────────────────────
def capture_baseline(model, inputs):
    """Baseline pass: no compression. Returns (loss, attn_per_layer)."""
    device = next(model.parameters()).device
    input_ids = inputs["input_ids"].to(device)
    attn_mask = inputs.get("attention_mask")
    if attn_mask is not None:
        attn_mask = attn_mask.to(device)

    num_layers = len(model.model.layers)
    fallback = {}
    handles = []
    for i in range(num_layers):
        try:
            h = model.model.layers[i].self_attn.register_forward_hook(
                _attn_fallback_hook(fallback, i))
            handles.append(h)
        except AttributeError:
            pass

    try:
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attn_mask,
                        labels=input_ids, output_attentions=True)
        loss = out.loss.item()
        primary = list(getattr(out, "attentions", None) or [])
        attn_per_layer = []
        for i in range(num_layers):
            attn = (primary[i].cpu()
                    if i < len(primary) and isinstance(primary[i], torch.Tensor)
                    else fallback.get(i))
            attn_per_layer.append(attn)
    finally:
        for h in handles:
            h.remove()

    return loss, attn_per_layer


def _deepseek_moe_forward_diff(self, hidden_states):
    """
    Differentiable DeepseekMoE forward for the oracle gradient pass: the module's training
    branch (same function as moe_infer, which runs under @torch.no_grad()) without the
    auxiliary-loss hook. The gate stays in eval mode, so no aux loss is computed.
    """
    identity = hidden_states
    orig_shape = hidden_states.shape
    topk_idx, topk_weight, _ = self.gate(hidden_states)
    hs = hidden_states.view(-1, hidden_states.shape[-1])
    flat_topk_idx = topk_idx.view(-1)
    hs = hs.repeat_interleave(self.num_experts_per_tok, dim=0)
    y = torch.zeros_like(hs)
    for i, expert in enumerate(self.experts):
        sel = flat_topk_idx == i
        if sel.any():
            y[sel] = expert(hs[sel]).to(y.dtype)
    y = (y.view(*topk_weight.shape, -1) * topk_weight.unsqueeze(-1)).sum(dim=1)
    y = y.view(*orig_shape)
    if self.config.n_shared_experts is not None:
        y = y + self.shared_experts(identity)
    return y


def compute_moe_input_grads(model, model_type, inputs):
    """
    Clean forward+backward pass. Returns {layer_idx: dLoss/d(MoE input) as (seq, hidden)}.
    Parameters get no gradients; only the MoE-input activations are retained.
    """
    device = next(model.parameters()).device
    input_ids = inputs["input_ids"].to(device)
    attn_mask = inputs.get("attention_mask")
    if attn_mask is not None:
        attn_mask = attn_mask.to(device)

    captured, handles, patched = {}, [], []
    for i in range(len(model.model.layers)):
        moe = find_moe_module(model, model_type, i)
        if moe is None:
            continue
        def _hook(module, inp, _i=i):
            inp[0].retain_grad()
            captured[_i] = inp[0]
        handles.append(moe.register_forward_pre_hook(_hook))
        if model_type == "deepseek":
            moe.forward = types.MethodType(_deepseek_moe_forward_diff, moe)
            patched.append(moe)

    req = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    try:
        with torch.enable_grad():
            emb = model.get_input_embeddings()(input_ids).detach().requires_grad_(True)
            out = model(inputs_embeds=emb, attention_mask=attn_mask, labels=input_ids,
                        use_cache=False)
            out.loss.backward()
        grads = {i: h.grad[0].detach() for i, h in captured.items() if h.grad is not None}
    finally:
        for h in handles:
            h.remove()
        for moe in patched:
            del moe.forward
        for p, r in zip(model.parameters(), req):
            p.requires_grad_(r)
        del captured
    return grads


def run_compressed_pass(model, model_type, inputs, masks_per_layer,
                        hidden_dim, element_size, scheme_fn, scheme_kwargs,
                        model_dtype):
    """
    Forward pass with a compression scheme applied at each MoE layer.
    Returns (loss, total_orig_bytes, total_comp_bytes, total_time_ms, extra_lists).
    """
    device = next(model.parameters()).device
    input_ids = inputs["input_ids"].to(device)
    attn_mask = inputs.get("attention_mask")
    if attn_mask is not None:
        attn_mask = attn_mask.to(device)

    seq_len = input_ids.shape[1]
    num_layers = len(model.model.layers)
    total_orig = 0
    stats = {"comp": 0, "time_ms": 0.0, "gpu_ms": 0.0, "extra": {}}
    handles = []

    for i in range(num_layers):
        moe = find_moe_module(model, model_type, i)
        if moe is None:
            continue

        total_orig += seq_len * hidden_dim * element_size
        mi = masks_per_layer[i]
        if mi is None:
            stats["comp"] += seq_len * hidden_dim * element_size  # uncompressed
            continue

        def _hook(module, input,
                  _mi=mi, _fn=scheme_fn, _kw=scheme_kwargs,
                  _s=stats, _hd=hidden_dim, _es=element_size,
                  _dt=model_dtype, _li=i):
            hidden = input[0]
            if hidden.dtype != _dt:
                warnings.warn(f"Layer {_li}: hidden dtype {hidden.dtype} != model {_dt}")

            mi_clipped = _clip_mask_info(_mi, hidden.shape[1])

            cuda_start = torch.cuda.Event(enable_timing=True)
            cuda_end   = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            cuda_start.record()
            try:
                modified, comp_b, extra = _fn(hidden, mi_clipped, _hd, _es, **_kw)
            except Exception as e:
                warnings.warn(f"Scheme error layer {_li}: {e}")
                return None
            cuda_end.record()
            torch.cuda.synchronize()

            _s["time_ms"] += (time.perf_counter() - t0) * 1000
            _s["gpu_ms"]  += cuda_start.elapsed_time(cuda_end)
            _s["comp"] += comp_b
            for k, v in extra.items():
                _s["extra"].setdefault(k, []).append(v)

            return (modified,) + input[1:]

        h = moe.register_forward_pre_hook(_hook)
        handles.append(h)

    try:
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attn_mask, labels=input_ids)
        loss = out.loss.item()
    finally:
        for h in handles:
            h.remove()

    return loss, total_orig, stats["comp"], stats["time_ms"], stats["gpu_ms"], stats["extra"]


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    hf_home = os.environ["HF_HOME"]
    model_name = MODEL_NAMES[args.model]

    # Determine which schemes to run
    schemes_to_run = ALL_SCHEMES if "all" in args.schemes else list(args.schemes)
    if not HAS_LZ4 and "netzip" in schemes_to_run:
        schemes_to_run.remove("netzip")
        print("Warning: netzip skipped — lz4 not installed")

    # Expand topk_sparse into one key per k_ratio
    scheme_keys = []
    scheme_configs = {}  # key → (fn, kwargs)
    for s in schemes_to_run:
        if s == "topk_sparse":
            for k in K_RATIOS:
                key = f"topk_sparse_{k}"
                scheme_keys.append(key)
                scheme_configs[key] = (scheme_topk_sparse, {"k_ratio": k})
        else:
            scheme_keys.append(s)
            scheme_configs[s] = (SCHEME_FNS[s], {})

    # ── Importance policy ──
    if args.policy == "mass":
        sweep, param_name, mask_fn = COVERAGE_SWEEP, "coverage", compute_masks
    else:
        from orion_policy_comparison import KBUDGET_SWEEP
        sweep, param_name, mask_fn = KBUDGET_SWEEP, "k_budget", compute_rank_masks
    print(f"Policy: {args.policy}  ({param_name} sweep {sweep})")

    # ── Load model ──
    model_path = resolve_model_path(model_name, hf_home)
    trust = MODEL_TRUST_REMOTE_CODE[args.model]

    print(f"\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=trust)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype="auto", device_map="auto",
        attn_implementation="eager", local_files_only=True,
        trust_remote_code=trust)
    model.eval()

    element_size = next(model.parameters()).element_size()
    hidden_dim   = model.config.hidden_size
    model_dtype  = model.dtype
    print(f"Model dtype: {model_dtype}")
    print(f"element_size from parameters: {next(model.parameters()).element_size()} B")
    print(f"element_size from config check: {model.dtype.itemsize} B")
    assert next(model.parameters()).element_size() == model.dtype.itemsize, \
        "element_size mismatch — check dtype detection"
    print(f"hidden_dim: {hidden_dim}  layers: {model.config.num_hidden_layers}")

    # ── Load data ──
    data = load_data(tokenizer, args.dataset, args.num_samples, args.max_length)

    # ── Accumulators: scheme_key → coverage → lists ──
    def _empty_accum():
        return {c: {"baseline": [], "compressed": [], "orig_b": [], "comp_b": [],
                    "imp_frac": [], "time_ms": [], "gpu_ms": [], "extra": {}}
                for c in sweep}
    accum = {sk: _empty_accum() for sk in scheme_keys}

    # ── Main loop ──
    for sample in tqdm(data, desc="Samples"):
        try:
            baseline_loss, attn_per_layer = capture_baseline(model, sample)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                warnings.warn("OOM baseline — skipping sample")
                torch.cuda.empty_cache()
                continue
            raise

        grads = None
        if any(sk.startswith("oracle") for sk in scheme_keys):
            try:
                grads = compute_moe_input_grads(model, args.model, sample)
            except RuntimeError as e:
                if "out of memory" not in str(e).lower():
                    raise
                warnings.warn("OOM in oracle gradient pass — oracle falls back to ||error||")
                torch.cuda.empty_cache()

        for coverage in sweep:
            # Compute masks once per coverage level (coverage = k_budget under --policy rank)
            masks_per_layer = []
            total_imp, total_tok = 0, 0
            for attn in attn_per_layer:
                if attn is None or attn.dim() != 4:
                    masks_per_layer.append(None)
                else:
                    mi = mask_fn(attn, coverage)
                    if grads is not None and len(masks_per_layer) in grads:
                        mi["grad"] = grads[len(masks_per_layer)]
                    masks_per_layer.append(mi)
                    total_imp += mi["n_imp"]
                    total_tok += mi["n_imp"] + mi["n_low"]
            imp_frac = total_imp / total_tok if total_tok > 0 else 0.0

            for sk in scheme_keys:
                fn, kwargs = scheme_configs[sk]
                try:
                    comp_loss, ob, cb, t_ms, gpu_ms, extra = run_compressed_pass(
                        model, args.model, sample, masks_per_layer,
                        hidden_dim, element_size, fn, kwargs, model_dtype)
                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        warnings.warn(f"OOM {sk} cov={coverage} — skipping")
                        torch.cuda.empty_cache()
                        continue
                    raise

                a = accum[sk][coverage]
                a["baseline"].append(baseline_loss)
                a["compressed"].append(comp_loss)
                a["orig_b"].append(ob)
                a["comp_b"].append(cb)
                a["imp_frac"].append(imp_frac)
                a["time_ms"].append(t_ms)
                a["gpu_ms"].append(gpu_ms)
                for k, v in extra.items():
                    a["extra"].setdefault(k, []).extend(v if isinstance(v, list) else [v])

        torch.cuda.empty_cache()

    # ── Save results per scheme ──
    for sk in scheme_keys:
        results = []
        for coverage in sweep:
            a = accum[sk][coverage]
            n = len(a["baseline"])
            if n == 0:
                continue
            ppl_base = float(np.exp(np.mean(a["baseline"])))
            ppl_comp = float(np.exp(np.mean(a["compressed"])))
            bw_ratios = [cb / ob for cb, ob in zip(a["comp_b"], a["orig_b"]) if ob > 0]
            mean_bw   = float(np.mean(bw_ratios)) if bw_ratios else 1.0
            r = {
                param_name:                  coverage,
                "important_fraction_mean":   round(float(np.mean(a["imp_frac"])), 4),
                "ppl_baseline":              round(ppl_base, 4),
                "ppl_compressed":            round(ppl_comp, 4),
                "ppl_delta":                 round(ppl_comp - ppl_base, 4),
                "ppl_delta_pct":             round((ppl_comp - ppl_base) / ppl_base * 100, 3),
                "bandwidth_compression_ratio": round(mean_bw, 4),
                "bandwidth_reduction_pct":   round((1 - mean_bw) * 100, 2),
                "mean_compress_ms":          round(float(np.mean(a["time_ms"])), 3),
                "mean_gpu_ms":               round(float(np.mean(a["gpu_ms"])), 3),
                "n_samples":                 n,
                "per_sample_baseline_loss":  [round(float(v), 6) for v in a["baseline"]],
                "per_sample_compressed_loss": [round(float(v), 6) for v in a["compressed"]],
            }
            for k, v in a["extra"].items():
                r[f"mean_{k}"] = round(float(np.mean(v)), 4)
            results.append(r)

        out_dir = os.path.join(args.output_dir, args.model, args.dataset, sk)
        os.makedirs(out_dir, exist_ok=True)
        payload = {
            "model":         args.model,
            "model_name":    model_name,
            "dataset":       args.dataset,
            "scheme":        sk,
            "num_samples":   args.num_samples,
            "max_length":    args.max_length,
            "element_size":  element_size,
            "hidden_dim":    hidden_dim,
            "policy":        args.policy,
            "rand_mask_seed": RAND_MASK_SEED if sk == "rand_int4_low" else None,
            "sweep_param":   param_name,
            f"{param_name}_sweep": sweep,
            "results":       results,
        }
        out_file = os.path.join(out_dir, "results.json")
        with open(out_file, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved {sk:22s} → {out_file}")

    # ── Unified summary table ──
    print(f"\n=== ORION Emulation: {args.model} on {args.dataset} ===")
    print(f"dtype={model_dtype}  element_size={element_size}B  hidden_dim={hidden_dim}")

    # Reference transfer times for uncompressed data (one direction, per sample mean)
    ref_sk = scheme_keys[0] if scheme_keys else None
    if ref_sk and accum[ref_sk][sweep[0]]["orig_b"]:
        mean_orig_mb = float(np.mean(accum[ref_sk][sweep[0]]["orig_b"])) / 1e6
        print(f"\nReference (uncompressed): {mean_orig_mb:.2f} MB/sample")
        for bw_name, bw_gbs in [("NVLink3-A6000", 300), ("PCIe4-GPU2GPU", 32), ("IB-HDR", 23)]:
            ref_ms = mean_orig_mb / bw_gbs  # MB / (GB/s) = ms
            print(f"  {bw_name:<12} @ {bw_gbs:>4} GB/s → {ref_ms:.3f} ms")

    hdr = (f"{'Scheme':<22} {'Cov%':>5} {'Imp%':>5} {'PPL_base':>9} {'PPL_comp':>9} "
           f"{'ΔPPL%':>7} {'BW_Save%':>9} {'Wall_ms':>8} {'GPU_ms':>7}")
    print(f"\n{hdr}")
    print("-" * len(hdr))
    for sk in scheme_keys:
        for coverage in sweep:
            a = accum[sk][coverage]
            if not a["baseline"]:
                continue
            ppl_base  = float(np.exp(np.mean(a["baseline"])))
            ppl_comp  = float(np.exp(np.mean(a["compressed"])))
            bw_ratios = [cb / ob for cb, ob in zip(a["comp_b"], a["orig_b"]) if ob > 0]
            bw_save   = (1 - float(np.mean(bw_ratios))) * 100 if bw_ratios else 0.0
            delta_pct = (ppl_comp - ppl_base) / ppl_base * 100
            print(f"{sk:<22} {coverage*100:>4.0f}%  "
                  f"{float(np.mean(a['imp_frac']))*100:>4.1f}%  "
                  f"{ppl_base:>9.3f}  {ppl_comp:>9.3f}  "
                  f"{delta_pct:>6.2f}%  {bw_save:>8.1f}%  "
                  f"{float(np.mean(a['time_ms'])):>7.1f}  "
                  f"{float(np.mean(a['gpu_ms'])):>6.1f}")


if __name__ == "__main__":
    main()
