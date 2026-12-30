# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
"""
Codec feasibility measurements for attention-FFN disaggregated MoE inference, reported
against both disaggregation families:

  FtD  forward-then-dispatch (vLLM afd-plugin): one copy per token each way; the return
       path carries the gate-combined MoE output.
  DaB  dispatch-at-boundary (MegaScale-Infer): the token is replicated to every distinct
       expert node holding one of its top-k experts; the return path carries per-expert
       partial outputs (k routed partials + 1 shared-expert output, if the model has one).

Part 0  traffic model: replication factor under round-robin expert placement, load imbalance,
        boundary bytes per token under both families.
Part 1  fractional-rate coding of the dispatch activation: Hadamard rotation + per-token absmax
        INT-b, b = 4..8. Symbol entropy, SNR, perplexity, fixed-length vs entropy-coded rate
        (static per-layer table, 2-fold cross-fitted), bucketing cost.
Part 2  return-path predictability, Shape A (gate-combined y) and Shape B (per-expert y_e):
        held-out R² of diagonal-affine / low-rank / full linear predictors from the MoE input h.
Part 3  routing perturbation when the gate sees the decompressed activation (FtD, gate on FFN).
Part 4  decode-shaped batches (8/16 tokens from distinct sequences, late positions).

The codec quantizes each token independently and the model is causal, so a decode step's
activations and losses equal the prefill pass's values at that position. Part 4 therefore
reuses the prefill passes, restricted to late positions, instead of a separate decode loop.

Usage:
    python profiling/codec_feasibility.py --model qwen --dataset wikitext
"""

import os
import sys
import json
import math
import warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import argparse
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from orion_emulation import (
    MODEL_NAMES, MODEL_TRUST_REMOTE_CODE, resolve_model_path, load_data,
    find_moe_module, fwht,
)

BITS        = [4, 5, 6, 7, 8]
ROUTE_BITS  = [4, 6, 8]
NODE_COUNTS = [2, 4, 8]
RANKS       = [32, 128, 512]
DECODE_B    = [8, 16]
DECODE_POS_FRAC = 0.75       # decode-shaped tokens: positions in the last quarter
SCALE_BITS  = 32             # per-token fp32 absmax scale


def parse_args():
    p = argparse.ArgumentParser(description="AFD codec feasibility measurements")
    p.add_argument("--model", choices=["qwen", "deepseek", "mixtral"], required=True)
    p.add_argument("--dataset", choices=["wikitext", "sharegpt", "gsm8k"], default="wikitext")
    p.add_argument("--num_samples", type=int, default=32)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--layer_stride", type=int, default=4)
    p.add_argument("--calib_frac", type=float, default=0.8)
    p.add_argument("--n_decode_batches", type=int, default=2000)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output_dir", type=str, default="results/codec_2026-09/06_codec_feasibility")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────
# Model-specific accessors
# ──────────────────────────────────────────────────────────────
def moe_parts(model, model_type, moe):
    """Router weight, top-k, routed experts, whether a shared expert exists."""
    cfg = model.config
    k = int(cfg.num_experts_per_tok)
    shared = (getattr(moe, "shared_expert", None) is not None
              or getattr(moe, "shared_experts", None) is not None)
    return moe.gate.weight, k, moe.experts, shared


def route(h, gate_w, k):
    """softmax(h Wᵀ) → (probs, top-k indices sorted by prob). Both models: softmax, greedy top-k."""
    p = torch.softmax(h.float() @ gate_w.float().T, dim=-1)
    return p, p.topk(k, dim=-1).indices


# ──────────────────────────────────────────────────────────────
# Codec primitives (Hadamard rotation + per-token absmax INT-b)
# ──────────────────────────────────────────────────────────────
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


def token_hist(q, b):
    """Per-token symbol histogram (n, 2^b), uint16 on CPU."""
    idx = (q + 2 ** (b - 1)).long()
    c = torch.zeros(q.shape[0], 2 ** b, dtype=torch.int32, device=q.device)
    c.scatter_add_(1, idx, torch.ones_like(idx, dtype=torch.int32))
    return c.to(torch.int16).cpu().numpy().astype(np.uint16)


def entropy_bits(counts):
    c = counts[counts > 0].astype(np.float64)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def cross_entropy_bits(counts, log2_table):
    """Code length (bits/symbol) of `counts` under a static table (log2 probs)."""
    return float(-(counts * log2_table).sum() / counts.sum())


def table_from(counts):
    c = counts.astype(np.float64) + 0.5          # Krichevsky-Trofimov smoothing
    return np.log2(c / c.sum())


def channel_profile(Y):
    """Per-channel outlier ratio (p99 over channels of max/median |y|) and mean excess kurtosis."""
    A = Y.abs()
    ratio = A.max(dim=0).values / (A.median(dim=0).values + 1e-6)
    c = Y - Y.mean(dim=0, keepdim=True)
    kurt = c.pow(4).mean(0) / (c.square().mean(0).square() + 1e-12) - 3
    return {"outlier_p99": torch.quantile(ratio, 0.99).item(), "kurt_mean": kurt.mean().item()}


def code_profile(target, coded):
    """
    Code `coded` with rotation+INT-b; report symbol entropy and the SNR of `target`
    reconstructed as (target - coded) + deq(coded). coded == target → direct coding.
    """
    out = {}
    e_t = target.square().sum().item()
    for b in BITS:
        q, scale, _ = rot_symbols(coded, b)
        deq = fwht(q * scale)[..., :coded.shape[-1]]
        err = (coded - deq).square().sum().item()
        h = token_hist(q, b).sum(0)
        out[b] = {"entropy_bits": entropy_bits(h),
                  "snr_db": 10 * math.log10(e_t / max(err, 1e-30))}
    return out


# ──────────────────────────────────────────────────────────────
# Linear predictors (Part 2)
# ──────────────────────────────────────────────────────────────
LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def _ridge(X0, Y0, lam_rel):
    d = X0.shape[1]
    G = X0.T @ X0
    lam = lam_rel * (torch.trace(G) / d)
    return torch.linalg.solve(G + lam * torch.eye(d, device=X0.device), X0.T @ Y0)


def fit_predictors(Xc, Yc, Xh, Yh, ranks=RANKS, full=True):
    """
    Fit on calibration (Xc, Yc), score on held-out (Xh, Yh). Rows are ordered by sample, so the
    inner lambda-selection split (last 15% of calibration rows) is approximately by sample.
    Returns (scores, best_name, best_heldout_prediction, n_params per predictor).
    """
    d_in, d_out = Xc.shape[1], Yc.shape[1]
    mx, my = Xc.mean(0), Yc.mean(0)
    Xc0, Yc0, Xh0 = Xc - mx, Yc - my, Xh - mx
    sst = (Yh - Yh.mean(0)).square().sum()
    energy = Yh.square().sum()
    preds, scores, params = {}, {}, {}

    def score(name, Yhat, n_par):
        sse = (Yh - Yhat).square().sum()
        scores[name] = {"r2": (1 - sse / sst).item(),
                        "resid_energy_frac": (sse / energy).item()}
        preds[name] = Yhat
        params[name] = n_par

    score("mean", my.expand_as(Yh), d_out)
    a = (Xc0 * Yc0).sum(0) / (Xc0.square().sum(0) + 1e-8)
    score("diag_affine", Xh0 * a + my, 2 * d_out)

    if full:
        n = Xc0.shape[0]
        ntr = int(0.85 * n)
        best_lam, best_sse = None, float("inf")
        for lam in LAMBDAS:
            W = _ridge(Xc0[:ntr], Yc0[:ntr], lam)
            sse = (Yc0[ntr:] - Xc0[ntr:] @ W).square().sum().item()
            if sse < best_sse:
                best_lam, best_sse = lam, sse
        W = _ridge(Xc0, Yc0, best_lam)
        score("full", Xh0 @ W + my, d_in * d_out + d_out)
        _, _, Vh = torch.linalg.svd(Xc0 @ W, full_matrices=False)
        for r in ranks:
            if r < min(Xc0.shape[0], d_out):
                Vr = Vh[:r].T
                score(f"rank{r}", (Xh0 @ W) @ Vr @ Vr.T + my, r * (d_in + d_out) + d_out)
        scores["full"]["lambda_rel"] = best_lam

    best = max((k for k in scores if k != "mean"), key=lambda k: scores[k]["r2"])
    return scores, best, preds[best], params


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model_name = MODEL_NAMES[args.model]
    path = resolve_model_path(model_name, os.environ["HF_HOME"])
    trust = MODEL_TRUST_REMOTE_CODE[args.model]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=trust)
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype="auto", device_map="auto", attn_implementation="eager",
        local_files_only=True, trust_remote_code=trust)
    model.eval()
    device = next(model.parameters()).device
    d = model.config.hidden_size

    moe_layers = [i for i in range(len(model.model.layers))
                  if find_moe_module(model, args.model, i) is not None]
    sampled = moe_layers[::args.layer_stride]
    moes = {i: find_moe_module(model, args.model, i) for i in moe_layers}
    parts = {i: moe_parts(model, args.model, moes[i]) for i in sampled}
    k = parts[sampled[0]][1]
    n_exp = len(parts[sampled[0]][2])
    has_shared = parts[sampled[0]][3]
    print(f"{len(moe_layers)} MoE layers, sampled {sampled}; top-k={k}, experts={n_exp}, "
          f"shared expert={has_shared}")

    data = load_data(tok, args.dataset, args.num_samples, args.max_length)
    S = len(data)

    # ── accumulators (per sampled layer) ──
    A = {li: {"R": {N: [] for N in NODE_COUNTS}, "load": [],
              "hist": {b: [] for b in BITS}, "snr": {b: [] for b in BITS},
              "flip1": {b: [] for b in ROUTE_BITS}, "flipk": {b: [] for b in ROUTE_BITS},
              "margin": [], "h": [], "y": [], "row_sample": [], "pos": [],
              "ye": [], "ye_row": [], "ye_exp": []} for li in sampled}
    losses = {"base": []}
    for b in BITS:
        losses[f"b{b}"] = []
    for b in ROUTE_BITS:
        losses[f"b{b}_clean_route"] = []
    positions = []

    def tok_losses(logits, ids):
        return F.cross_entropy(logits[0, :-1].float(), ids[0, 1:], reduction="none").cpu().numpy()

    with torch.no_grad():
        for s_idx, sample in enumerate(tqdm(data, desc="Samples")):
            ids = sample["input_ids"].to(device)
            seq = ids.shape[1]
            pos = np.arange(1, seq) / seq          # position fraction of each predicted token
            positions.append(pos)
            row_off = {li: sum(len(x) for x in A[li]["h"]) for li in sampled}

            # ── clean pass: capture everything at sampled layers ──
            handles = []
            for li in sampled:
                gate_w, kk, experts, _ = parts[li]

                def pre(module, inp, _li=li, _gw=gate_w, _ex=experts):
                    acc = A[_li]
                    h = inp[0].reshape(-1, d)
                    p, topi = route(h, _gw, k)
                    for N in NODE_COUNTS:
                        onehot = torch.zeros(h.shape[0], N, dtype=torch.bool, device=h.device)
                        onehot.scatter_(1, topi % N, True)
                        acc["R"][N].append(onehot.sum(1).cpu().numpy())
                    acc["load"].append(torch.bincount(topi.flatten(), minlength=n_exp).cpu().numpy())
                    x2 = h.float().square().sum().item()
                    for b in BITS:
                        q, scale, _ = rot_symbols(h, b)
                        err = (fwht(q * scale)[:, :d] - h.float())
                        rel = (err.norm(dim=-1) / h.float().norm(dim=-1).clamp(min=1e-10)).mean().item()
                        acc["snr"][b].append((x2, err.square().sum().item(), rel))
                        acc["hist"][b].append(token_hist(q, b))
                    top2 = p.topk(2, dim=-1).values
                    acc["margin"].append((top2[:, 0] - top2[:, 1]).cpu().numpy())
                    for b in ROUTE_BITS:
                        _, topiq = route(rot_quant(h, b), _gw, k)
                        acc["flip1"][b].append((topiq[:, 0] != topi[:, 0]).cpu().numpy())
                        acc["flipk"][b].append((topiq.sort(-1).values != topi.sort(-1).values)
                                               .any(-1).cpu().numpy())
                    acc["h"].append(h.to(torch.bfloat16).cpu())
                    acc["row_sample"].append(np.full(h.shape[0], s_idx))
                    acc["pos"].append(np.arange(h.shape[0]) / h.shape[0])
                    for e in range(n_exp):
                        rows = (topi == e).any(-1).nonzero().flatten()
                        if len(rows) == 0:
                            continue
                        acc["ye"].append(_ex[e](h[rows]).to(torch.bfloat16).cpu())
                        acc["ye_row"].append(rows.cpu().numpy() + row_off[_li])
                        acc["ye_exp"].append(np.full(len(rows), e))
                    return None

                def post(module, inp, out, _li=li):
                    y = out[0] if isinstance(out, tuple) else out
                    A[_li]["y"].append(y.reshape(-1, d).to(torch.bfloat16).cpu())
                    return None

                handles.append(moes[li].register_forward_pre_hook(pre))
                handles.append(moes[li].register_forward_hook(post))
            try:
                out = model(input_ids=ids, use_cache=False)
            finally:
                for h_ in handles:
                    h_.remove()
            losses["base"].append(tok_losses(out.logits, ids))

            # ── quantized passes (all MoE layers) ──
            def run_quant(b, clean_route):
                hs = []
                for li in moe_layers:
                    store = {}

                    def pre(module, inp, _b=b, _st=store):
                        _st["clean"] = inp[0]
                        return (rot_quant(inp[0], _b),) + inp[1:]
                    hs.append(moes[li].register_forward_pre_hook(pre))
                    if clean_route:
                        def gate_hook(module, inp, out, _st=store):
                            return module.forward(_st["clean"].reshape(inp[0].shape))
                        hs.append(moes[li].gate.register_forward_hook(gate_hook))
                try:
                    o = model(input_ids=ids, use_cache=False)
                finally:
                    for h_ in hs:
                        h_.remove()
                return tok_losses(o.logits, ids)

            for b in BITS:
                losses[f"b{b}"].append(run_quant(b, False))
            for b in ROUTE_BITS:
                losses[f"b{b}_clean_route"].append(run_quant(b, True))
            torch.cuda.empty_cache()

    # ── 2-fold split for static tables; 80/20 split for predictors ──
    fold = np.arange(S) % 2
    calib_samples = set(range(int(round(args.calib_frac * S))))

    results = {"config": {**{k_: v for k_, v in vars(args).items()}, "model_name": model_name,
                          "hidden_dim": d, "top_k": k, "n_experts": n_exp,
                          "shared_expert": has_shared, "moe_layers": moe_layers,
                          "sampled_layers": sampled, "n_samples": S,
                          "shared_expert_return_assumption":
                              "DaB return = k routed partials + 1 shared-expert output",
                          "decode_note": "per-token codec + causal model: decode activations/"
                                         "losses equal prefill values at those positions"},
               "layers": {}}

    # ── Part 1/4 perplexity (all positions and decode-shaped late positions) ──
    base_all = losses["base"]

    def ppl_block(key):
        out = {}
        for tag, sel in [("all", lambda p: np.ones_like(p, dtype=bool)),
                         ("late", lambda p: p >= DECODE_POS_FRAC)]:
            sums_b = np.array([base_all[i][sel(positions[i])].sum() for i in range(S)])
            sums_q = np.array([losses[key][i][sel(positions[i])].sum() for i in range(S)])
            cnt = np.array([sel(positions[i]).sum() for i in range(S)])
            def dppl(idx):
                pb = np.exp(sums_b[idx].sum() / cnt[idx].sum())
                pq = np.exp(sums_q[idx].sum() / cnt[idx].sum())
                return (pq - pb) / pb * 100
            point = dppl(np.arange(S))
            boots = [dppl(rng.integers(0, S, S)) for _ in range(args.n_boot)]
            out[tag] = {"dppl_pct": float(point), "ci95": [float(np.percentile(boots, 2.5)),
                                                          float(np.percentile(boots, 97.5))],
                        "ppl_base": float(np.exp(sums_b.sum() / cnt.sum())),
                        "n_tokens": int(cnt.sum())}
        return out

    results["perplexity"] = {key: ppl_block(key) for key in losses if key != "base"}
    # clean-routing minus quantized-routing (Part 3), paired per sample
    for b in ROUTE_BITS:
        qa = np.array([losses[f"b{b}"][i].sum() for i in range(S)])
        qc = np.array([losses[f"b{b}_clean_route"][i].sum() for i in range(S)])
        cnt = np.array([len(losses["base"][i]) for i in range(S)])
        pb = np.exp(np.array([base_all[i].sum() for i in range(S)]).sum() / cnt.sum())
        def diff(idx):
            return (np.exp(qa[idx].sum() / cnt[idx].sum())
                    - np.exp(qc[idx].sum() / cnt[idx].sum())) / pb * 100
        boots = [diff(rng.integers(0, S, S)) for _ in range(args.n_boot)]
        results["perplexity"][f"b{b}_routing_cost"] = {
            "dppl_pct_points": float(diff(np.arange(S))),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}

    # ── per-layer analysis ──
    shapeA_pool = {"Xc": [], "Yc": [], "Xh": {}, "Yh": {}}
    for li in sampled:
        acc = A[li]
        L = {}
        # Part 0
        load = np.stack(acc["load"])                                  # (S, E)
        L["part0"] = {
            "top_k": k,
            "replication": {N: {"mean": float(np.concatenate(acc["R"][N]).mean()),
                                "dist": {int(v): float((np.concatenate(acc["R"][N]) == v).mean())
                                         for v in range(1, min(k, N) + 1)}}
                            for N in NODE_COUNTS},
            "load_per_step": {"max_over_mean": float(np.mean(load.max(1) / load.mean(1))),
                              "cv": float(np.mean(load.std(1) / load.mean(1)))},
            "load_pooled": {"max_over_mean": float(load.sum(0).max() / load.sum(0).mean()),
                            "cv": float(load.sum(0).std() / load.sum(0).mean())},
        }
        ret_partials = k + (1 if has_shared else 0)
        L["part0"]["bytes_per_token_bf16"] = {
            "FtD": {"fwd": 2 * d, "ret": 2 * d},
            **{f"DaB_N{N}": {"fwd": 2 * d * L["part0"]["replication"][N]["mean"],
                             "ret_per_expert": 2 * d * ret_partials,
                             "ret_node_combined": 2 * d * L["part0"]["replication"][N]["mean"]}
               for N in NODE_COUNTS}}

        # Part 1: rates (static per-layer table, 2-fold cross-fitted) and SNR
        P1 = {}
        for b in BITS:
            per_sample_hist = [hh.sum(0) for hh in acc["hist"][b]]
            tables = {f_: table_from(sum(per_sample_hist[i] for i in range(S) if fold[i] != f_))
                      for f_ in (0, 1)}
            static = [cross_entropy_bits(per_sample_hist[i], tables[fold[i]]) for i in range(S)]
            adaptive = [entropy_bits(per_sample_hist[i]) for i in range(S)]
            pooled_H = entropy_bits(sum(per_sample_hist))
            x2 = sum(t[0] for t in acc["snr"][b]); e2 = sum(t[1] for t in acc["snr"][b])
            # decode-shaped batches: B tokens from distinct sequences, late positions
            late = {i: np.where(acc["pos"][i] >= DECODE_POS_FRAC)[0] for i in range(S)}
            dec = {}
            for B in DECODE_B:
                rates = []
                for _ in range(args.n_decode_batches):
                    f_ = rng.integers(0, 2)
                    pool = [i for i in range(S) if fold[i] == f_ and len(late[i])]
                    if len(pool) < B:
                        pool = [i for i in range(S) if len(late[i])]
                        f_ = None
                    seqs = rng.choice(pool, size=min(B, len(pool)), replace=False)
                    c = sum(acc["hist"][b][i][rng.choice(late[i])] for i in seqs)
                    # tables[f] is built from the other fold, so it is held out for fold f
                    tbl = tables[f_] if f_ is not None else table_from(sum(per_sample_hist))
                    rates.append(cross_entropy_bits(c, tbl))
                rates = np.array(rates)
                dec[B] = {"rate_mean": float(rates.mean()),
                          "rate_p95": float(np.percentile(rates, 95)),
                          "rate_p99": float(np.percentile(rates, 99))}
            P1[b] = {"entropy_pooled": pooled_H,
                     "rate_static_mean": float(np.mean(static)),
                     "rate_static_p95": float(np.percentile(static, 95)),
                     "rate_static_p99": float(np.percentile(static, 99)),
                     "rate_static_std": float(np.std(static)),
                     "rate_adaptive_mean": float(np.mean(adaptive)),
                     "snr_db": 10 * math.log10(x2 / e2),
                     "rel_l2_mean": float(np.mean([t[2] for t in acc["snr"][b]])),
                     "decode": dec}
        L["part1"] = P1

        # Part 3: routing flips
        margin = np.concatenate(acc["margin"])
        P3 = {}
        for b in ROUTE_BITS:
            f1 = np.concatenate(acc["flip1"][b]); fk = np.concatenate(acc["flipk"][b])
            P3[b] = {"top1_flip_frac": float(f1.mean()), "topk_set_change_frac": float(fk.mean()),
                     "margin_flipped_mean": float(margin[f1].mean()) if f1.any() else None,
                     "margin_unflipped_mean": float(margin[~f1].mean()),
                     "flip_frac_lowest_margin_decile": float(
                         f1[margin <= np.percentile(margin, 10)].mean())}
        L["part3"] = P3

        # Part 2: predictors
        H = torch.cat(acc["h"]).float().to(device)
        Y = torch.cat(acc["y"]).float().to(device)
        rs = np.concatenate(acc["row_sample"])
        cal = torch.from_numpy(np.isin(rs, list(calib_samples))).to(device)
        scA, bestA, predA, parA = fit_predictors(H[cal], Y[cal], H[~cal], Y[~cal])
        Yh = Y[~cal]
        R = Yh - predA
        L["part2_shapeA"] = {
            "n_calib": int(cal.sum()), "n_heldout": int((~cal).sum()),
            "scores": scA, "best": bestA,
            "storage_bytes_bf16": {k_: 2 * v for k_, v in parA.items()},
            "profile_original": channel_profile(Yh), "profile_residual": channel_profile(R),
            "code_direct": code_profile(Yh, Yh), "code_residual": code_profile(Yh, R),
        }
        # diag-affine residual coding too (it is the "free" predictor)
        a_pred = fit_predictors(H[cal], Y[cal], H[~cal], Y[~cal], full=False)
        L["part2_shapeA"]["code_residual_diag_affine"] = code_profile(Yh, Yh - a_pred[2]) \
            if a_pred[1] == "diag_affine" else None
        shapeA_pool["Xc"].append(H[cal].cpu()); shapeA_pool["Yc"].append(Y[cal].cpu())
        shapeA_pool["Xh"][li] = H[~cal].cpu(); shapeA_pool["Yh"][li] = Yh.cpu()

        # Shape B: per-expert partials
        YE = torch.cat(acc["ye"]).float().to(device)
        ye_row = np.concatenate(acc["ye_row"]); ye_exp = np.concatenate(acc["ye_exp"])
        XE = H[torch.from_numpy(ye_row).to(device)]
        ecal = torch.from_numpy(np.isin(rs[ye_row], list(calib_samples))).to(device)
        # shared predictor across experts
        scShared, bestShared, predShared, parShared = fit_predictors(
            XE[ecal], YE[ecal], XE[~ecal], YE[~ecal])
        # per-expert predictors; pool held-out residuals for an aggregate R²
        per_exp = []
        sse = {}
        min_rows = 64
        Yh_all = YE[~ecal]
        e_h = torch.from_numpy(ye_exp).to(device)[~ecal]
        preds_all = {}
        for e in range(n_exp):
            m_c = ecal & (torch.from_numpy(ye_exp).to(device) == e)
            m_h = (~ecal) & (torch.from_numpy(ye_exp).to(device) == e)
            nc, nh = int(m_c.sum()), int(m_h.sum())
            if nc < min_rows or nh < 8:
                per_exp.append({"expert": e, "n_calib": nc, "n_heldout": nh, "skipped": True})
                continue
            sc, best_e, _, par_e = fit_predictors(XE[m_c], YE[m_c], XE[m_h], YE[m_h],
                                                   ranks=[32, 128])
            per_exp.append({"expert": e, "n_calib": nc, "n_heldout": nh, "scores": sc,
                            "best": best_e})
        fitted = [p for p in per_exp if not p.get("skipped")]
        agg = {}
        for name in ["diag_affine", "rank32", "rank128", "full"]:
            vals = [p["scores"][name]["r2"] for p in fitted if name in p["scores"]]
            wts = [p["n_heldout"] for p in fitted if name in p["scores"]]
            ens = [p["scores"][name]["resid_energy_frac"] for p in fitted if name in p["scores"]]
            if vals:
                agg[name] = {"r2_weighted_mean": float(np.average(vals, weights=wts)),
                             "r2_p10": float(np.percentile(vals, 10)),
                             "r2_median": float(np.median(vals)),
                             "r2_p90": float(np.percentile(vals, 90)),
                             "resid_energy_weighted_mean": float(np.average(ens, weights=wts))}
        best_pe = max(agg, key=lambda n: agg[n]["r2_weighted_mean"]) if agg else None
        expert_params = sum(p.numel() for p in parts[li][2][0].parameters())
        L["part2_shapeB"] = {
            "n_rows_calib": int(ecal.sum()), "n_rows_heldout": int((~ecal).sum()),
            "experts_fitted": len(fitted), "experts_total": n_exp,
            "calib_rows_per_expert_median": float(np.median([p["n_calib"] for p in per_exp])),
            "shared_predictor": {"scores": scShared, "best": bestShared,
                                 "storage_bytes_bf16": {k_: 2 * v for k_, v in parShared.items()}},
            "per_expert_aggregate": agg, "per_expert_best": best_pe,
            "per_expert_storage_bytes_bf16_total": {
                "diag_affine": 2 * 2 * d * n_exp,
                "rank32": 2 * (32 * 2 * d + d) * n_exp,
                "rank128": 2 * (128 * 2 * d + d) * n_exp,
                "full": 2 * (d * d + d) * n_exp},
            "expert_param_bytes_bf16": 2 * expert_params,
            "profile_original": channel_profile(YE[~ecal]),
            "profile_residual_shared": channel_profile(YE[~ecal] - predShared),
            "code_direct": code_profile(YE[~ecal], YE[~ecal]),
            "code_residual_shared": code_profile(YE[~ecal], YE[~ecal] - predShared),
            "per_expert": per_exp,
        }
        results["layers"][str(li)] = L
        del H, Y, YE, XE
        torch.cuda.empty_cache()
        print(f"layer {li}: shapeA best {bestA} R2={scA[bestA]['r2']:.3f}  "
              f"shapeB shared {bestShared} R2={scShared[bestShared]['r2']:.3f}  "
              f"per-expert best {best_pe} "
              f"R2={agg[best_pe]['r2_weighted_mean'] if best_pe else float('nan'):.3f}")

    # Shape A: one predictor shared across layers vs per-layer
    Xc = torch.cat(shapeA_pool["Xc"]).to(device); Yc = torch.cat(shapeA_pool["Yc"]).to(device)
    cross = {}
    for li in sampled:
        sc, _, _, _ = fit_predictors(Xc, Yc, shapeA_pool["Xh"][li].to(device),
                                     shapeA_pool["Yh"][li].to(device), ranks=[128])
        cross[str(li)] = sc
    results["part2_shapeA_shared_across_layers"] = cross

    out_dir = os.path.join(args.output_dir, args.model, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "stats.json"), "w") as f:
        json.dump(results, f, indent=1)
    print(f"Wrote {out_dir}/stats.json")
    print(json.dumps(results["perplexity"], indent=1))


if __name__ == "__main__":
    main()
