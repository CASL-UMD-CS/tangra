# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
"""
Run B — per-layer bit allocation (resumable cases, same mechanism as bidir_codec.py).

B1  Sensitivity profile over ALL MoE layers: for each (layer, direction) — forward = MoE input,
    return = gate-combined MoE output before the residual add — compress only that site at
    --probe_bits with the rotated per-token absmax codec. Record per-sample ΔLoss vs baseline
    (paired bootstrap CI) and the injected error energy (clean upstream, so it is measured on
    the clean pass), to report the profile raw and per unit of injected error.

B2  Allocation evaluated on HELD-OUT samples (disjoint from B1). Slots = (layer, direction),
    all MoE layers, bidirectional FtD. Integer bit widths in [min_bits, max_bits] with mean
    exactly budget_bits. Both directions have equal copy counts in both disaggregation
    families (DaB returns one summed payload per peer), so equal mean bits = equal bytes.
      uniform   every slot at budget_bits
      derived   greedy minimization of Σ s_i · 4^-(b_i - min_bits) (distortion ~6 dB/bit;
                s_i = B1 ΔLoss, non-positive estimates floored) — optimal for this separable
                convex objective; more bits go to more sensitive slots
      reversed  the same bit multiset assigned by reversed sensitivity rank (control)

Cases under <output_dir>/cases/<model>/<dataset>/:
  meta, b1_clean, b1_<dir>_L<layer>, alloc, b2_base, b2_<allocation>

Usage:
    python profiling/layer_alloc.py --model qwen --dataset wikitext
"""

import os
import sys
import json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import argparse
import numpy as np
import torch
from scipy.stats import spearmanr
from tqdm import tqdm

from orion_emulation import load_data
from codec_feasibility import rot_quant
from bidir_codec import load_model, moe_map, run_loss, write_scheme, CaseStore

DIRS = ("fwd", "ret")
ALLOCS = ("uniform", "derived", "reversed")


def parse_args():
    p = argparse.ArgumentParser(description="Per-layer sensitivity and bit allocation (resumable)")
    p.add_argument("--model", choices=["qwen", "deepseek", "mixtral"], required=True)
    p.add_argument("--dataset", choices=["wikitext", "sharegpt", "gsm8k"], default="wikitext")
    p.add_argument("--num_profile", type=int, default=32)
    p.add_argument("--num_eval", type=int, default=32)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--probe_bits", type=int, default=4)
    p.add_argument("--budget_bits", type=int, default=6)
    p.add_argument("--min_bits", type=int, default=4)
    p.add_argument("--max_bits", type=int, default=8)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output_dir", type=str, default="results/codec_2026-09/09_runB_layer_alloc")
    return p.parse_args()


def greedy_alloc(s, budget_total, lo, hi):
    """Integer b_i ∈ [lo, hi], Σ b_i = budget_total, minimizing Σ s_i 4^-(b_i - lo)."""
    b = np.full(len(s), lo)
    while b.sum() < budget_total:
        gain = np.where(b < hi, s * (4.0 ** -(b - lo)) * 0.75, -np.inf)   # D(b) - D(b+1)
        b[int(np.argmax(gain))] += 1
    return b


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    store = CaseStore(os.path.join(args.output_dir, "cases", args.model, args.dataset))
    tok, model = load_model(args.model)
    device = next(model.parameters()).device
    d = model.config.hidden_size
    moe_layers, moes = moe_map(model, args.model)
    data = load_data(tok, args.dataset, args.num_profile + args.num_eval, args.max_length)
    prof, evals = data[:args.num_profile], data[args.num_profile:]
    if not store.done("meta"):
        store.save("meta", {**vars(args), "moe_layers": moe_layers, "hidden_dim": d,
                            "n_profile": len(prof), "n_eval": len(evals)})
    print(f"{len(moe_layers)} MoE layers; profile {len(prof)} / eval {len(evals)} samples")

    # ── B1 clean pass: baseline loss + injected error energy per site ──
    if not store.done("b1_clean"):
        base, ntok = [], []
        err = {dr: {str(li): [] for li in moe_layers} for dr in DIRS}
        sig = {dr: {str(li): [] for li in moe_layers} for dr in DIRS}
        for s in tqdm(prof, desc="B1 clean"):
            ids = s["input_ids"].to(device)
            ntok.append(int(ids.shape[1]))
            hs = []
            for li in moe_layers:
                def pre(m, inp, _li=str(li)):
                    x = inp[0].float()
                    err["fwd"][_li].append((rot_quant(inp[0], args.probe_bits).float() - x).square().sum().item())
                    sig["fwd"][_li].append(x.square().sum().item())

                def post(m, inp, out, _li=str(li)):
                    y = out[0] if isinstance(out, tuple) else out
                    yf = y.float()
                    err["ret"][_li].append((rot_quant(y, args.probe_bits).float() - yf).square().sum().item())
                    sig["ret"][_li].append(yf.square().sum().item())
                hs += [moes[li].register_forward_pre_hook(pre), moes[li].register_forward_hook(post)]
            try:
                base.append(run_loss(model, ids))
            finally:
                for h in hs:
                    h.remove()
        store.save("b1_clean", {"base": base, "ntok": ntok, "err": err, "sig": sig})
    clean = store.load("b1_clean")

    # ── B1 single-site probes ──
    for li in moe_layers:
        for dr in DIRS:
            name = f"b1_{dr}_L{li}"
            if store.done(name):
                continue
            plan = {li: (args.probe_bits, None, "combined") if dr == "fwd"
                    else (None, args.probe_bits, "combined")}
            dl = [run_loss(model, s["input_ids"].to(device), moes, plan) - clean["base"][i]
                  for i, s in enumerate(tqdm(prof, desc=name))]
            store.save(name, {"dloss": dl})

    # ── profile + allocation (deterministic from B1 cases) ──
    S = len(prof)
    boots = [rng.integers(0, S, S) for _ in range(args.n_boot)]
    ntok = np.array(clean["ntok"])
    profile = {dr: {} for dr in DIRS}
    for dr in DIRS:
        for li in moe_layers:
            v = np.array(store.load(f"b1_{dr}_L{li}")["dloss"])
            e = np.array(clean["err"][dr][str(li)])
            bs = [v[i].mean() for i in boots]
            profile[dr][str(li)] = {
                "dloss": float(v.mean()),
                "dloss_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                "dppl_pct": float((np.exp(v.mean()) - 1) * 100),
                "err_energy_per_token": float((e / ntok).mean()),
                "rel_err_energy": float(e.sum() / np.sum(clean["sig"][dr][str(li)])),
                "dloss_per_unit_err": float(v.mean() / (e / ntok).mean()),
            }
    trend = {}
    for dr in DIRS:
        ys = [profile[dr][str(li)]["dloss"] for li in moe_layers]
        yn = [profile[dr][str(li)]["dloss_per_unit_err"] for li in moe_layers]
        trend[dr] = {"spearman_depth_dloss": float(spearmanr(moe_layers, ys).correlation),
                     "spearman_depth_per_unit_err": float(spearmanr(moe_layers, yn).correlation),
                     "n_layers_ci_above_zero": int(sum(profile[dr][str(li)]["dloss_ci95"][0] > 0
                                                       for li in moe_layers)),
                     "n_layers": len(moe_layers),
                     "sum_single_site_dloss": float(np.sum(ys))}
    trend["spearman_fwd_vs_ret"] = float(spearmanr(
        [profile["fwd"][str(li)]["dloss"] for li in moe_layers],
        [profile["ret"][str(li)]["dloss"] for li in moe_layers]).correlation)

    slots = [(li, dr) for li in moe_layers for dr in DIRS]
    if not store.done("alloc"):
        raw = np.array([profile[dr][str(li)]["dloss"] for li, dr in slots])
        pos = raw[raw > 0]
        floor = float(np.percentile(pos, 10)) * 0.1 if len(pos) else 1e-6
        sens = np.maximum(raw, floor)
        total = args.budget_bits * len(slots)
        b_der = greedy_alloc(sens, total, args.min_bits, args.max_bits)
        order = np.argsort(sens)
        b_rev = np.empty_like(b_der)
        b_rev[order] = b_der[order[::-1]]
        assert b_der.sum() == b_rev.sum() == total
        store.save("alloc", {"floor": floor, "slots": [f"{li}/{dr}" for li, dr in slots],
                             "uniform": [args.budget_bits] * len(slots),
                             "derived": b_der.tolist(), "reversed": b_rev.tolist()})
    alloc = store.load("alloc")

    def plan_of(bits):
        p = {li: [None, None, "combined"] for li in moe_layers}
        for (li, dr), b in zip(slots, bits):
            p[li][0 if dr == "fwd" else 1] = int(b)
        return {li: tuple(v) for li, v in p.items()}

    # ── B2 on held-out samples ──
    if not store.done("b2_base"):
        store.save("b2_base", {"loss": [run_loss(model, s["input_ids"].to(device))
                                        for s in tqdm(evals, desc="b2_base")]})
    for name in ALLOCS:
        if store.done(f"b2_{name}"):
            continue
        plan = plan_of(alloc[name])
        store.save(f"b2_{name}", {"loss": [run_loss(model, s["input_ids"].to(device), moes, plan)
                                           for s in tqdm(evals, desc=f"b2_{name}")]})

    # ── outputs ──
    ev_base = store.load("b2_base")["loss"]
    root = os.path.join(args.output_dir, "sym")
    saving = (1 - (d * args.budget_bits / 8 + 4) / (2 * d)) * 100
    for name in ALLOCS:
        write_scheme(root, args.model, args.dataset, name,
                     [{"bits": args.budget_bits, "base": ev_base,
                       "comp": store.load(f"b2_{name}")["loss"], "saving_pct": saving}])
    write_scheme(root, args.model, args.dataset, "none",
                 [{"bits": args.budget_bits, "base": ev_base, "comp": ev_base}])
    out_dir = os.path.join(args.output_dir, args.model, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    json.dump({"config": store.load("meta"), "profile": profile, "trend": trend,
               "allocations": {n: dict(zip(alloc["slots"], alloc[n])) for n in ALLOCS},
               "sensitivity_floor": alloc["floor"],
               "allocation_method": "integer bits, greedy on s_i*4^-(b-min_bits); "
                                    "non-positive sensitivities floored"},
              open(os.path.join(out_dir, "profile.json"), "w"), indent=2)
    print(json.dumps(trend, indent=1))
    for name in ALLOCS:
        print(f"{name:9s} ΔPPL {(np.exp(np.mean(store.load(f'b2_{name}')['loss'])) / np.exp(np.mean(ev_base)) - 1) * 100:+.2f}%")


if __name__ == "__main__":
    main()
