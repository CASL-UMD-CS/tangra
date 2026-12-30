# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
"""
Run D — spike protection (D1), allocation repair (D2), one asymmetric cell (D3).

All schemes: rotated per-token absmax codec on both directions at every MoE layer (FtD
return = gate-combined output), per-slot bit widths. One fixed evaluation set per model
and dataset: samples [32, 32 + num_eval) of load_data, disjoint from the 32 samples used
for the Run B probe profile (which chose the spike slots and drives D2).

Schemes (per model, dataset):
  uniform_b6, uniform_b8           references (uniform_b7 too for deepseek, for D3)
  spike_b6p8                       b=6, b=8 at the spike slots
  random_b6p8_s{0..4}              b=6, b=8 at random slots: same count and direction mix as
                                   the spike set, spike slots excluded, seeds 0..4
  derived_min5, reversed_min5      Run B greedy allocation with min_bits=5 (same profile,
                                   rule, mean-6 budget; reversed = same multiset by
                                   reversed sensitivity rank)
  f6_r7                            deepseek only: forward 6, return 7
  none                             uncompressed (control for CIs against baseline)

Bytes: every slot costs d*r/8 + 4 per token (fp32 scale), r = b (fixed rate) or the Run A
static-table entropy rate for that direction and b. Totals are per token over all MoE
layers and both directions; FtD = one copy each way, DaB = R(N=4) copies each way.

Cases are resumable (<output_dir>/cases/<model>/<dataset>/<case>.json); orion_emulation-
format results go to <output_dir>/sym/... for profiling/bootstrap_compare.py (all schemes
at param bits=6 so they pair).

Usage:
    python profiling/run_d.py --model deepseek --dataset wikitext
    python profiling/run_d.py --summarize
"""

import os
import sys
import json
import glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import argparse
import numpy as np

SPIKES = {"deepseek": ["1/ret", "26/ret", "27/ret", "27/fwd"],
          "qwen": ["6/ret", "17/ret"]}
N_RANDOM = 5
DIRS = ("fwd", "ret")


def parse_args():
    p = argparse.ArgumentParser(description="Run D (resumable)")
    p.add_argument("--model", choices=["qwen", "deepseek"])
    p.add_argument("--dataset", choices=["wikitext", "gsm8k"])
    p.add_argument("--num_eval", type=int, default=96)
    p.add_argument("--profile_offset", type=int, default=32,
                   help="samples before this index were used for the Run B profile")
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--layer_alloc_dir", default="results/codec_2026-09/09_runB_layer_alloc")
    p.add_argument("--bidir_dir", default="results/codec_2026-09/08_runA_bidirectional")
    p.add_argument("--output_dir", default="results/codec_2026-09/10_runD_spike_alloc")
    p.add_argument("--summarize", action="store_true")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────
# Allocations (CPU)
# ──────────────────────────────────────────────────────────────
def slot_list(moe_layers):
    return [f"{li}/{dr}" for li in moe_layers for dr in DIRS]


def profile_sensitivity(la_cases, moe_layers):
    """Run B probe means per slot (same floor rule as layer_alloc.py)."""
    raw = np.array([np.mean(json.load(open(f"{la_cases}/b1_{dr}_L{li}.json"))["dloss"])
                    for li in moe_layers for dr in DIRS])
    pos = raw[raw > 0]
    floor = float(np.percentile(pos, 10)) * 0.1 if len(pos) else 1e-6
    return np.maximum(raw, floor), floor


def build_allocations(model, moe_layers, la_cases):
    from layer_alloc import greedy_alloc
    slots = slot_list(moe_layers)
    n = len(slots)
    alloc = {"uniform_b6": [6] * n, "uniform_b8": [8] * n}
    if model == "deepseek":
        alloc["uniform_b7"] = [7] * n
        alloc["f6_r7"] = [6 if s.endswith("fwd") else 7 for s in slots]
    spikes = SPIKES[model]
    assert all(s in slots for s in spikes), f"spike slot missing from {slots[:4]}..."
    alloc["spike_b6p8"] = [8 if s in spikes else 6 for s in slots]
    n_by_dir = {dr: sum(s.endswith(dr) for s in spikes) for dr in DIRS}
    for seed in range(N_RANDOM):
        rng = np.random.default_rng(seed)
        chosen = []
        for dr in DIRS:
            pool = [s for s in slots if s.endswith(dr) and s not in spikes]
            chosen += list(rng.choice(pool, size=n_by_dir[dr], replace=False))
        alloc[f"random_b6p8_s{seed}"] = [8 if s in chosen else 6 for s in slots]
    sens, floor = profile_sensitivity(la_cases, moe_layers)
    b_der = greedy_alloc(sens, 6 * n, 5, 8)
    order = np.argsort(sens)
    b_rev = np.empty_like(b_der)
    b_rev[order] = b_der[order[::-1]]
    assert b_der.sum() == b_rev.sum() == 6 * n
    alloc["derived_min5"] = b_der.tolist()
    alloc["reversed_min5"] = b_rev.tolist()
    return slots, alloc, floor


# ──────────────────────────────────────────────────────────────
# GPU cases
# ──────────────────────────────────────────────────────────────
def run_cases(args):
    import torch
    from tqdm import tqdm
    from orion_emulation import load_data
    from bidir_codec import load_model, moe_map, run_loss, CaseStore

    store = CaseStore(os.path.join(args.output_dir, "cases", args.model, args.dataset))
    la_cases = os.path.join(args.layer_alloc_dir, "cases", args.model, args.dataset)
    tok, model = load_model(args.model)
    device = next(model.parameters()).device
    moe_layers, moes = moe_map(model, args.model)
    slots, alloc, floor = build_allocations(args.model, moe_layers, la_cases)
    data = load_data(tok, args.dataset, args.profile_offset + args.num_eval, args.max_length)
    evals = data[args.profile_offset:]
    assert len(evals) == args.num_eval, f"only {len(evals)} eval samples available"
    if not store.done("meta"):
        store.save("meta", {"model": args.model, "dataset": args.dataset, "moe_layers": moe_layers,
                            "hidden_dim": model.config.hidden_size, "slots": slots,
                            "allocations": alloc, "sensitivity_floor": floor,
                            "spikes": SPIKES[args.model], "num_eval": len(evals),
                            "eval_sample_range": [args.profile_offset, args.profile_offset + len(evals)]})

    def plan_of(bits):
        p = {li: [None, None, "combined"] for li in moe_layers}
        for s, b in zip(slots, bits):
            li, dr = s.split("/")
            p[int(li)][0 if dr == "fwd" else 1] = int(b)
        return {li: tuple(v) for li, v in p.items()}

    if not store.done("baseline"):
        store.save("baseline", {"loss": [run_loss(model, s["input_ids"].to(device))
                                         for s in tqdm(evals, desc="baseline")]})
    for name, bits in alloc.items():
        if store.done(name):
            print(f"skip {name} (exists)")
            continue
        plan = plan_of(bits)
        losses = []
        for s in tqdm(evals, desc=name):
            losses.append(run_loss(model, s["input_ids"].to(device), moes, plan))
        torch.cuda.empty_cache()
        store.save(name, {"loss": losses})
        print(f"done {name}")


# ──────────────────────────────────────────────────────────────
# Summary (CPU): bytes and orion-format results
# ──────────────────────────────────────────────────────────────
def summarize(args):
    from bidir_codec import write_scheme, CaseStore
    out = {}
    for cdir in sorted(glob.glob(os.path.join(args.output_dir, "cases", "*", "*"))):
        store = CaseStore(cdir)
        if not (store.done("meta") and store.done("baseline")):
            continue
        meta = store.load("meta")
        m, ds, d = meta["model"], meta["dataset"], meta["hidden_dim"]
        rates = json.load(open(os.path.join(args.bidir_dir, m, ds, "rates.json")))
        H = rates["rates_bits_per_value"]
        R4 = rates["replication_mean"]["4"]
        base = store.load("baseline")["loss"]
        n_slots = len(meta["slots"])
        bf16 = n_slots * 2 * d
        entry = {"R_N4": R4, "bf16_bytes_per_token_FtD": bf16, "schemes": {}}
        for name, bits in meta["allocations"].items():
            if not store.done(name):
                continue
            fixed = sum(d * b / 8 + 4 for b in bits)
            ec = sum(d * H["fwd" if s.endswith("fwd") else "ret"][str(b)]["mean"] / 8 + 4
                     for s, b in zip(meta["slots"], bits))
            loss = np.array(store.load(name)["loss"])
            entry["schemes"][name] = {
                "mean_bits": float(np.mean(bits)),
                "bits_histogram": {str(b): int(np.sum(np.array(bits) == b)) for b in range(4, 9)},
                "bytes_per_token_FtD": {"fixed": fixed, "ec": ec},
                "bytes_per_token_DaB_N4": {"fixed": fixed * R4, "ec": ec * R4},
                "saving_vs_bf16": {"fixed": 1 - fixed / bf16, "ec": 1 - ec / bf16},
                "dppl_pct": float((np.exp(loss.mean() - np.mean(base)) - 1) * 100),
            }
            write_scheme(os.path.join(args.output_dir, "sym"), m, ds, name,
                         [{"bits": 6, "base": base, "comp": loss.tolist(),
                           "saving_pct": (1 - fixed / bf16) * 100}])
        write_scheme(os.path.join(args.output_dir, "sym"), m, ds, "none",
                     [{"bits": 6, "base": base, "comp": base}])
        u6 = entry["schemes"].get("uniform_b6")
        if u6:
            for name, e in entry["schemes"].items():
                e["byte_overhead_vs_uniform_b6"] = {k: e["bytes_per_token_FtD"][k] / u6["bytes_per_token_FtD"][k] - 1
                                                    for k in ("fixed", "ec")}
        out.setdefault(m, {})[ds] = entry
    os.makedirs(args.output_dir, exist_ok=True)
    json.dump(out, open(os.path.join(args.output_dir, "bytes_and_quality.json"), "w"), indent=2)
    print(json.dumps({m: {ds: {n: [round(e["dppl_pct"], 2), round(e["bytes_per_token_FtD"]["fixed"])]
                                for n, e in v["schemes"].items()} for ds, v in dd.items()}
                      for m, dd in out.items()}, indent=1))


if __name__ == "__main__":
    a = parse_args()
    if a.summarize:
        summarize(a)
    else:
        if not (a.model and a.dataset):
            raise SystemExit("--model and --dataset are required unless --summarize")
        run_cases(a)
