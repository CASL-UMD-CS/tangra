# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
"""
Paired bootstrap comparison of compression schemes from orion_emulation.py outputs.

Reads <root>/<policy>/<model>/<dataset>/<scheme>/results.json (written with per-sample
losses) and, for every model / dataset / policy / sweep point, reports each scheme's
ΔPPL% and bandwidth saving, plus the paired difference

    diff = ΔPPL%(treatment) − ΔPPL%(control)

with a 95% bootstrap CI over samples (same samples resampled for both arms).
Negative diff = treatment better. A CI containing zero = no detectable difference.

Usage:
    python profiling/bootstrap_compare.py --root results/codec_2026-09/04_rot_int4_controls \
        --treatment rot_all_int4_low --controls rand_int4_low mag_int4_low \
        --show rot_all_int4
    python profiling/bootstrap_compare.py --root results/codec_2026-09/03_rot_int4 \
        --treatment rot_all_int8 --controls rot_high_int8 --show int8
"""

import os
import json
import argparse
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="Paired bootstrap comparison of schemes")
    p.add_argument("--root", required=True)
    p.add_argument("--treatment", required=True)
    p.add_argument("--controls", nargs="+", required=True)
    p.add_argument("--show", nargs="*", default=[],
                   help="Extra schemes to list alongside (no paired test)")
    p.add_argument("--policies", nargs="+", default=["mass", "rank"])
    p.add_argument("--models", nargs="+", default=["qwen", "deepseek"])
    p.add_argument("--datasets", nargs="+", default=["wikitext", "gsm8k"])
    p.add_argument("--n_boot", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_prefix", default="bootstrap",
                   help="Writes <root>/<out_prefix>.txt and .json")
    return p.parse_args()


def load(root, pol, m, ds, sk):
    f = os.path.join(root, pol, m, ds, sk, "results.json")
    if not os.path.exists(f):
        return None, None
    d = json.load(open(f))
    pname = d["sweep_param"]
    return pname, {r[pname]: r for r in d["results"]}


def ppl_pct(base, comp, idx):
    b = np.exp(base[idx].mean(axis=-1))
    c = np.exp(comp[idx].mean(axis=-1))
    return (c - b) / b * 100


def paired(rt, rc, rng, n_boot):
    base = np.array(rt["per_sample_baseline_loss"])
    base_c = np.array(rc["per_sample_baseline_loss"])
    if not np.allclose(base, base_c, atol=1e-4):
        raise ValueError("Baselines differ between arms — samples are not paired")
    t = np.array(rt["per_sample_compressed_loss"])
    c = np.array(rc["per_sample_compressed_loss"])
    n = len(base)
    idx = rng.integers(0, n, size=(n_boot, n))
    diff = ppl_pct(base, t, idx) - ppl_pct(base, c, idx)
    full = np.arange(n)
    point = float(ppl_pct(base, t, full) - ppl_pct(base, c, full))
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return point, float(lo), float(hi)


def verdict(lo, hi):
    if hi < 0:
        return "treatment better"
    if lo > 0:
        return "control better"
    return "no difference"


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    schemes = [args.treatment] + args.controls + args.show
    lines, records = [], []
    lines.append(f"Paired bootstrap: diff = ΔPPL%({args.treatment}) − ΔPPL%(control), "
                 f"95% CI, n_boot={args.n_boot}. Negative = {args.treatment} better.")

    for pol in args.policies:
        for m in args.models:
            for ds in args.datasets:
                R, pname = {}, None
                for sk in schemes:
                    pn, r = load(args.root, pol, m, ds, sk)
                    if r is not None:
                        R[sk], pname = r, pn
                if args.treatment not in R:
                    continue
                params = sorted(R[args.treatment])
                n = R[args.treatment][params[0]]["n_samples"]
                lines.append(f"\n=== {pol.upper()} | {m} / {ds} | n={n} | "
                             f"baseline PPL={R[args.treatment][params[0]]['ppl_baseline']:.3f}")
                hdr = (f"{pname:>8} {'imp%':>5} | "
                       + " | ".join(f"{sk:>20}" for sk in schemes if sk in R)
                       + " || " + " | ".join(f"vs {c} [95% CI]" for c in args.controls if c in R))
                lines.append(hdr)
                for p in params:
                    cells = " | ".join(
                        f"{R[sk][p]['ppl_delta_pct']:>+6.2f}% @{R[sk][p]['bandwidth_reduction_pct']:>5.1f}%"
                        for sk in schemes if sk in R and p in R[sk])
                    comps = []
                    rec = {"policy": pol, "model": m, "dataset": ds, pname: p,
                           "important_fraction": R[args.treatment][p]["important_fraction_mean"],
                           "schemes": {sk: {"ppl_delta_pct": R[sk][p]["ppl_delta_pct"],
                                            "bandwidth_reduction_pct": R[sk][p]["bandwidth_reduction_pct"]}
                                       for sk in schemes if sk in R and p in R[sk]},
                           "paired": {}}
                    for c in args.controls:
                        if c not in R or p not in R[c]:
                            continue
                        pt, lo, hi = paired(R[args.treatment][p], R[c][p], rng, args.n_boot)
                        comps.append(f"{pt:+.2f} [{lo:+.2f},{hi:+.2f}] {verdict(lo, hi)}")
                        rec["paired"][c] = {"diff": pt, "ci_lo": lo, "ci_hi": hi,
                                            "verdict": verdict(lo, hi)}
                    lines.append(f"{p:>8} {rec['important_fraction']*100:>5.1f} | {cells} || "
                                 + " | ".join(comps))
                    records.append(rec)

    # Tally of verdicts per control
    lines.append("\n=== Verdict tally (all settings) ===")
    for c in args.controls:
        vs = [r["paired"][c]["verdict"] for r in records if c in r["paired"]]
        lines.append(f"vs {c}: " + ", ".join(f"{v}={vs.count(v)}" for v in
                     ["treatment better", "no difference", "control better"]) + f"  (of {len(vs)})")

    text = "\n".join(lines) + "\n"
    print(text)
    with open(os.path.join(args.root, f"{args.out_prefix}.txt"), "w") as f:
        f.write(text)
    with open(os.path.join(args.root, f"{args.out_prefix}.json"), "w") as f:
        json.dump({"treatment": args.treatment, "controls": args.controls,
                   "n_boot": args.n_boot, "seed": args.seed, "records": records}, f, indent=2)


if __name__ == "__main__":
    main()
