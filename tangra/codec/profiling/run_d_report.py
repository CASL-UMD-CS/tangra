# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
"""
Run D report: paired comparisons per cell (via bootstrap_compare's paired()) and pooled per
model (both datasets, resampled within dataset), plus exact byte costs.

diff = ΔPPL%(A) − ΔPPL%(B) on the same samples; negative = A better. 95% bootstrap CI.

Usage:
    python profiling/run_d.py --summarize && python profiling/run_d_report.py
"""

import os
import json
import numpy as np

ROOT = "results/codec_2026-09/10_runD_spike_alloc"
N_BOOT = 5000
RANDOM = [f"random_b6p8_s{i}" for i in range(5)]
COMPARISONS = {
    "D1": [("spike_b6p8", c) for c in ["none", "uniform_b6", "uniform_b8"] + RANDOM]
          + [("uniform_b6", "none"), ("uniform_b8", "none")] + [(r, "uniform_b6") for r in RANDOM],
    "D2": [("derived_min5", "uniform_b6"), ("derived_min5", "reversed_min5"), ("derived_min5", "none"),
           ("reversed_min5", "uniform_b6")],
    "D3": [("f6_r7", c) for c in ["none", "uniform_b6", "uniform_b7", "spike_b6p8"]]
          + [("uniform_b7", "none")],
}


def losses(m, ds, scheme):
    r = json.load(open(f"{ROOT}/sym/{m}/{ds}/{scheme}/results.json"))["results"][0]
    return np.array(r["per_sample_baseline_loss"]), np.array(r["per_sample_compressed_loss"])


def dppl(base, comp, idx):
    b = np.exp(base[idx].mean(axis=-1))
    return (np.exp(comp[idx].mean(axis=-1)) - b) / b * 100


def paired(cells, a, b, rng):
    """cells: list of (m, ds). Pooled ΔPPL% difference: mean over cells of the per-cell difference,
    resampling samples within each cell."""
    diffs_boot, point = [], []
    per_cell_boot = []
    for m, ds in cells:
        base, A = losses(m, ds, a)
        _, B = losses(m, ds, b)
        n = len(base)
        idx = rng.integers(0, n, size=(N_BOOT, n))
        full = np.arange(n)
        point.append(dppl(base, A, full) - dppl(base, B, full))
        per_cell_boot.append(dppl(base, A, idx) - dppl(base, B, idx))
    boot = np.mean(per_cell_boot, axis=0)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(np.mean(point)), float(lo), float(hi)


def verdict(lo, hi):
    return "A better" if hi < 0 else ("B better" if lo > 0 else "within noise")


def main():
    rng = np.random.default_rng(0)
    bq = json.load(open(f"{ROOT}/bytes_and_quality.json"))
    out, lines = {"comparisons": {}, "bytes": bq}, []
    cells_all = [(m, ds) for m in bq for ds in bq[m]]
    for part, comps in COMPARISONS.items():
        lines.append(f"\n===== {part}   (diff = ΔPPL%(A) − ΔPPL%(B), 95% CI; negative = A better)")
        for a, b in comps:
            for m in sorted(bq):
                cells = [(m, ds) for ds in sorted(bq[m])
                         if os.path.exists(f"{ROOT}/sym/{m}/{ds}/{a}") and os.path.exists(f"{ROOT}/sym/{m}/{ds}/{b}")]
                if not cells:
                    continue
                row = []
                for c in cells + ([("pooled", None)] if len(cells) > 1 else []):
                    pt, lo, hi = paired(cells if c[0] == "pooled" else [c], a, b, rng)
                    key = f"{m}/{c[1] or 'pooled'}"
                    out["comparisons"].setdefault(part, {}).setdefault(f"{a} vs {b}", {})[key] = \
                        {"diff": pt, "ci95": [lo, hi], "verdict": verdict(lo, hi)}
                    row.append(f"{c[1] or 'POOLED'}: {pt:+.2f} [{lo:+.2f},{hi:+.2f}] {verdict(lo, hi)}")
                lines.append(f"  {a:>14s} vs {b:<14s} {m:8s} | " + " | ".join(row))

    # D1: does spike beat EVERY random draw (each CI below zero), or only their mean?
    lines.append("\n===== D1 spike vs random draws")
    for m in sorted(bq):
        for scope in sorted(bq[m]) + ["pooled"]:
            res = [out["comparisons"]["D1"][f"spike_b6p8 vs {r}"].get(f"{m}/{scope}") for r in RANDOM]
            res = [r for r in res if r]
            if not res:
                continue
            beats_all = all(r["ci95"][1] < 0 for r in res)
            better_pts = sum(r["diff"] < 0 for r in res)
            lines.append(f"  {m:8s} {scope:8s}: significantly better than {sum(r['ci95'][1] < 0 for r in res)}/5 draws; "
                         f"point estimate better than {better_pts}/5; beats every draw: {beats_all}")
            out.setdefault("d1_beats_every_draw", {})[f"{m}/{scope}"] = {
                "n_significant": sum(r["ci95"][1] < 0 for r in res), "n_point_better": better_pts,
                "beats_every_draw": beats_all}

    lines.append("\n===== bytes per token over all MoE layers, both directions (FtD one copy; DaB ×R)")
    for m in sorted(bq):
        for ds in sorted(bq[m]):
            e = bq[m][ds]
            lines.append(f"  {m}/{ds}: BF16 {e['bf16_bytes_per_token_FtD']:.0f} B/token, R(N=4) {e['R_N4']:.2f}")
            for n, s in e["schemes"].items():
                ov = s.get("byte_overhead_vs_uniform_b6", {})
                lines.append(f"    {n:16s} mean bits {s['mean_bits']:.3f}  FtD fixed {s['bytes_per_token_FtD']['fixed']:8.0f}  "
                             f"EC {s['bytes_per_token_FtD']['ec']:8.0f}  | DaB fixed {s['bytes_per_token_DaB_N4']['fixed']:8.0f}  "
                             f"EC {s['bytes_per_token_DaB_N4']['ec']:8.0f}  | vs u6 {ov.get('fixed', 0)*100:+.2f}% (EC {ov.get('ec', 0)*100:+.2f}%)  "
                             f"| ΔPPL {s['dppl_pct']:+.2f}%")
    text = "\n".join(lines) + "\n"
    print(text)
    open(f"{ROOT}/report.txt", "w").write(text)
    json.dump(out, open(f"{ROOT}/report.json", "w"), indent=2)


if __name__ == "__main__":
    main()
