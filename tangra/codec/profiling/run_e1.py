# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
"""
Run E1 — payload-to-stream energy ratios at every MoE layer (hooks and norms, no perplexity).

Per token, at every MoE layer:
  x  MoE module input (post_attention_layernorm output; the forward dispatch payload)
  r  residual stream the MoE output is added to (input of post_attention_layernorm)
  y  MoE module output before the residual add (the FtD return payload)
recording squared L2 norms and max-abs of each. Ratios: ||y||²/||x||² (the reference as
specified) and ||y||²/||r||² (the tensor y is actually added to).

Samples: the 96 held-out evaluation samples used by Run D / ShareGPT (indices 32..127).
Raw per-token arrays → <out>/raw/<model>_<dataset>.npz; analysis via --analyze (CPU),
which correlates the per-layer ratio with the return-path damage profile (Run B for
wikitext/gsm8k, the ShareGPT run for sharegpt).

Usage:
    python profiling/run_e1.py --model qwen --dataset wikitext
    python profiling/run_e1.py --analyze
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

KEYS = ("e_x", "e_r", "e_y", "m_x", "m_r", "m_y")


def parse_args():
    p = argparse.ArgumentParser(description="Run E1: payload/stream energy ratios")
    p.add_argument("--model", choices=["qwen", "deepseek"])
    p.add_argument("--dataset", choices=["wikitext", "gsm8k", "sharegpt"])
    p.add_argument("--offset", type=int, default=32)
    p.add_argument("--num_eval", type=int, default=96)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--output_dir", default="results/codec_2026-09/12_runE_payload_vs_stream")
    p.add_argument("--analyze", action="store_true")
    return p.parse_args()


def load_eval(tok, model_key, dataset, n, offset, max_length):
    if dataset == "sharegpt":
        from sharegpt_chat import load_sharegpt_chat
        data, _ = load_sharegpt_chat(tok, model_key, offset + n, max_length)
    else:
        from orion_emulation import load_data
        data = load_data(tok, dataset, offset + n, max_length)
    return data[offset:offset + n]


def capture(args):
    import torch
    from tqdm import tqdm
    from bidir_codec import load_model, moe_map
    out_path = os.path.join(args.output_dir, "raw", f"{args.model}_{args.dataset}.npz")
    if os.path.exists(out_path):
        print(f"exists: {out_path}")
        return
    tok, model = load_model(args.model)
    device = next(model.parameters()).device
    moe_layers, moes = moe_map(model, args.model)
    data = load_eval(tok, args.model, args.dataset, args.num_eval, args.offset, args.max_length)
    assert len(data) == args.num_eval
    acc = {li: {k: [] for k in KEYS} for li in moe_layers}
    hs = []
    for li in moe_layers:
        norm = model.model.layers[li].post_attention_layernorm

        def pre_norm(mod, inp, _li=li):
            r = inp[0].reshape(-1, inp[0].shape[-1]).float()
            acc[_li]["e_r"].append(r.square().sum(-1).cpu()); acc[_li]["m_r"].append(r.abs().amax(-1).cpu())

        def pre_moe(mod, inp, _li=li):
            x = inp[0].reshape(-1, inp[0].shape[-1]).float()
            acc[_li]["e_x"].append(x.square().sum(-1).cpu()); acc[_li]["m_x"].append(x.abs().amax(-1).cpu())

        def post_moe(mod, inp, out, _li=li):
            y = (out[0] if isinstance(out, tuple) else out)
            y = y.reshape(-1, y.shape[-1]).float()
            acc[_li]["e_y"].append(y.square().sum(-1).cpu()); acc[_li]["m_y"].append(y.abs().amax(-1).cpu())

        hs += [norm.register_forward_pre_hook(pre_norm), moes[li].register_forward_pre_hook(pre_moe),
               moes[li].register_forward_hook(post_moe)]
    ntok = []
    try:
        with torch.no_grad():
            for s in tqdm(data, desc=f"{args.model}/{args.dataset}"):
                ids = s["input_ids"].to(device)
                ntok.append(ids.shape[1])
                model(input_ids=ids, use_cache=False)
    finally:
        for h in hs:
            h.remove()
    arrs = {f"L{li}_{k}": torch.cat(acc[li][k]).numpy().astype(np.float32) for li in moe_layers for k in KEYS}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(out_path, layers=np.array(moe_layers), ntok=np.array(ntok), **arrs)
    print(f"wrote {out_path}")


def damage_profile(model, dataset):
    """Return-path single-site ΔLoss at b=4 (mean, CI) per layer."""
    if dataset == "sharegpt":
        from bidir_codec import CaseStore
        from run_sharegpt import profile_from_cases
        st = CaseStore(f"results/codec_2026-09/11_runS_sharegpt/cases/{model}/sharegpt")
        layers = json.load(open(f"results/codec_2026-09/11_runS_sharegpt/cases/{model}/sharegpt/meta.json"))["moe_layers"]
        return profile_from_cases(st, layers, 2000)["ret"]
    return json.load(open(f"results/codec_2026-09/09_runB_layer_alloc/{model}/{dataset}/profile.json"))["profile"]["ret"]


def analyze(args):
    from scipy.stats import spearmanr
    out, lines = {}, []
    for f in sorted(glob.glob(os.path.join(args.output_dir, "raw", "*.npz"))):
        m, ds = os.path.basename(f)[:-4].split("_")
        z = np.load(f)
        layers = [int(l) for l in z["layers"]]
        prof = damage_profile(m, ds)
        per = {}
        for li in layers:
            ex, er, ey = z[f"L{li}_e_x"], z[f"L{li}_e_r"], z[f"L{li}_e_y"]
            rx, rr = ey / np.maximum(ex, 1e-30), ey / np.maximum(er, 1e-30)
            lx, lr = np.log10(np.maximum(rx, 1e-30)), np.log10(np.maximum(rr, 1e-30))
            per[li] = {
                "ratio_y_x": {"energy_ratio": float(ey.sum() / ex.sum()), "mean": float(rx.mean()), "median": float(np.median(rx)),
                              "log10_p10": float(np.percentile(lx, 10)), "log10_p90": float(np.percentile(lx, 90))},
                "ratio_y_r": {"energy_ratio": float(ey.sum() / er.sum()), "mean": float(rr.mean()), "median": float(np.median(rr)),
                              "log10_p10": float(np.percentile(lr, 10)), "log10_p90": float(np.percentile(lr, 90))},
                "maxabs_y_over_x_median": float(np.median(z[f"L{li}_m_y"] / np.maximum(z[f"L{li}_m_x"], 1e-30))),
                "maxabs_y_over_r_median": float(np.median(z[f"L{li}_m_y"] / np.maximum(z[f"L{li}_m_r"], 1e-30))),
                "damage_dloss": prof[str(li)]["dloss"], "damage_ci95": prof[str(li)]["dloss_ci95"],
            }
        dmg = np.array([per[l]["damage_dloss"] for l in layers])
        sig = [l for l in layers if per[l]["damage_ci95"][0] > 0]
        top_dmg = sorted(layers, key=lambda l: -per[l]["damage_dloss"])[:4]
        res = {"layers": per, "sig_layers": sig}
        lines.append(f"\n===== {m}/{ds}: {len(layers)} MoE layers; return-path damage CI>0 at {sig}")
        for ref in ("ratio_y_x", "ratio_y_r"):
            ratio = np.array([per[l][ref]["energy_ratio"] for l in layers])
            rank = {l: int((ratio > ratio[i]).sum()) + 1 for i, l in enumerate(layers)}   # 1 = largest
            rho_all = spearmanr(ratio, dmg).correlation
            rho_sig = spearmanr([per[l][ref]["energy_ratio"] for l in sig], [per[l]["damage_dloss"] for l in sig]).correlation \
                if len(sig) >= 3 else float("nan")
            within = [per[l][ref]["log10_p90"] - per[l][ref]["log10_p10"] for l in layers]
            across = float(np.log10(ratio.max() / ratio.min()))
            res[ref] = {"spearman_all_layers": float(rho_all), "spearman_sig_layers": float(rho_sig),
                        "rank_of_top_damage_layers": {l: rank[l] for l in top_dmg},
                        "rank_of_sig_layers": {l: rank[l] for l in sig},
                        "across_layer_span_log10": across, "within_layer_p10_p90_log10_median": float(np.median(within)),
                        "within_layer_p10_p90_log10_max": float(np.max(within))}
            lines.append(f"  {ref}: Spearman vs damage — all layers {rho_all:+.2f}, CI>0 layers {rho_sig:+.2f}; "
                         f"top-damage layers {top_dmg} have ratio ranks {[rank[l] for l in top_dmg]} of {len(layers)}; "
                         f"across-layer span {across:.1f} decades; within-layer p10–p90 median {np.median(within):.2f} "
                         f"decades (max {np.max(within):.2f})")
        out.setdefault(m, {})[ds] = res
    text = "\n".join(lines) + "\n"
    print(text)
    open(os.path.join(args.output_dir, "e1_report.txt"), "w").write(text)
    json.dump(out, open(os.path.join(args.output_dir, "e1_report.json"), "w"), indent=2)


if __name__ == "__main__":
    a = parse_args()
    if a.analyze:
        analyze(a)
    else:
        if not (a.model and a.dataset):
            raise SystemExit("--model and --dataset required unless --analyze")
        capture(a)
