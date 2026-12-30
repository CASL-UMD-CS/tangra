# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
"""
Run A — bidirectional coding of the attention↔expert boundary.

Codec (both directions): Hadamard rotation → per-token absmax INT-b → dequantize → inverse
rotation, at every MoE layer. Two return-path variants, each with its own model runs:
  combined  gate-combined MoE output before the residual add (forward-then-dispatch payload)
  partials  each routed expert's and the shared expert's output before gate weighting
            (hooks on the expert modules; per-token absmax makes the quantization invariant
            to the later gate scaling)

GPU work is split into resumable cases. Each case writes one file under
<output_dir>/cases/<model>/<dataset>/<case>.json (atomically); existing files are skipped,
so a requeued job only repeats the case that was running when it was preempted.
  baseline            per-sample uncompressed loss
  rates               per-sample symbol histograms (fwd / combined / partials) at every
                      --layer_stride-th MoE layer, plus distinct-destination-node counts
  <scheme>_b<b>       per-sample compressed loss; schemes fwd, ret, bidir_ftd, bidir_dab
                      (b = 4..8) and asym_f6_r5, asym_f5_r6 (combined return)

Copy counts do not change what the model sees (every copy decompresses identically), so they
are applied afterwards by --aggregate (CPU only), which also builds static per-layer,
per-direction entropy tables (2-fold cross-fitted) and writes orion_emulation-format results
for profiling/bootstrap_compare.py.

Bandwidth model (per token per layer, hidden d; codec at r bits/value = d*r/8 + 4 bytes):
  FtD  forward 1 copy, return 1 copy (gate-combined output)
  DaB  forward R copies, return R copies — expert-parallel kernels send a token to each
       distinct peer rank once and each peer returns one summed contribution; R = mean
       distinct expert nodes per token under round-robin placement (N = 2, 4, 8)

Usage:
    python profiling/bidir_codec.py --model qwen --dataset wikitext        # GPU cases
    python profiling/bidir_codec.py --aggregate                             # CPU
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
import torch
from tqdm import tqdm

from orion_emulation import MODEL_NAMES, MODEL_TRUST_REMOTE_CODE, resolve_model_path, find_moe_module
from codec_feasibility import (
    rot_quant, rot_symbols, token_hist, table_from, cross_entropy_bits, route, moe_parts,
)

BITS = [4, 5, 6, 7, 8]
NODE_COUNTS = [2, 4, 8]
ASYM = {"asym_f6_r5": (6, 5), "asym_f5_r6": (5, 6)}
SCHEMES = ["fwd", "ret", "bidir_ftd", "bidir_dab"]


def parse_args():
    p = argparse.ArgumentParser(description="Bidirectional boundary coding (resumable)")
    p.add_argument("--model", choices=["qwen", "deepseek", "mixtral"])
    p.add_argument("--dataset", choices=["wikitext", "sharegpt", "gsm8k"], default="wikitext")
    p.add_argument("--num_samples", type=int, default=32)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--layer_stride", type=int, default=4)
    p.add_argument("--output_dir", type=str, default="results/codec_2026-09/08_runA_bidirectional")
    p.add_argument("--aggregate", action="store_true", help="CPU post-processing of saved cases")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────
# Shared helpers (also used by layer_alloc.py)
# ──────────────────────────────────────────────────────────────
def load_model(model_key):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = resolve_model_path(MODEL_NAMES[model_key], os.environ["HF_HOME"])
    trust = MODEL_TRUST_REMOTE_CODE[model_key]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=trust)
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype="auto", device_map="auto", attn_implementation="eager",
        local_files_only=True, trust_remote_code=trust)
    model.eval()
    return tok, model


def moe_map(model, model_key):
    layers = [i for i in range(len(model.model.layers))
              if find_moe_module(model, model_key, i) is not None]
    return layers, {i: find_moe_module(model, model_key, i) for i in layers}


def shared_module(moe):
    return getattr(moe, "shared_expert", None) or getattr(moe, "shared_experts", None)


def install_codec(moes, plan):
    """
    plan: {layer: (b_fwd or None, b_ret or None, ret_mode)}; ret_mode "combined" (MoE output
    before the residual add) or "partials" (each routed/shared expert output). Returns handles.
    """
    hs = []
    for li, (bf, br, mode) in plan.items():
        moe = moes[li]
        if bf is not None:
            hs.append(moe.register_forward_pre_hook(
                lambda m, inp, _b=bf: (rot_quant(inp[0], _b),) + inp[1:]))
        if br is None:
            continue
        if mode == "combined":
            def post(m, inp, out, _b=br):
                if isinstance(out, tuple):
                    return (rot_quant(out[0], _b),) + out[1:]
                return rot_quant(out, _b)
            hs.append(moe.register_forward_hook(post))
        else:
            mods = list(moe.experts) + ([shared_module(moe)] if shared_module(moe) is not None else [])
            for ex in mods:
                hs.append(ex.register_forward_hook(lambda m, inp, out, _b=br: rot_quant(out, _b)))
    return hs


def run_loss(model, ids, moes=None, plan=None):
    hs = install_codec(moes, plan) if plan else []
    try:
        with torch.no_grad():
            return model(input_ids=ids, labels=ids, use_cache=False).loss.item()
    finally:
        for h in hs:
            h.remove()


class CaseStore:
    """One JSON file per case; atomic writes so a preempted case leaves no partial file."""
    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def path(self, name):
        return os.path.join(self.root, f"{name}.json")

    def done(self, name):
        return os.path.exists(self.path(name))

    def load(self, name):
        return json.load(open(self.path(name)))

    def save(self, name, obj):
        tmp = self.path(name) + ".tmp"
        with open(tmp, "w") as f:
            json.dump(obj, f)
        os.replace(tmp, self.path(name))


def write_scheme(root, model_key, dataset, scheme, rows, extra=None):
    """orion_emulation-format results.json. rows: dicts with bits, base, comp, saving_pct."""
    out = []
    for r in rows:
        base, comp = np.array(r["base"]), np.array(r["comp"])
        pb, pc = float(np.exp(base.mean())), float(np.exp(comp.mean()))
        out.append({"bits": r["bits"], "important_fraction_mean": 0.0,
                    "ppl_baseline": round(pb, 4), "ppl_compressed": round(pc, 4),
                    "ppl_delta_pct": round((pc - pb) / pb * 100, 4),
                    "bandwidth_reduction_pct": round(r.get("saving_pct", 0.0), 3),
                    "n_samples": len(base),
                    "per_sample_baseline_loss": [round(float(v), 6) for v in base],
                    "per_sample_compressed_loss": [round(float(v), 6) for v in comp]})
    d = os.path.join(root, model_key, dataset, scheme)
    os.makedirs(d, exist_ok=True)
    json.dump({"model": model_key, "dataset": dataset, "scheme": scheme,
               "sweep_param": "bits", "results": out, **(extra or {})},
              open(os.path.join(d, "results.json"), "w"), indent=2)


# ──────────────────────────────────────────────────────────────
# GPU cases
# ──────────────────────────────────────────────────────────────
def scheme_plans(moe_layers):
    plans = {}
    for b in BITS:
        plans[f"fwd_b{b}"] = {li: (b, None, "combined") for li in moe_layers}
        plans[f"ret_b{b}"] = {li: (None, b, "combined") for li in moe_layers}
        plans[f"bidir_ftd_b{b}"] = {li: (b, b, "combined") for li in moe_layers}
        plans[f"bidir_dab_b{b}"] = {li: (b, b, "partials") for li in moe_layers}
    for name, (bf, br) in ASYM.items():
        plans[name] = {li: (bf, br, "combined") for li in moe_layers}
    return plans


def rates_case(model, moes, sampled, data, d, k, device):
    """Per-sample symbol histograms for the three payloads, and destination-node counts."""
    hist = {str(li): {p: {str(b): [] for b in BITS} for p in ("fwd", "ret", "partial")} for li in sampled}
    nodes = {str(li): {str(N): [] for N in NODE_COUNTS} for li in sampled}  # per-sample histogram of R
    ntok = []
    for s in tqdm(data, desc="rates"):
        ids = s["input_ids"].to(device)
        ntok.append(int(ids.shape[1]))
        cur = {li: {"fwd": [], "ret": [], "partial": []} for li in sampled}
        hs = []
        for li in sampled:
            moe = moes[li]

            def pre(m, inp, _li=li, _gw=moe.gate.weight):
                h = inp[0].reshape(-1, d)
                cur[_li]["fwd"].append(h)
                _, topi = route(h, _gw, k)
                for N in NODE_COUNTS:
                    oh = torch.zeros(h.shape[0], N, dtype=torch.bool, device=h.device)
                    oh.scatter_(1, topi % N, True)
                    nodes[str(_li)][str(N)].append(
                        np.bincount(oh.sum(1).cpu().numpy(), minlength=N + 1).tolist())

            def post(m, inp, out, _li=li):
                cur[_li]["ret"].append((out[0] if isinstance(out, tuple) else out).reshape(-1, d))

            hs += [moe.register_forward_pre_hook(pre), moe.register_forward_hook(post)]
            mods = list(moe.experts) + ([shared_module(moe)] if shared_module(moe) is not None else [])
            for ex in mods:
                hs.append(ex.register_forward_hook(
                    lambda m, inp, out, _li=li: cur[_li]["partial"].append(out.reshape(-1, d))))
        try:
            with torch.no_grad():
                model(input_ids=ids, use_cache=False)
                for li in sampled:
                    for p, xs in cur[li].items():
                        X = torch.cat(xs)
                        for b in BITS:
                            q, _, _ = rot_symbols(X, b)
                            hist[str(li)][p][str(b)].append(token_hist(q, b).sum(0).tolist())
        finally:
            for h in hs:
                h.remove()
        del cur
        torch.cuda.empty_cache()
    return {"hist": hist, "node_count_hist": nodes, "ntok": ntok}


def run_cases(args):
    from orion_emulation import load_data
    store = CaseStore(os.path.join(args.output_dir, "cases", args.model, args.dataset))
    tok, model = load_model(args.model)
    device = next(model.parameters()).device
    d = model.config.hidden_size
    moe_layers, moes = moe_map(model, args.model)
    sampled = moe_layers[::args.layer_stride]
    _, k, _, has_shared = moe_parts(model, args.model, moes[sampled[0]])
    data = load_data(tok, args.dataset, args.num_samples, args.max_length)
    meta = {"model": args.model, "dataset": args.dataset, "hidden_dim": d, "top_k": k,
            "shared_expert": has_shared, "moe_layers": moe_layers, "sampled_layers": sampled,
            "n_samples": len(data), "max_length": args.max_length}
    if not store.done("meta"):
        store.save("meta", meta)

    if not store.done("baseline"):
        store.save("baseline", {"loss": [run_loss(model, s["input_ids"].to(device))
                                         for s in tqdm(data, desc="baseline")]})
    if not store.done("rates"):
        store.save("rates", rates_case(model, moes, sampled, data, d, k, device))
    for name, plan in scheme_plans(moe_layers).items():
        if store.done(name):
            print(f"skip {name} (exists)")
            continue
        losses = []
        for s in tqdm(data, desc=name):
            losses.append(run_loss(model, s["input_ids"].to(device), moes, plan))
            torch.cuda.empty_cache()
        store.save(name, {"loss": losses})
        print(f"done {name}")


# ──────────────────────────────────────────────────────────────
# CPU aggregation
# ──────────────────────────────────────────────────────────────
def aggregate(args):
    case_root = os.path.join(args.output_dir, "cases")
    for mdir in sorted(glob.glob(os.path.join(case_root, "*", "*"))):
        store = CaseStore(mdir)
        if not (store.done("meta") and store.done("baseline") and store.done("rates")):
            print(f"incomplete, skipping aggregation: {mdir}")
            continue
        meta, base, rt = store.load("meta"), store.load("baseline")["loss"], store.load("rates")
        m, ds, d = meta["model"], meta["dataset"], meta["hidden_dim"]
        S = meta["n_samples"]
        fold = np.arange(S) % 2

        # static per-layer, per-payload tables, 2-fold cross-fitted
        rates = {}
        for p in ("fwd", "ret", "partial"):
            rates[p] = {}
            for b in BITS:
                means, p99s = [], []
                for li, H in rt["hist"].items():
                    hs = [np.array(x) for x in H[p][str(b)]]
                    tab = {f: table_from(sum(hs[i] for i in range(S) if fold[i] != f)) for f in (0, 1)}
                    r = [cross_entropy_bits(hs[i], tab[fold[i]]) for i in range(S)]
                    means.append(np.mean(r)); p99s.append(np.percentile(r, 99))
                rates[p][b] = {"mean": float(np.mean(means)), "p99": float(np.mean(p99s))}

        # mean distinct destination nodes per token
        R = {}
        for N in NODE_COUNTS:
            vals = []
            for li, byN in rt["node_count_hist"].items():
                c = np.sum(np.array(byN[str(N)]), axis=0)
                vals.append((c * np.arange(len(c))).sum() / c.sum())
            R[N] = float(np.mean(vals))

        tb = lambda r: d * r / 8 + 4                     # bytes per token per copy
        bf16 = 2 * d

        def traffic(rf, rr):
            """Per token per layer: bytes and saving for FtD and DaB(N). rf/rr None = BF16."""
            f = bf16 if rf is None else tb(rf)
            r = bf16 if rr is None else tb(rr)
            out = {"FtD": {"bytes": f + r, "bf16_bytes": 2 * bf16, "saving": 1 - (f + r) / (2 * bf16)}}
            for N in NODE_COUNTS:
                out[f"DaB_N{N}"] = {"bytes": R[N] * (f + r), "bf16_bytes": R[N] * 2 * bf16,
                                    "saving": 1 - (f + r) / (2 * bf16)}
            return out

        def rate(p, b, mode):
            return float(b) if mode == "fixed" else rates[p][b]["mean" if mode == "ec" else "p99"]

        sav = {}
        for b in BITS:
            for mode in ("fixed", "ec", "ec_p99"):
                sav[f"fwd_b{b}/{mode}"] = traffic(rate("fwd", b, mode), None)
                sav[f"ret_b{b}/{mode}"] = traffic(None, rate("ret", b, mode))
                sav[f"bidir_ftd_b{b}/{mode}"] = traffic(rate("fwd", b, mode), rate("ret", b, mode))
                sav[f"bidir_dab_b{b}/{mode}"] = traffic(rate("fwd", b, mode), rate("partial", b, mode))
        for name, (bf, br) in ASYM.items():
            for mode in ("fixed", "ec", "ec_p99"):
                sav[f"{name}/{mode}"] = traffic(rate("fwd", bf, mode), rate("ret", br, mode))

        # orion_emulation-format results for bootstrap_compare.py
        sym_root = os.path.join(args.output_dir, "sym")
        rows = {}
        for s_ in SCHEMES:
            for b in BITS:
                name = f"{s_}_b{b}"
                if store.done(name):
                    key = "DaB_N4" if s_ == "bidir_dab" else "FtD"
                    rows.setdefault(s_, []).append({"bits": b, "base": base,
                                                   "comp": store.load(name)["loss"],
                                                   "saving_pct": sav[f"{name}/fixed"][key]["saving"] * 100})
        for name in ASYM:
            if store.done(name):
                rows[name] = [{"bits": 5.5, "base": base, "comp": store.load(name)["loss"],
                               "saving_pct": sav[f"{name}/fixed"]["FtD"]["saving"] * 100}]
        rows["none"] = [{"bits": b, "base": base, "comp": base} for b in BITS + [5.5]]
        for name, rr in rows.items():
            write_scheme(sym_root, m, ds, name, sorted(rr, key=lambda r: r["bits"]),
                         extra={"saving_note": "bandwidth_reduction_pct: fixed-rate total boundary "
                                               "saving, both directions; FtD (DaB_N4 for bidir_dab)"})
        out = os.path.join(args.output_dir, m, ds)
        os.makedirs(out, exist_ok=True)
        json.dump({"meta": meta, "replication_mean": R, "rates_bits_per_value": rates,
                   "traffic": sav,
                   "bandwidth_model": "FtD: 1 copy each way; DaB: R copies each way (one summed "
                                      "return per peer rank); codec bytes = d*r/8 + 4 per copy"},
                  open(os.path.join(out, "rates.json"), "w"), indent=2)
        print(f"aggregated {m}/{ds}: R(N=4)={R[4]:.2f}; cases "
              f"{sum(store.done(n) for n in scheme_plans(meta['moe_layers']))}/"
              f"{len(scheme_plans(meta['moe_layers']))}")


if __name__ == "__main__":
    a = parse_args()
    if a.aggregate:
        aggregate(a)
    else:
        if a.model is None:
            raise SystemExit("--model is required unless --aggregate")
        run_cases(a)
