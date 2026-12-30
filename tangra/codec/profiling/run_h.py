# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
"""
Run H: the perplexity cost of two Run G approximations. Quality only, no timing.

H1  rotation accumulation. Bidirectional codec at b=6 (forward MoE input and return MoE output) through the
    actual Run G kernels:
      h1_fp32 : in-kernel Triton rotation (fp32-accurate; matches the fp32 reference to <1e-4 symbol flips)
      h1_bf16 : fast-hadamard-transform in bf16 (rotated tensor rounded to bf16) + Triton quant/pack
    Per-layer symbol-flip rate between the two, on the same inputs, recorded during the h1_fp32 pass.

H2  weight folding for the forward decode. The expert node receives v = q * scale (rotated domain). Instead of
    applying the inverse rotation x_hat = H v at runtime, fold H into every linear that reads x_hat:
    W' = W H (router gate, shared-expert gate, gate_proj / up_proj of every routed and shared expert).
      h2_runtime   : x_hat = bf16(H v), stock bf16 linears              (runtime inverse rotation)
      h2_fold_bf16 : v in fp32, W' rounded to bf16                       (the deployable fold)
      h2_fold_fp32 : v in fp32, W' kept in fp32                          (folding without the rounding)
    All three use the same explicit MoE loop (so summation order is identical); the return path is the same
    torch fp32-rotation codec in all three. W' is computed per layer on the fly (fast-hadamard-transform, fp32).

Samples: the 96 held-out evaluation samples (indices 32..127) of wikitext / gsm8k / sharegpt, max length 512.
Per-sample losses retained; resumable (one JSON per condition).

Usage:
    python profiling/run_h.py --model qwen --dataset wikitext
    python profiling/run_h.py --sanity --model qwen          (no-quantization equivalence checks)
    python profiling/run_h.py --report
"""

import os
import sys
import json
import types
import argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
import numpy as np

OUT = "results/codec_2026-09/15_runH_accuracy_costs"
BITS = 6
CONDS = ["clean", "h1_fp32", "h1_bf16", "h2_runtime", "h2_fold_bf16", "h2_fold_fp32"]
COMPARISONS = [("h1_bf16", "h1_fp32"), ("h2_fold_bf16", "h2_runtime"), ("h2_fold_fp32", "h2_runtime"),
               ("h2_fold_bf16", "h2_fold_fp32"), ("h2_runtime", "h1_fp32")] + [(c, "clean") for c in CONDS[1:]]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["qwen", "deepseek"])
    p.add_argument("--dataset", choices=["wikitext", "gsm8k", "sharegpt"])
    p.add_argument("--offset", type=int, default=32)
    p.add_argument("--num_eval", type=int, default=96)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--sanity", action="store_true")
    p.add_argument("--report", action="store_true")
    p.add_argument("--n_boot", type=int, default=5000)
    return p.parse_args()


# ──────────────────────────────────────────────────────────────
# helpers (GPU)
# ──────────────────────────────────────────────────────────────
def had_rows(W):
    """Rows of W (..., 2048) times the normalized Hadamard, fp32 (W H = rowwise fwht since H is symmetric)."""
    from fast_hadamard_transform import hadamard_transform
    return hadamard_transform(W.float().contiguous(), scale=2048 ** -0.5)


def codec_hooks(moes, kind, flips=None):
    """Bidirectional b=6 codec via the Run G kernels. kind: 'fp32' (in-kernel Triton) or 'bf16' (FHT bf16)."""
    import torch
    import g_kernels as K

    def rt(t, li, direction):
        shp = t.shape
        x = t.reshape(-1, shp[-1]).contiguous()
        B = x.shape[0]
        if kind == "fp32":
            buf, P, S = K.encode(x, BITS, "split", BM=2)
            y = K.decode(P, S, BITS, B, "split", BM=2)
            if flips is not None:
                _, Pb, Sb = K.encode_fht(x, BITS, "split", BM=2)
                ua = K.ref_unpack(P.view(B, -1), BITS, "split")
                ub = K.ref_unpack(Pb.view(B, -1), BITS, "split")
                f = flips.setdefault(f"{li}/{direction}", [0, 0])
                f[0] += int((ua != ub).sum()); f[1] += ua.numel()
        else:
            buf, P, S = K.encode_fht(x, BITS, "split", BM=2)
            y = K.decode_fht(P, S, BITS, B, "split", BM=2)
        return y.view(shp).to(t.dtype)

    hs = []
    for li, m in moes.items():
        hs.append(m.register_forward_pre_hook(lambda mod, inp, _li=li: (rt(inp[0], _li, "fwd"),) + inp[1:]))

        def post(mod, inp, out, _li=li):
            if isinstance(out, tuple):
                return (rt(out[0], _li, "ret"),) + out[1:]
            return rt(out, _li, "ret")
        hs.append(m.register_forward_hook(post))
    return hs


def make_moe_forward(model_key, mode, quant=True):
    """
    Explicit MoE forward for Qwen1.5-MoE / DeepSeek-MoE with the forward codec at the boundary.
    mode: 'runtime' | 'fold_bf16' | 'fold_fp32' | 'stock_loop' (no forward codec; the loop itself, for sanity)
    quant=False: skip quantization (v = H x exactly) for the equivalence checks.
    """
    import torch
    import torch.nn.functional as F
    from codec_feasibility import rot_symbols, rot_quant

    def forward(self, hidden_states):
        shape = hidden_states.shape
        x = hidden_states.view(-1, shape[-1])
        T, d = x.shape
        dt = x.dtype
        if model_key == "qwen":
            gate_w, shared, sgate_w, experts, k = self.gate.weight, self.shared_expert, self.shared_expert_gate.weight, self.experts, self.top_k
        else:
            gate_w, shared, sgate_w, experts, k = self.gate.weight, self.shared_experts, None, self.experts, self.gate.top_k

        if mode == "stock_loop":
            xin, v = x, None
        else:
            if quant:
                q, scale, _ = rot_symbols(x, BITS)
                v = q * scale                                         # rotated domain, fp32, exact
            else:
                v = had_rows(x)                                       # H x, fp32
            xin = had_rows(v).to(dt) if mode == "runtime" else None   # runtime inverse rotation -> bf16

        fold = mode.startswith("fold")
        store_bf16 = mode == "fold_bf16"

        def folded(W):
            Wf = had_rows(W)
            return Wf.to(torch.bfloat16).float() if store_bf16 else Wf

        def lin(inp_rows, W, Wf=None):
            """First linear on the dispatched tensor: stock bf16 on x_hat, or fp32 v @ W'^T -> bf16."""
            if not fold:
                return F.linear(inp_rows, W)
            return F.linear(inp_rows, Wf if Wf is not None else folded(W)).to(dt)

        src = v if fold else xin
        # router
        logits = lin(src, gate_w)
        if model_key == "qwen":
            w = F.softmax(logits, dim=1, dtype=torch.float)
            w, sel = torch.topk(w, k, dim=-1)
            if self.norm_topk_prob:
                w /= w.sum(dim=-1, keepdim=True)
            w = w.to(dt)
        else:
            scores = logits.softmax(dim=-1)
            w, sel = torch.topk(scores, k=k, dim=-1, sorted=False)
            if k > 1 and self.gate.norm_topk_prob:
                w = w / (w.sum(dim=-1, keepdim=True) + 1e-20)
        # routed experts (fold all gate/up weights of the layer at once)
        if fold:
            G = had_rows(torch.stack([e.gate_proj.weight for e in experts]))
            U = had_rows(torch.stack([e.up_proj.weight for e in experts]))
            if store_bf16:
                G, U = G.to(torch.bfloat16).float(), U.to(torch.bfloat16).float()
        out = torch.zeros(T, d, dtype=dt, device=x.device)
        for e, ex in enumerate(experts):
            tok, slot = torch.where(sel == e)
            if tok.numel() == 0:
                continue
            h = src[tok]
            g = lin(h, ex.gate_proj.weight, G[e] if fold else None)
            u = lin(h, ex.up_proj.weight, U[e] if fold else None)
            y = ex.down_proj(ex.act_fn(g) * u)
            out.index_add_(0, tok, y * w[tok, slot, None].to(dt))
        # shared expert(s)
        sg = lin(src, shared.gate_proj.weight)
        su = lin(src, shared.up_proj.weight)
        sy = shared.down_proj(shared.act_fn(sg) * su)
        if sgate_w is not None:
            sy = torch.sigmoid(lin(src, sgate_w)) * sy
        out = out + sy
        if mode != "stock_loop" and quant:
            out = rot_quant(out, BITS)                                # return path: same fp32-rotation codec
        out = out.view(shape)
        return (out, logits) if model_key == "qwen" else out
    return forward


def fold_error(moes, model_key):
    """Relative error of bf16(W') vs fp32 W' per MoE layer (all folded matrices of the layer pooled)."""
    import torch
    res = {}
    for li, m in moes.items():
        mats = [m.gate.weight, m.shared_expert.gate_proj.weight if model_key == "qwen" else m.shared_experts.gate_proj.weight,
                m.shared_expert.up_proj.weight if model_key == "qwen" else m.shared_experts.up_proj.weight]
        if model_key == "qwen":
            mats.append(m.shared_expert_gate.weight)
        num = den = 0.0
        mx = 0.0
        for W in mats + [e.gate_proj.weight for e in m.experts] + [e.up_proj.weight for e in m.experts]:
            Wf = had_rows(W)
            err = Wf.to(torch.bfloat16).float() - Wf
            num += float(err.pow(2).sum()); den += float(Wf.pow(2).sum())
            mx = max(mx, float((err.norm(dim=1) / Wf.norm(dim=1).clamp_min(1e-30)).max()))
        res[li] = {"rel_fro": (num / den) ** 0.5, "max_row_rel": mx}
    return res


# ──────────────────────────────────────────────────────────────
def run(args):
    import torch
    from tqdm import tqdm
    from bidir_codec import load_model, moe_map, CaseStore
    from run_e1 import load_eval
    store = CaseStore(os.path.join(OUT, "cases", args.model, args.dataset))
    tok, model = load_model(args.model)
    dev = next(model.parameters()).device
    moe_layers, moes = moe_map(model, args.model)
    data = load_eval(tok, args.model, args.dataset, args.num_eval, args.offset, args.max_length)
    assert len(data) == args.num_eval
    if not os.path.exists(os.path.join(OUT, f"fold_error_{args.model}.json")):
        with torch.no_grad():
            fe = fold_error(moes, args.model)
        json.dump(fe, open(os.path.join(OUT, f"fold_error_{args.model}.json"), "w"), indent=1)

    def losses(desc):
        out = []
        with torch.no_grad():
            for s in tqdm(data, desc=f"{args.model}/{args.dataset}/{desc}"):
                ids = s["input_ids"].to(dev)
                out.append(model(input_ids=ids, labels=ids, use_cache=False).loss.item())
        return out

    for cond in CONDS:
        if store.done(cond):
            continue
        extra = {}
        if cond == "clean":
            l = losses(cond)
        elif cond.startswith("h1"):
            flips = {} if cond == "h1_fp32" else None
            hs = codec_hooks(moes, cond.split("_")[1], flips)
            try:
                l = losses(cond)
            finally:
                for h in hs:
                    h.remove()
            if flips is not None:
                extra["flip_rate_h1"] = {k: v[0] / v[1] for k, v in flips.items()}
        else:
            mode = cond[3:]
            for li in moe_layers:
                moes[li].forward = types.MethodType(make_moe_forward(args.model, mode), moes[li])
            try:
                l = losses(cond)
            finally:
                for li in moe_layers:
                    del moes[li].forward
        store.save(cond, {"loss": l, **extra})
    print("done", args.model, args.dataset)


def sanity(args):
    """No quantization: stock forward vs explicit loop vs runtime-rotation loop vs folded fp32 / bf16 loops."""
    import torch
    from bidir_codec import load_model, moe_map
    from run_e1 import load_eval
    tok, model = load_model(args.model)
    dev = next(model.parameters()).device
    moe_layers, moes = moe_map(model, args.model)
    data = load_eval(tok, args.model, "wikitext", 4, args.offset, args.max_length)
    res = {}
    for mode in ("stock", "stock_loop", "runtime", "fold_fp32", "fold_bf16"):
        if mode != "stock":
            for li in moe_layers:
                moes[li].forward = types.MethodType(make_moe_forward(args.model, mode, quant=False), moes[li])
        with torch.no_grad():
            res[mode] = [model(input_ids=s["input_ids"].to(dev), labels=s["input_ids"].to(dev), use_cache=False).loss.item() for s in data]
        if mode != "stock":
            for li in moe_layers:
                del moes[li].forward
    base = np.array(res["stock"])
    out = {m: {"loss": v, "max_abs_dloss_vs_stock": float(np.abs(np.array(v) - base).max())} for m, v in res.items()}
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, f"sanity_{args.model}.json"), "w"), indent=1)
    print(json.dumps({m: v["max_abs_dloss_vs_stock"] for m, v in out.items()}, indent=1))


# ──────────────────────────────────────────────────────────────
def paired(a, b, rng, n_boot):
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    idx = rng.integers(0, n, (n_boot, n))
    dl = (a[idx] - b[idx]).mean(1)
    dp = (np.exp(a[idx].mean(1)) - np.exp(b[idx].mean(1))) / np.exp(b[idx].mean(1)) * 100
    return {"dloss_mean": float((a - b).mean()), "dloss_ci95": [float(np.percentile(dl, 2.5)), float(np.percentile(dl, 97.5))],
            "dppl_pct": float((np.exp(a.mean()) - np.exp(b.mean())) / np.exp(b.mean()) * 100),
            "dppl_ci95": [float(np.percentile(dp, 2.5)), float(np.percentile(dp, 97.5))], "n": n}


def report(args):
    from bidir_codec import CaseStore
    rng = np.random.default_rng(0)
    out, lines = {"cells": {}, "pooled": {}}, []
    cells = {}
    for m in ("qwen", "deepseek"):
        for ds in ("wikitext", "gsm8k", "sharegpt"):
            st = CaseStore(os.path.join(OUT, "cases", m, ds))
            if all(st.done(c) for c in CONDS):
                cells[(m, ds)] = {c: st.load(c) for c in CONDS}
    lines.append("paired bootstrap over samples (5000 resamples); dPPL% of A relative to B; * = 95% CI excludes 0")
    for (m, ds), C in cells.items():
        r = {f"{a}-{b}": paired(C[a]["loss"], C[b]["loss"], rng, args.n_boot) for a, b in COMPARISONS}
        out["cells"][f"{m}/{ds}"] = r
        lines.append(f"\n{m}/{ds}:")
        for k, v in r.items():
            sig = "*" if v["dloss_ci95"][0] > 0 or v["dloss_ci95"][1] < 0 else " "
            lines.append(f"  {k:28s} dPPL {v['dppl_pct']:+7.3f}% [{v['dppl_ci95'][0]:+.3f}, {v['dppl_ci95'][1]:+.3f}]{sig}  "
                         f"dloss {v['dloss_mean']:+.5f} [{v['dloss_ci95'][0]:+.5f}, {v['dloss_ci95'][1]:+.5f}]")
        fl = C["h1_fp32"].get("flip_rate_h1", {})
        if fl:
            fw = {k.split("/")[0]: v for k, v in fl.items() if k.endswith("fwd")}
            rt_ = {k.split("/")[0]: v for k, v in fl.items() if k.endswith("ret")}
            lines.append(f"  H1 symbol flips (bf16 vs fp32 rotation): fwd mean {100 * np.mean(list(fw.values())):.2f}% "
                         f"(max {100 * max(fw.values()):.2f}% at L{max(fw, key=fw.get)}), ret mean {100 * np.mean(list(rt_.values())):.2f}% "
                         f"(max {100 * max(rt_.values()):.2f}% at L{max(rt_, key=rt_.get)})")
    for scope, keys in (("qwen", [k for k in cells if k[0] == "qwen"]), ("deepseek", [k for k in cells if k[0] == "deepseek"]),
                        ("all", list(cells))):
        if not keys:
            continue
        r = {}
        for a, b in COMPARISONS:
            A = np.concatenate([cells[k][a]["loss"] for k in keys]); B = np.concatenate([cells[k][b]["loss"] for k in keys])
            r[f"{a}-{b}"] = paired(A, B, rng, args.n_boot)
        out["pooled"][scope] = r
        lines.append(f"\npooled {scope} ({len(keys)} cells, {len(keys) * 96} samples):")
        for k, v in r.items():
            sig = "*" if v["dloss_ci95"][0] > 0 or v["dloss_ci95"][1] < 0 else " "
            lines.append(f"  {k:28s} dloss {v['dloss_mean']:+.5f} [{v['dloss_ci95'][0]:+.5f}, {v['dloss_ci95'][1]:+.5f}]{sig}")
    for m in ("qwen", "deepseek"):
        p = os.path.join(OUT, f"fold_error_{m}.json")
        if os.path.exists(p):
            fe = json.load(open(p))
            rel = {k: v["rel_fro"] for k, v in fe.items()}
            out.setdefault("fold_error", {})[m] = fe
            lines.append(f"\nH2 W' bf16 rounding, {m}: relative Frobenius error per layer {min(rel.values()):.2e} .. {max(rel.values()):.2e} "
                         f"(mean {np.mean(list(rel.values())):.2e}); worst row {max(v['max_row_rel'] for v in fe.values()):.2e}")
        p = os.path.join(OUT, f"sanity_{m}.json")
        if os.path.exists(p):
            sa = json.load(open(p))
            out.setdefault("sanity", {})[m] = sa
            lines.append(f"sanity {m} (no quantization, 4 samples, max |dloss| vs stock): " +
                         ", ".join(f"{k} {v['max_abs_dloss_vs_stock']:.1e}" for k, v in sa.items()))
    text = "\n".join(lines) + "\n"
    print(text)
    open(os.path.join(OUT, "report.txt"), "w").write(text)
    raw = {f"{m}/{ds}": {c: C[c] for c in CONDS} for (m, ds), C in cells.items()}
    json.dump({"experiment": "runH_accuracy_costs", "bits": BITS, "samples": "indices 32..127, max_length 512",
               "conditions": CONDS, "summary": out, "per_sample": raw}, open(os.path.join(OUT, "combined.json"), "w"), indent=1)


if __name__ == "__main__":
    a = parse_args()
    if a.report:
        report(a)
    elif a.sanity:
        sanity(a)
    else:
        run(a)
