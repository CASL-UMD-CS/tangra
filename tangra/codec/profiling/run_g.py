# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
"""
Run G benchmarks (G0-G4) for the AFD boundary codec kernels. G5 (net saving) is computed by run_g_report.py;
G6 (DaB per-message cost) is g6_transport.py.

Timing: every measurement is reported two ways
    graph : triton do_bench_cudagraph — the sequence captured in a CUDA graph and replayed (warm L2, no
            CPU launch jitter; what a graph-captured decode step sees)
    cold  : triton do_bench — L2 flushed before every repetition (pessimistic)
Correctness is checked before every timed configuration (symbols vs the PyTorch reference codec).

Usage (one GPU): python profiling/run_g.py --stages g0 g1 g2 g3 g4
"""

import os
import sys
import json
import time
import argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import triton
from triton.testing import do_bench, do_bench_cudagraph
import g_kernels as K

OUT = "results/codec_2026-09/14_runG_codec_kernels"
BATCHES = [8, 16, 32, 64, 128, 256]
PREFILL = [2048, 8192]
BITS = 6
DEV = "cuda:0"


def gpu():
    return torch.cuda.get_device_name(0)


def tb(fn, graph=True, cold=True):
    out = {}
    if graph:
        out["graph_us"] = do_bench_cudagraph(fn, rep=100) * 1e3
    if cold:
        out["cold_us"] = do_bench(fn, warmup=25, rep=100) * 1e3
    return out


def quick(fn):
    return do_bench_cudagraph(fn, rep=20) * 1e3


def acts(B, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(B, 2048, device=DEV, generator=g) * 0.5
    x[:, [7, 300, 1500]] *= 40
    return x.to(torch.bfloat16)


def check_syms(P, S, x, bits, layout, B, fp32_ref=None):
    u_ref, s_ref = K.ref_encode(x if fp32_ref is None else fp32_ref, bits)
    u = K.ref_unpack(P.view(B, -1), bits, layout)
    return float((u != u_ref).float().mean()), float(((S - s_ref).abs() / s_ref).max())


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    obj["gpu"] = gpu()
    json.dump(obj, open(os.path.join(OUT, f"{name}.json"), "w"), indent=1)
    print(f"wrote {OUT}/{name}.json")


# ──────────────────────────────────────────────────────────────
def g0():
    res = {"note": "achieved HBM bandwidth from a 1 GiB device copy (read + write); pass = moving the BF16 payload once"}
    n = 1 << 30
    a = torch.empty(n, dtype=torch.uint8, device=DEV); b = torch.empty_like(a)
    t = do_bench(lambda: b.copy_(a), warmup=10, rep=200) * 1e-3
    bw = 2 * n / t
    res["hbm_GBps"] = bw / 1e9

    @triton.jit
    def _empty(X):
        pass
    x = torch.empty(1, device=DEV)
    res["empty_kernel_graph_us"] = do_bench_cudagraph(lambda: _empty[(1,)](x), rep=200) * 1e3
    res["empty_kernel_eager_us"] = do_bench(lambda: _empty[(1,)](x), warmup=25, rep=200, fast_flush=False) * 1e3
    small = torch.empty(64 * 1024, dtype=torch.uint8, device=DEV); small2 = torch.empty_like(small)
    res["copy_64KB_graph_us"] = do_bench_cudagraph(lambda: small2.copy_(small), rep=200) * 1e3
    tr = json.load(open("results/codec_2026-09/13_runF_decode_regime/transfer_bench.json"))["transports"]
    rows = {}
    for B in BATCHES + PREFILL:
        by = B * 2048 * 2
        rows[B] = {"payload_bytes_bf16": by, "one_pass_us": by / bw * 1e6, "two_pass_us": 2 * by / bw * 1e6}
        for trn in ("copy", "nccl"):
            f = tr[trn]["fit"]
            w = f["alpha_us"] + by / (f["beta_GBps"] * 1e3)
            rows[B][f"wire_bf16_{trn}_us"] = w
            rows[B][f"two_pass_frac_of_wire_{trn}"] = rows[B]["two_pass_us"] / w
            rows[B][f"launch_floor_frac_of_wire_{trn}"] = 2 * res["empty_kernel_graph_us"] / w
    res["per_batch"] = rows
    save("g0_roofline", res)
    return res


# ──────────────────────────────────────────────────────────────
def g1():
    res = {"bits": BITS, "per_batch": {}}
    for B in BATCHES + PREFILL:
        x = acts(B)
        r = {}
        # correctness first
        for layout in ("split", "bitplane"):
            buf, P, S = K.encode(x, BITS, layout)
            flips, serr = check_syms(P, S, x, BITS, layout, B)
            y = K.decode(P, S, BITS, B, layout)
            yref = K.ref_decode(K.ref_unpack(P.view(B, -1), BITS, layout), S, BITS)
            assert flips < 1e-3 and serr < 1e-4, (layout, flips, serr)
            r[f"check_triton_{layout}"] = {"symbol_flips": flips, "scale_rel_err": serr,
                                           "decode_max_abs_err": float((y.float() - yref.float()).abs().max())}
        bf, Pf, Sf = K.encode_fht32(x, BITS)
        r["check_fht32"] = {"symbol_flips": check_syms(Pf, Sf, x, BITS, "split", B)[0]}
        bf, Pf, Sf = K.encode_fht(x, BITS)
        r["check_fht_bf16"] = {"symbol_flips": check_syms(Pf, Sf, x, BITS, "split", B)[0]}
        # timing
        wires = {l: K.alloc_wire(B, BITS) for l in ("split", "bitplane")}
        yout = torch.empty(B, 2048, device=DEV, dtype=torch.bfloat16)
        best = {}
        for layout in ("split", "bitplane"):
            for BM in (1, 2, 4, 8):
                te = quick(lambda: K.encode(x, BITS, layout, BM, out=wires[layout]))
                td = quick(lambda: K.decode(wires[layout][1], wires[layout][2], BITS, B, layout, BM, out=yout))
                if layout not in best or te + td < best[layout][1] + best[layout][2]:
                    best[layout] = (BM, te, td)
        for layout, (BM, _, _) in best.items():
            w = wires[layout]
            r[f"triton_fused_{layout}"] = {"BM": BM, "encode": tb(lambda: K.encode(x, BITS, layout, BM, out=w)),
                                           "decode": tb(lambda: K.decode(w[1], w[2], BITS, B, layout, BM, out=yout))}
        w = wires["split"]
        K.encode(x, BITS, "split", out=w)
        r["fht_bf16_plus_triton"] = {"encode": tb(lambda: K.encode_fht(x, BITS, out=w)),
                                     "decode": tb(lambda: K.decode_fht(w[1], w[2], BITS, B))}
        r["fht_fp32_plus_triton"] = {"encode": tb(lambda: K.encode_fht32(x, BITS, out=w)),
                                     "decode": tb(lambda: K.decode_fht32(w[1], w[2], BITS, B))}
        words, s = K.torch_encode(x, BITS)
        r["pytorch_unfused"] = {"encode": tb(lambda: K.torch_encode(x, BITS)),
                                "decode": tb(lambda: K.torch_decode(words, s, BITS)),
                                "label": "measures PyTorch dispatch of the orion_emulation-style op sequence, not the algorithm"}
        res["per_batch"][B] = r
        print(B, {k: (v.get("encode", {}).get("graph_us"), v.get("decode", {}).get("graph_us")) for k, v in r.items() if "encode" in v}, flush=True)
    save("g1_standalone", res)
    return res


# ──────────────────────────────────────────────────────────────
def _gemm_cfgs(M):
    if M <= 256:
        return [(bm, bn, bk, sk) for bm in (16, 32, 64) if bm <= max(16, M) for bn in (64, 128) for bk in (64, 128)
                for sk in (1, 2, 4, 8, 16)]
    return [(bm, bn, bk, 1) for bm in (64, 128) for bn in (128, 256) for bk in (32, 64)]


def g2():
    h128, h16 = K.hmats(DEV)
    hs = K.hsigns(DEV)                      # created outside any CUDA-graph capture
    res = {"bits": BITS, "layout": "split", "oproj": {}, "expert_prologue": {}, "rowkernels": {}}
    Hfull = K.sylvester(2048, DEV) * K.INV_SQRT_D
    for B in BATCHES + PREFILL:
        X = acts(B, 1)
        W = (torch.randn(2048, 2048, device=DEV) / 45).to(torch.bfloat16)
        Y = torch.empty(B, 2048, device=DEV, dtype=torch.bfloat16)
        Z = torch.zeros(B, 2048, device=DEV)
        wire = K.alloc_wire(B, BITS)
        buf, P, S = wire
        fp32_ref = X.float() @ W.float()
        r = {}
        # GEMM alone
        r["cublas_gemm"] = tb(lambda: torch.mm(X, W, out=Y))
        best = None
        for (bm, bn, bk, sk) in _gemm_cfgs(B):
            grid = (triton.cdiv(B, bm), triton.cdiv(2048, bn), sk)
            if sk == 1:
                f = lambda grid=grid, bm=bm, bn=bn, bk=bk: K.gemm_kernel[grid](X, W, Y, None, None, None, h128, B, 2048, 2048, BM=bm, BN=bn,
                                                                               BK=bk, SPLIT_K=1, EPI=0, OUT32=0, A_PACKED=0, BITS=BITS, LAYOUT=1)
            else:   # split-K needs fp32 accumulation + a cast; count both
                f = lambda grid=grid, bm=bm, bn=bn, bk=bk, sk=sk: (Z.zero_(), K.gemm_kernel[grid](X, W, None, Z, None, None, h128, B, 2048, 2048,
                                                                   BM=bm, BN=bn, BK=bk, SPLIT_K=sk, EPI=0, OUT32=1, A_PACKED=0, BITS=BITS, LAYOUT=1), Y.copy_(Z))
            try:
                t = quick(f)
            except Exception:
                continue
            if best is None or t < best[0]:
                best = (t, (bm, bn, bk, sk), f)
        r["triton_gemm"] = {"cfg": best[1], **tb(best[2])}
        # conventional: cuBLAS + standalone fused codec
        BMc = 4 if B <= 256 else 4
        r["cublas_plus_g1"] = tb(lambda: (torch.mm(X, W, out=Y), K.encode(Y, BITS, "split", BMc, out=wire)))
        # G2a: split Hadamard (inner 128 in the GEMM epilogue, outer 16 + quant + pack in one pass)
        best = None
        for (bm, bn, bk, sk) in [c for c in _gemm_cfgs(B) if c[1] == 128] + ([] if B <= 256 else [(64, 128, 64, 1), (128, 128, 64, 1)]):
            grid = (triton.cdiv(B, bm), 2048 // 128, sk)

            def f(bm=bm, bk=bk, sk=sk, grid=grid):
                if sk > 1:
                    Z.zero_()
                K.gemm_kernel[grid](X, W, None, Z, None, None, h128, B, 2048, 2048, BM=bm, BN=128, BK=bk, SPLIT_K=sk,
                                    EPI=1, OUT32=1, A_PACKED=0, BITS=BITS, LAYOUT=1)
                K.outer_enc_kernel[(triton.cdiv(B, 4),)](Z, h16, P, S, B, BITS=BITS, LAYOUT=1, BM=4, num_warps=8)
            try:
                t = quick(f)
            except Exception:
                continue
            if best is None or t < best[0]:
                best = (t, (bm, 128, bk, sk), f)
        best[2]()
        flips, serr = check_syms(P, S, None, BITS, "split", B, fp32_ref)
        assert flips < 1e-3, ("G2a", flips)
        r["g2a_split_hadamard"] = {"cfg": best[1], "symbol_flips_vs_fp32_ref": flips, **tb(best[2])}
        # G2b: row-resident
        best, best_plain = None, None
        for sk in (1, 2, 4, 8, 16, 32, 64):
            for bk in (32, 64):
                if 2048 // sk < bk:
                    continue
                grid = (triton.cdiv(B, 16), sk)

                def f(sk=sk, bk=bk, grid=grid):
                    if sk > 1:
                        Z.zero_()
                    K.rowres_kernel[grid](X, W, None, Z, P, S, h128, hs, B, 2048, BMR=16, BK=bk, SPLIT_K=sk, CODEC=1,
                                          BITS=BITS, LAYOUT=1, num_warps=8)
                    if sk > 1:
                        K.enc_kernel[(triton.cdiv(B, 4),)](Z, h128, h16, P, S, B, BITS=BITS, LAYOUT=1, BM=4, ROTATE=0, num_warps=8)

                def fp(sk=sk, bk=bk, grid=grid):
                    if sk > 1:
                        Z.zero_()
                        K.rowres_kernel[grid](X, W, None, Z, None, None, h128, hs, B, 2048, BMR=16, BK=bk, SPLIT_K=sk, CODEC=0,
                                              BITS=BITS, LAYOUT=1, num_warps=8)
                        Y.copy_(Z)
                    else:
                        K.rowres_kernel[grid](X, W, Y, None, None, None, h128, hs, B, 2048, BMR=16, BK=bk, SPLIT_K=1, CODEC=0,
                                              BITS=BITS, LAYOUT=1, num_warps=8)
                try:
                    t = quick(f); tp = quick(fp)
                except Exception as e:
                    print("rowres fail", sk, bk, str(e)[:120]); continue
                if best is None or t < best[0]:
                    best = (t, (16, bk, sk), f)
                if best_plain is None or tp < best_plain[0]:
                    best_plain = (tp, (16, bk, sk), fp)
            if B > 256 and sk >= 4:
                break
        best[2]()
        flips, serr = check_syms(P, S, None, BITS, "split", B, fp32_ref)
        assert flips < 1e-3, ("G2b", flips)
        r["g2b_row_resident"] = {"cfg_BMR_BK_SPLITK": best[1], "symbol_flips_vs_fp32_ref": flips, **tb(best[2])}
        r["g2b_retiling_gemm_only"] = {"cfg_BMR_BK_SPLITK": best_plain[1], **tb(best_plain[2])}
        res["oproj"][B] = r
        print("oproj", B, {k: round(v.get("graph_us", 0), 1) for k, v in r.items()}, flush=True)

        # expert up/gate GEMM with the forward decode in its prologue (H folded into W)
        Wup = (torch.randn(2048, 2816, device=DEV) / 45).to(torch.bfloat16)
        Wf = (Hfull @ Wup.float()).to(torch.bfloat16)
        K.encode(X, BITS, "split", out=wire)
        Cu = torch.empty(B, 2816, device=DEV, dtype=torch.bfloat16)
        xhat = torch.empty(B, 2048, device=DEV, dtype=torch.bfloat16)
        e = {"cublas_gemm_on_bf16": tb(lambda: torch.mm(X, Wup, out=Cu)),
             "g1_decode_plus_cublas": tb(lambda: (K.decode(P, S, BITS, B, "split", 4, out=xhat), torch.mm(xhat, Wup, out=Cu)))}
        Z2 = torch.zeros(B, 2816, device=DEV)
        best = None
        for (bm, bn, bk, sk) in _gemm_cfgs(B):
            if bk < 32:
                continue
            grid = (triton.cdiv(B, bm), triton.cdiv(2816, bn), sk)
            if sk == 1:
                f = lambda grid=grid, bm=bm, bn=bn, bk=bk: K.gemm_kernel[grid](None, Wf, Cu, None, P, S, h128, B, 2816, 2048, BM=bm, BN=bn, BK=bk,
                                                                               SPLIT_K=1, EPI=0, OUT32=0, A_PACKED=1, BITS=BITS, LAYOUT=1)
            else:
                f = lambda grid=grid, bm=bm, bn=bn, bk=bk, sk=sk: (Z2.zero_(), K.gemm_kernel[grid](None, Wf, None, Z2, P, S, h128, B, 2816, 2048, BM=bm, BN=bn,
                                                                                                  BK=bk, SPLIT_K=sk, EPI=0, OUT32=1, A_PACKED=1, BITS=BITS, LAYOUT=1), Cu.copy_(Z2))
            try:
                t = quick(f)
            except Exception:
                continue
            if best is None or t < best[0]:
                best = (t, (bm, bn, bk, sk), f)
        best[2]()
        xh = K.ref_decode(K.ref_unpack(P.view(B, -1), BITS, "split"), S, BITS)
        cref = xh.float() @ Wup.float()
        e["fused_prologue_H_folded"] = {"cfg": best[1], "rel_err_vs_fp32_ref": float((Cu.float() - cref).norm() / cref.norm()), **tb(best[2])}
        res["expert_prologue"][B] = e
        print("expert", B, {k: round(v.get("graph_us", 0), 1) for k, v in e.items()}, flush=True)

        # G2c: codec inside the row kernels that already exist
        Hs, Aa = acts(B, 2), (acts(B, 3).float() * 0.01).to(torch.bfloat16)
        G = (1 + 0.1 * torch.randn(2048, device=DEV)).to(torch.bfloat16)
        R = torch.empty_like(Hs); Xn = torch.empty_like(Hs)
        g = lambda **kw: (triton.cdiv(B, kw.pop("BM")),)
        rk = {}
        for BM in (1, 2, 4, 8):
            grid = (triton.cdiv(B, BM),)
            base = lambda grid=grid, BM=BM: K.add_rmsnorm_kernel[grid](Hs, Aa, G, R, Xn, None, None, h128, h16, B, 1e-6, ENC=0, DEC_A=0,
                                                                     BITS=BITS, LAYOUT=1, BM=BM, num_warps=8)
            enc = lambda grid=grid, BM=BM: K.add_rmsnorm_kernel[grid](Hs, Aa, G, R, None, P, S, h128, h16, B, 1e-6, ENC=1, DEC_A=0,
                                                                    BITS=BITS, LAYOUT=1, BM=BM, num_warps=8)
            dec = lambda grid=grid, BM=BM: K.add_rmsnorm_kernel[grid](Hs, None, G, R, Xn, P, S, h128, h16, B, 1e-6, ENC=0, DEC_A=1,
                                                                    BITS=BITS, LAYOUT=1, BM=BM, num_warps=8)
            for nm, f in (("add_rmsnorm", base), ("add_rmsnorm_encode", enc), ("decode_add_rmsnorm", dec)):
                t = quick(f)
                if nm not in rk or t < rk[nm][0]:
                    rk[nm] = (t, BM, f)
        for TOPK in (4, 6):
            E = (torch.randn(B, TOPK, 2048, device=DEV) * 0.3).to(torch.bfloat16)
            Wt = torch.softmax(torch.randn(B, TOPK, device=DEV), -1)
            Sh = (torch.randn(B, 2048, device=DEV) * 0.3).to(torch.bfloat16)
            Yc = torch.empty_like(Sh)
            for BM in (1, 2, 4, 8):
                grid = (triton.cdiv(B, BM),)
                cb = lambda grid=grid, BM=BM, E=E, Wt=Wt, Sh=Sh, TOPK=TOPK: K.combine_kernel[grid](E, Wt, Sh, Yc, None, None, h128, h16, B, TOPK=TOPK, ENC=0,
                                                                                               BITS=BITS, LAYOUT=1, BM=BM, num_warps=8)
                ce = lambda grid=grid, BM=BM, E=E, Wt=Wt, Sh=Sh, TOPK=TOPK: K.combine_kernel[grid](E, Wt, Sh, None, P, S, h128, h16, B, TOPK=TOPK, ENC=1,
                                                                                               BITS=BITS, LAYOUT=1, BM=BM, num_warps=8)
                for nm, f in ((f"combine_top{TOPK}", cb), (f"combine_top{TOPK}_encode", ce)):
                    t = quick(f)
                    if nm not in rk or t < rk[nm][0]:
                        rk[nm] = (t, BM, f)
        # correctness of the fused variants at this B
        rk["add_rmsnorm_encode"][2]()
        rr, xr = R.clone(), None
        rf = (Hs + Aa).float()
        x_ref = G * (rf * torch.rsqrt(rf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
        flips = check_syms(P, S, x_ref, BITS, "split", B)[0]
        assert flips < 1e-3, ("add_rmsnorm_encode", flips)
        out = {nm: {"BM": BM, **tb(f)} for nm, (t, BM, f) in rk.items()}
        out["add_rmsnorm_encode"]["symbol_flips_vs_ref"] = flips
        g1enc = min((quick(lambda BM=BM: K.encode(Xn, BITS, "split", BM, out=wire)), BM) for BM in (1, 2, 4, 8))
        g1dec = min((quick(lambda BM=BM: K.decode(P, S, BITS, B, "split", BM, out=Xn)), BM) for BM in (1, 2, 4, 8))
        out["standalone_g1_encode_graph_us"] = g1enc[0]
        out["standalone_g1_decode_graph_us"] = g1dec[0]
        res["rowkernels"][B] = out
        print("rowk", B, {k: round(v["graph_us"], 1) if isinstance(v, dict) else round(v, 1) for k, v in out.items()}, flush=True)
    save("g2_fusion", res)
    return res


# ──────────────────────────────────────────────────────────────
def real_symbols(model, direction, bits, B, seed=0, layer_idx=2):
    """Tokens with the exact per-token symbol counts captured in Run F (random order within a token)."""
    z = np.load(f"results/codec_2026-09/13_runF_decode_regime/capture/{model}_wikitext.npz")
    li = int(z["sampled"][layer_idx])
    H = z[f"L{li}_{direction}_h{bits}"]
    par = z["seq"] % 2
    rng = np.random.default_rng(seed)
    test = np.where(par == 0)[0]
    rows = rng.choice(test, B, replace=len(test) < B)
    sym = np.concatenate([rng.permutation(np.repeat(np.arange(1 << bits), H[r])) for r in rows]).astype(np.uint8)
    return sym, H[par == 1].sum(0), li        # symbols from even sequences, table from odd ones


def g3():
    res = {"bits": BITS, "rates": {}, "rans_timing": {}, "nvcomp": {}}
    # rate vs stream length, both models, both directions (held-out table)
    for model in ("qwen", "deepseek"):
        for d in ("fwd", "ret"):
            sym, hist, li = real_symbols(model, d, BITS, 1024)
            tabs = K.rans_tables(hist, BITS)
            su = torch.as_tensor(sym, device=DEV)
            ent = -(np.bincount(sym, minlength=64) / sym.size * np.log2(np.maximum(np.bincount(sym, minlength=64), 1) / sym.size)).sum()
            rr = {"layer": li, "empirical_entropy_bits": float(ent), "table_cross_entropy_bits": tabs["bits_per_sym_ideal"]}
            for S in (32, 64, 128, 256, 512, 1024, 2048):
                enc, start, ovf = K.rans_encode(su, tabs, S, slot=S + 2)
                assert torch.equal(K.rans_decode(enc, start, tabs, S, S + 2, su.numel()), su), "rANS not lossless"
                lens = (S + 2 - start.long()).float()
                rr[S] = {"mean_bits": float(lens.mean() * 16 / S), "p99_slot_bits": float(torch.quantile(lens, 0.99) * 16 / S),
                         "p999_slot_bits": float(torch.quantile(lens, 0.999) * 16 / S)}
            res["rates"][f"{model}_{d}"] = rr
            print(model, d, {S: round(v["p99_slot_bits"], 3) for S, v in rr.items() if isinstance(S, int)}, flush=True)
    # timing: rANS encode/decode alone, and the full entropy path (codec->u8, rANS) vs fixed packing
    h128, h16 = K.hmats(DEV)
    for B in BATCHES + [2048]:
        sym, hist, _ = real_symbols("qwen", "ret", BITS, B)
        tabs = K.rans_tables(hist, BITS)
        su = torch.as_tensor(sym, device=DEV)
        x = acts(B)
        U = torch.empty(B * 2048, dtype=torch.uint8, device=DEV)
        Ssc = torch.empty(B, device=DEV)
        y = torch.empty(B, 2048, device=DEV, dtype=torch.bfloat16)
        r = {}
        for S in (64, 256, 2048):
            slot = int(res["rates"]["qwen_ret"][S]["p99_slot_bits"] * S / 16) + 1
            best = None
            for NS in (32, 64, 128, 256):
                n = su.numel() // S
                enc = torch.zeros(n * (S + 2), dtype=torch.int16, device=DEV)
                start = torch.empty(n, dtype=torch.int32, device=DEV); ovf = torch.empty_like(start)
                fe = lambda NS=NS, n=n, enc=enc, start=start, ovf=ovf: K.rans_enc_kernel[(triton.cdiv(n, NS),)](
                    su, tabs["freq"], tabs["cum"], enc, start, ovf, n, S=S, SLOT=S + 2, NS=NS)
                fe()
                out = torch.empty_like(su)
                fd = lambda NS=NS, n=n, enc=enc, start=start, out=out: K.rans_dec_kernel[(triton.cdiv(n, NS),)](
                    enc, start, tabs["freq"], tabs["cum"], tabs["slot2sym"], out, n, S=S, SLOT=S + 2, NS=NS)
                fd()
                assert torch.equal(out, su)
                te, td = quick(fe), quick(fd)
                if best is None or te + td < best[1] + best[2]:
                    best = (NS, te, td, fe, fd)
            NS, _, _, fe, fd = best
            r[f"rans_S{S}"] = {"NS": NS, "encode": tb(fe), "decode": tb(fd),
                               "p99_slot_bits": res["rates"]["qwen_ret"][S]["p99_slot_bits"]}
        # the codec kernels that feed / consume the coder (one byte per symbol)
        r["codec_to_u8_encode"] = tb(lambda: K.enc_sym_kernel[(triton.cdiv(B, 4),)](x, h128, h16, U, Ssc, B, BITS=BITS, BM=4, num_warps=8))
        r["u8_to_codec_decode"] = tb(lambda: K.dec_sym_kernel[(triton.cdiv(B, 4),)](U, Ssc, h128, h16, y, B, BITS=BITS, BM=4, num_warps=8))
        res["rans_timing"][B] = r
        print("rans", B, {k: (round(v["encode"]["graph_us"], 1), round(v["decode"]["graph_us"], 1)) if "encode" in v else round(v["graph_us"], 1)
                          for k, v in r.items()}, flush=True)
    # nvCOMP ANS on three byte layouts
    try:
        import nvidia.nvcomp as nvc
        for B in (8, 64, 256, 4096):
            sym, hist, _ = real_symbols("qwen", "ret", BITS, B)
            u = torch.as_tensor(sym, device=DEV).view(B, 2048)
            layouts = {"u8_per_symbol": u.reshape(-1).contiguous()}
            for lay in ("split", "bitplane"):
                layouts[lay] = K.ref_pack(u.long(), BITS, lay).contiguous().view(torch.uint8).reshape(-1)
            rb = {}
            for lay, t in layouts.items():
                for chunk in (4096, 16384, 65536):
                    try:
                        codec = nvc.Codec(algorithm="ANS", uncomp_chunk_size=chunk)
                        arr = nvc.as_array(t)
                        comp = codec.encode(arr)
                        torch.cuda.synchronize()
                        nbytes = comp.buffer_size if hasattr(comp, "buffer_size") else comp.size
                        dec = codec.decode(comp)
                        back = torch.as_tensor(dec, device=DEV) if not isinstance(dec, torch.Tensor) else dec
                        ok = bool(torch.equal(back.view(torch.uint8).reshape(-1)[: t.numel()], t))
                        ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                        n_it = 20
                        ev[0].record()
                        for _ in range(n_it):
                            comp = codec.encode(arr)
                        ev[1].record(); torch.cuda.synchronize()
                        ev[2].record()
                        for _ in range(n_it):
                            dec = codec.decode(comp)
                        ev[3].record(); torch.cuda.synchronize()
                        rb[f"{lay}_chunk{chunk}"] = {"lossless": ok, "compressed_bytes": int(nbytes),
                                                     "bits_per_symbol": nbytes * 8 / (B * 2048),
                                                     "encode_us_incl_host": ev[0].elapsed_time(ev[1]) / n_it * 1e3,
                                                     "decode_us_incl_host": ev[2].elapsed_time(ev[3]) / n_it * 1e3}
                    except Exception as e:
                        rb[f"{lay}_chunk{chunk}"] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
            res["nvcomp"][B] = rb
            print("nvcomp", B, {k: (round(v.get("bits_per_symbol", -1), 3), round(v.get("encode_us_incl_host", -1), 1),
                                    round(v.get("decode_us_incl_host", -1), 1)) for k, v in rb.items()}, flush=True)
    except ImportError as e:
        res["nvcomp"] = {"error": str(e)}
    save("g3_entropy", res)
    return res


# ──────────────────────────────────────────────────────────────
def g4():
    res = {"per_bits": {}}
    for bits in (5, 6, 7):
        rb = {}
        for B in BATCHES + [2048]:
            u = torch.randint(0, 1 << bits, (B, 2048), device=DEV, dtype=torch.int64)
            u8 = u.to(torch.uint8)
            back = torch.empty_like(u8)
            x = acts(B)
            rr = {}
            for lay in ("bitplane", "split"):
                buf, P, S = K.alloc_wire(B, bits)
                best = None
                for BM in (1, 2, 4, 8):
                    fp = lambda BM=BM: K.pack_only_kernel[(triton.cdiv(B, BM),)](u8, P, B, BITS=bits, LAYOUT=K.LAYOUTS[lay], BM=BM, num_warps=4)
                    fu = lambda BM=BM: K.unpack_only_kernel[(triton.cdiv(B, BM),)](P, back, B, BITS=bits, LAYOUT=K.LAYOUTS[lay], BM=BM, num_warps=4)
                    fp(); fu()
                    assert torch.equal(back, u8) and torch.equal(P.view(B, -1), K.ref_pack(u, bits, lay)), lay
                    tp, tu = quick(fp), quick(fu)
                    if best is None or tp + tu < best[1] + best[2]:
                        best = (BM, tp, tu, fp, fu)
                BM, _, _, fp, fu = best
                # the layout's cost inside the fused codec kernels
                w = K.alloc_wire(B, bits)
                yo = torch.empty(B, 2048, device=DEV, dtype=torch.bfloat16)
                rr[lay] = {"BM": BM, "pack": tb(fp), "unpack": tb(fu),
                           "fused_encode_graph_us": quick(lambda: K.encode(x, bits, lay, 4, out=w)),
                           "fused_decode_graph_us": quick(lambda: K.decode(w[1], w[2], bits, B, lay, 4, out=yo))}
            rb[B] = rr
            print("g4", bits, B, {l: (round(v["pack"]["graph_us"], 2), round(v["unpack"]["graph_us"], 2),
                                      round(v["fused_encode_graph_us"], 2), round(v["fused_decode_graph_us"], 2)) for l, v in rr.items()}, flush=True)
        res["per_bits"][bits] = rb
    save("g4_packing", res)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=["g0", "g1", "g2", "g3", "g4"])
    a = ap.parse_args()
    torch.cuda.set_device(0)
    print("GPU:", gpu(), flush=True)
    side = torch.cuda.Stream()                 # CUDA-graph capture is not allowed on the default stream
    with torch.cuda.stream(side):
        for st in a.stages:
            t0 = time.time()
            globals()[st]()
            torch.cuda.synchronize()
            print(f"{st} done in {time.time() - t0:.0f}s", flush=True)
