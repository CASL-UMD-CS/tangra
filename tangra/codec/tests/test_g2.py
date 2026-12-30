# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
import sys, torch, triton
sys.path.insert(0, "profiling")
import g_kernels as K

torch.manual_seed(0)
dev = "cuda"
h128, h16 = K.hmats("cuda:0")
Hfull = K.sylvester(2048, dev) * K.INV_SQRT_D          # normalized, symmetric
bits, layout = 6, "split"
N = 2048


def sym_cmp(P, S, u_ref, s_ref, B):
    u = K.ref_unpack(P.view(B, -1), bits, layout)
    return (u != u_ref).float().mean().item(), ((S - s_ref).abs() / s_ref).max().item()


for B in (8, 64, 256):
    X = (torch.randn(B, 2048, device=dev)).to(torch.bfloat16)
    W = (torch.randn(2048, N, device=dev) / 45).to(torch.bfloat16)
    Y = X @ W                                               # cuBLAS, bf16 out
    u_ref, s_ref = K.ref_encode(Y, bits)                    # reference: codec of the bf16 GEMM output
    Y32 = X.float() @ W.float()
    u32, s32 = K.ref_encode(Y32, bits)                      # codec of the unrounded fp32 GEMM output
    base = (u_ref != u32).float().mean().item()
    # G2a
    for SK in (1, 4):
        Z = torch.zeros(B, N, device=dev)
        buf, P, S = K.alloc_wire(B, bits)
        K.gemm_kernel[(triton.cdiv(B, 16), N // 128, SK)](X, W, None, Z, None, None, h128, B, N, 2048, BM=16, BN=128, BK=64,
                                                          SPLIT_K=SK, EPI=1, OUT32=1, A_PACKED=0, BITS=bits, LAYOUT=1)
        K.outer_enc_kernel[(triton.cdiv(B, 4),)](Z, h16, P, S, B, BITS=bits, LAYOUT=1, BM=4, num_warps=8)
        f_ref, _ = sym_cmp(P, S, u_ref, s_ref, B); f32, se = sym_cmp(P, S, u32, s32, B)
        print(f"B={B} G2a SK={SK}: flips vs bf16-ref {f_ref:.2e} (bf16-ref vs fp32-ref {base:.2e}); vs fp32-ref {f32:.2e}, scale err {se:.1e}")
    # G2b
    for SK in (1, 8):
        Z = torch.zeros(B, N, device=dev)
        buf, P, S = K.alloc_wire(B, bits)
        K.rowres_kernel[(triton.cdiv(B, 16), SK)](X, W, None, Z, P, S, h128, K.hsigns(dev), B, 2048, BMR=16, BK=32, SPLIT_K=SK,
                                                  CODEC=1, BITS=bits, LAYOUT=1, num_warps=8)
        if SK > 1:
            K.encode(Z, bits, layout, out=(buf, P, S), rotate=False)
        f_ref, _ = sym_cmp(P, S, u_ref, s_ref, B); f32, se = sym_cmp(P, S, u32, s32, B)
        print(f"B={B} G2b SK={SK}: flips vs bf16-ref {f_ref:.2e}; vs fp32-ref {f32:.2e}, scale err {se:.1e}")
    # G2b retiling without codec
    C = torch.empty(B, N, device=dev, dtype=torch.bfloat16)
    K.rowres_kernel[(triton.cdiv(B, 16), 1)](X, W, C, None, None, None, h128, K.hsigns(dev), B, 2048, BMR=16, BK=32, SPLIT_K=1,
                                             CODEC=0, BITS=bits, LAYOUT=1, num_warps=8)
    print(f"B={B} rowres GEMM (no codec) max err vs cuBLAS {(C.float() - Y.float()).abs().max().item():.2e}")
    # prologue: expert up/gate GEMM (N=2816) on the packed payload, H folded into W
    Wup = (torch.randn(2048, 2816, device=dev) / 45).to(torch.bfloat16)
    Wf = (Hfull @ Wup.float()).to(torch.bfloat16)
    buf, P, S = K.encode(X, bits, layout)
    xhat = K.ref_decode(K.ref_unpack(P.view(B, -1), bits, layout), S, bits)
    Cref = xhat.float() @ Wup.float()
    Cf = torch.empty(B, 2816, device=dev, dtype=torch.bfloat16)
    K.gemm_kernel[(triton.cdiv(B, 16), triton.cdiv(2816, 128), 1)](None, Wf, Cf, None, P, S, h128, B, 2816, 2048, BM=16, BN=128,
                                                                   BK=64, SPLIT_K=1, EPI=0, OUT32=0, A_PACKED=1, BITS=bits, LAYOUT=1)
    Cu = (xhat @ Wup).float()                                # unfused: decode then cuBLAS
    rel = lambda a: ((a - Cref).norm() / Cref.norm()).item()
    print(f"B={B} prologue (H folded into W): rel err vs fp32 ref {rel(Cf.float()):.2e}; unfused decode+cuBLAS {rel(Cu):.2e}")

# G2c
B = 64
Hs = torch.randn(B, 2048, device=dev).to(torch.bfloat16)
Aa = (torch.randn(B, 2048, device=dev) * 0.3).to(torch.bfloat16)
G = (1 + 0.1 * torch.randn(2048, device=dev)).to(torch.bfloat16)
eps = 1e-6


def ref_add_norm(h, a):
    r = h + a
    rf = r.float()
    xn = (rf * torch.rsqrt(rf.pow(2).mean(-1, keepdim=True) + eps)).to(torch.bfloat16)
    return r, G * xn


r_ref, x_ref = ref_add_norm(Hs, Aa)
R = torch.empty_like(Hs); X = torch.empty_like(Hs)
K.add_rmsnorm_kernel[(B // 4,)](Hs, Aa, G, R, X, None, None, h128, h16, B, eps, ENC=0, DEC_A=0, BITS=bits, LAYOUT=1, BM=4, num_warps=8)
print(f"add_rmsnorm baseline: r exact {torch.equal(R, r_ref)}, x max err {(X.float() - x_ref.float()).abs().max().item():.2e}")
buf, P, S = K.alloc_wire(B, bits)
K.add_rmsnorm_kernel[(B // 4,)](Hs, Aa, G, R, None, P, S, h128, h16, B, eps, ENC=1, DEC_A=0, BITS=bits, LAYOUT=1, BM=4, num_warps=8)
u_ref, s_ref = K.ref_encode(x_ref, bits)
print("add_rmsnorm + encode: symbol flips %.2e scale err %.1e" % sym_cmp(P, S, u_ref, s_ref, B))
# return decode into the next add+norm
yb = (torch.randn(B, 2048, device=dev) * 0.3).to(torch.bfloat16)
bufy, Py, Sy = K.encode(yb, bits, layout)
yhat = K.ref_decode(K.ref_unpack(Py.view(B, -1), bits, layout), Sy, bits)
r2_ref, x2_ref = ref_add_norm(Hs, yhat)
K.add_rmsnorm_kernel[(B // 4,)](Hs, None, G, R, X, Py, Sy, h128, h16, B, eps, ENC=0, DEC_A=1, BITS=bits, LAYOUT=1, BM=4, num_warps=8)
print(f"decode + add_rmsnorm: r max err {(R.float() - r2_ref.float()).abs().max().item():.2e}, x max err {(X.float() - x2_ref.float()).abs().max().item():.2e}")
# combine + encode
TOPK = 4
E = (torch.randn(B, TOPK, 2048, device=dev) * 0.3).to(torch.bfloat16)
Wt = torch.softmax(torch.randn(B, TOPK, device=dev), -1)
Sh = (torch.randn(B, 2048, device=dev) * 0.3).to(torch.bfloat16)
y_ref = ((Wt[:, :, None] * E.float()).sum(1) + Sh.float()).to(torch.bfloat16)
Yc = torch.empty_like(Sh)
K.combine_kernel[(B // 4,)](E, Wt, Sh, Yc, None, None, h128, h16, B, TOPK=TOPK, ENC=0, BITS=bits, LAYOUT=1, BM=4, num_warps=8)
print(f"combine baseline max err {(Yc.float() - y_ref.float()).abs().max().item():.2e}")
K.combine_kernel[(B // 4,)](E, Wt, Sh, None, P, S, h128, h16, B, TOPK=TOPK, ENC=1, BITS=bits, LAYOUT=1, BM=4, num_warps=8)
u_ref, s_ref = K.ref_encode(Yc, bits)
print("combine + encode: symbol flips %.2e scale err %.1e" % sym_cmp(P, S, u_ref, s_ref, B))
print("G2 TESTS DONE")
