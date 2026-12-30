# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
import sys, torch
sys.path.insert(0, "profiling")
import g_kernels as K
from codec_feasibility import rot_symbols, rot_quant

torch.manual_seed(0)
dev = "cuda"
# activations with a few large channels, like real MoE inputs
x = torch.randn(256, 2048, device=dev) * 0.5
x[:, [7, 300, 1500]] *= 40
x = x.to(torch.bfloat16)

for bits in (4, 5, 6, 7, 8):
    # reference semantics vs the repo's own codec
    u, s = K.ref_encode(x, bits)
    q, sc, _ = rot_symbols(x, bits)
    assert torch.equal(u, (q + 2 ** (bits - 1)).long()), "ref_encode != rot_symbols"
    assert torch.allclose(K.ref_decode(u, s, bits).float(), rot_quant(x, bits).float(), atol=1e-2)
    for layout in ("bitplane", "split"):
        w = K.ref_pack(u, bits, layout)
        assert torch.equal(K.ref_unpack(w, bits, layout), u), "torch pack/unpack not inverse"
        buf, P, S = K.encode(x, bits, layout)
        Pt = P.view(256, -1)
        ut = K.ref_unpack(Pt, bits, layout)
        flips = (ut != u).float().mean().item()
        maxd = (ut - u).abs().max().item()
        serr = ((S - s).abs() / s).max().item()
        y = K.decode(P, S, bits, 256, layout)
        yref = K.ref_decode(u, s, bits)
        yself = K.ref_decode(ut, S, bits)            # decode of the kernel's own symbols, via torch
        e_dec = (y.float() - yself.float()).abs().max().item()
        e_tot = (y.float() - yref.float()).abs().max().item()
        qerr = (yref.float() - x.float()).abs().max().item()
        # fht path
        bf, Pf, Sf = K.encode_fht(x, bits, layout)
        uf = K.ref_unpack(Pf.view(256, -1), bits, layout)
        yf = K.decode_fht(Pf, Sf, bits, 256, layout)
        print(f"b={bits} {layout:8s} triton: symbol flips {flips:.2e} (max |du| {maxd}), scale rel err {serr:.1e}, "
              f"decode err vs torch-decode-of-same-symbols {e_dec:.2e}, end-to-end vs ref {e_tot:.2e} (codec's own max err {qerr:.2f}) | "
              f"fht: flips {(uf != u).float().mean().item():.2e}, end-to-end {(yf.float() - yref.float()).abs().max().item():.2e}")
print("ALL CORE TESTS PASSED")
