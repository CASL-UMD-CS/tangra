# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
"""
Run G kernels: the AFD boundary codec (Hadamard rotation -> per-token absmax INT-b -> pack) in Triton.

Codec semantics are exactly those of Runs A-F (codec_feasibility.rot_symbols / rot_quant):
    r = fwht(x.float())                       normalized Sylvester Hadamard, d = 2048
    scale = max|r| / (2^(b-1) - 1)            per token, fp32
    q = rint(r / scale).clamp(-2^(b-1), 2^(b-1) - 1),   u = q + 2^(b-1) in [0, 2^b)
    decode: x_hat = fwht(q * scale) -> bf16
Wire format per transfer: one int32 buffer = [B * 64*b packed words | B fp32 scales].

In-kernel Hadamard: H_2048 = H_16 (x) H_128 (Sylvester ordering); a row viewed as a 16x128 matrix X maps to
H_16 X H_128. Inner stage = (rows*16, 128) @ H_128, outer stage = kron(I_rows, H_16) @ (.), both on tensor
cores in bf16: exact when the input is bf16 or small integers, otherwise an fp32 value is split into two bf16
halves (~16-bit precision).

Hidden size: the G1 codec path (enc_kernel, dec_kernel, add_rmsnorm_kernel and their helpers) takes a constexpr
DM (default 2048, the value every Run G kernel was built for). DM = 4096: H_4096 = H_32 (x) H_128, a row is a 32x128
matrix, the outer stage is kron(I_4, H_32); words per token = DM/32 * b. Supported: DM in {2048, 4096}, BM * DM/128
<= 128. The other kernels (G2a/G2b GEMMs, combine, rANS, G4) remain 2048-only.

Packing layouts (both DM/32*b int32 words per token, identical size; 64*b at 2048):
    bitplane : b planes; plane k word w holds bit k of symbols 32w..32w+31
    split    : b decomposed into power-of-two fields {4,2,1} (5=4+1, 6=4+2, 7=4+2+1, 4, 8);
               each field packed densely and word-aligned, so unpack is shifts and masks only
"""

import math
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

D = 2048
INV_SQRT_D = 1.0 / math.sqrt(D)
LAYOUTS = {"bitplane": 0, "split": 1}


def sylvester(n, device="cuda"):
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h.to(device)


_H = {}


def hmats(device="cuda", d=D):
    """(H_128 in bf16, kron(I_{128/NB}, H_NB) in bf16), NB = d/128 (16 at 2048). Entries are +-1/0, exact in bf16."""
    nb = _nb(d)
    if (device, nb) not in _H:
        h128 = sylvester(128, device).to(torch.bfloat16).contiguous()
        hbd = torch.kron(torch.eye(128 // nb, device=device), sylvester(nb, device)).to(torch.bfloat16).contiguous()
        _H[(device, nb)] = (h128, hbd)
    return _H[(device, nb)]


def _nb(d):
    if d not in (2048, 4096):
        raise ValueError(f"g_kernels: hidden size {d} not supported (2048 or 4096)")
    return d // 128


def hsigns(device="cuda"):
    """fp32 H_16, used as per-chunk sign rows by the row-resident GEMM."""
    return sylvester(16, device).contiguous()


def words_per_token(bits, d=D):
    return d // 32 * bits


# ──────────────────────────────────────────────────────────────
# Triton building blocks
# ──────────────────────────────────────────────────────────────
@triton.jit
def _dot_split(a, b):
    """fp32 a @ bf16 b on tensor cores with ~16-bit precision: a = hi + lo, both bf16."""
    hi = a.to(tl.bfloat16)
    lo = (a - hi.to(tl.float32)).to(tl.bfloat16)
    return tl.dot(hi, b) + tl.dot(lo, b)


@triton.jit
def _dot_split_left(a, b):
    """bf16 a @ fp32 b, same split on the right operand."""
    hi = b.to(tl.bfloat16)
    lo = (b - hi.to(tl.float32)).to(tl.bfloat16)
    return tl.dot(a, hi) + tl.dot(a, lo)


@triton.jit
def _had(x, H128, HBD, BM: tl.constexpr, EXACT_IN: tl.constexpr = 0, DM: tl.constexpr = 2048):
    """
    Normalized 2048-point Hadamard of rows x (BM, 2048). Row r viewed as a 16x128 matrix X_r:
    H_2048 x_r = vec(H_16 X_r H_128). Inner stage: (BM*16,128) @ H_128; outer stage: kron(I_BM, H_16) @ (.)
    — both tensor-core dots, no permutes. EXACT_IN=1: x is exactly representable in bf16 (a bf16 payload or
    small integers), so the inner stage is a single exact bf16 dot.
    DM = 4096: same with NB = 32 row blocks (H_32 (x) H_128); HBD is then kron(I_4, H_32).
    """
    NB: tl.constexpr = DM // 128
    i128 = tl.arange(0, 128)
    h128 = tl.load(H128 + i128[:, None] * 128 + i128[None, :])
    ib = tl.arange(0, BM * NB)
    hbd = tl.load(HBD + ib[:, None] * 128 + ib[None, :])
    x2 = tl.reshape(x, (BM * NB, 128))
    if EXACT_IN:
        t = tl.dot(x2.to(tl.bfloat16), h128)
    else:
        t = _dot_split(x2.to(tl.float32), h128)
    y = _dot_split_left(hbd, t)
    if DM == 2048:
        return tl.reshape(y, (BM, DM)) * 0.02209708691207961     # 1/sqrt(2048)
    else:
        return tl.reshape(y, (BM, DM)) * 0.015625                # 1/sqrt(4096)


@triton.jit
def _had_outer(x, HBD, BM: tl.constexpr):
    """Outer 16-point stage only (inner 128-point stage already applied), normalized."""
    ib = tl.arange(0, BM * 16)
    hbd = tl.load(HBD + ib[:, None] * 128 + ib[None, :])
    y = _dot_split_left(hbd, tl.reshape(x, (BM * 16, 128)))
    return tl.reshape(y, (BM, 2048)) * 0.02209708691207961


@triton.jit
def _quant(r, BITS: tl.constexpr):
    """r fp32 (BM, 2048) -> (u int32 in [0, 2^b), scale fp32 (BM,))."""
    maxv: tl.constexpr = (1 << (BITS - 1)) - 1
    scale = tl.maximum(tl.max(tl.abs(r), axis=1), 1e-10) / maxv
    q = libdevice.rint(r / scale[:, None])
    q = tl.minimum(tl.maximum(q, -maxv - 1.0), maxv * 1.0)
    return q.to(tl.int32) + (maxv + 1), scale


@triton.jit
def _pack_field(v, P, rows, rmask, WPT: tl.constexpr, OFF: tl.constexpr, W: tl.constexpr, BM: tl.constexpr, NSYM: tl.constexpr):
    """Pack W-bit values v (BM, NSYM) densely into int32 words at word offset OFF of each token row."""
    PER: tl.constexpr = 32 // W
    NW: tl.constexpr = NSYM // PER
    v3 = tl.reshape(v, (BM, NW, PER))
    sh = tl.arange(0, PER) * W
    w = tl.sum(v3 << sh[None, None, :], axis=2)
    cols = tl.arange(0, NW)
    tl.store(P + rows[:, None] * WPT + OFF + cols[None, :], w, mask=rmask[:, None])


@triton.jit
def _unpack_field(P, rows, rmask, WPT: tl.constexpr, OFF: tl.constexpr, W: tl.constexpr, BM: tl.constexpr, NSYM: tl.constexpr):
    PER: tl.constexpr = 32 // W
    NW: tl.constexpr = NSYM // PER
    cols = tl.arange(0, NW)
    w = tl.load(P + rows[:, None] * WPT + OFF + cols[None, :], mask=rmask[:, None], other=0)
    sh = tl.arange(0, PER) * W
    v = (w[:, :, None] >> sh[None, None, :]) & ((1 << W) - 1)
    return tl.reshape(v, (BM, NSYM))


@triton.jit
def _pack(u, P, rows, rmask, BITS: tl.constexpr, LAYOUT: tl.constexpr, BM: tl.constexpr, DM: tl.constexpr = 2048):
    W1: tl.constexpr = DM // 32                       # words of one 1-bit plane (64 at 2048)
    WPT: tl.constexpr = W1 * BITS
    if LAYOUT == 0:                                   # bitplane
        for k in tl.static_range(BITS):
            _pack_field((u >> k) & 1, P, rows, rmask, WPT, W1 * k, 1, BM, DM)
    else:                                             # split {4,2,1}
        if BITS == 8:
            _pack_field(u, P, rows, rmask, WPT, 0, 8, BM, DM)
        elif BITS == 4:
            _pack_field(u, P, rows, rmask, WPT, 0, 4, BM, DM)
        elif BITS == 5:
            _pack_field(u >> 1, P, rows, rmask, WPT, 0, 4, BM, DM)
            _pack_field(u & 1, P, rows, rmask, WPT, 4 * W1, 1, BM, DM)
        elif BITS == 6:
            _pack_field(u >> 2, P, rows, rmask, WPT, 0, 4, BM, DM)
            _pack_field(u & 3, P, rows, rmask, WPT, 4 * W1, 2, BM, DM)
        else:                                         # 7
            _pack_field(u >> 3, P, rows, rmask, WPT, 0, 4, BM, DM)
            _pack_field((u >> 1) & 3, P, rows, rmask, WPT, 4 * W1, 2, BM, DM)
            _pack_field(u & 1, P, rows, rmask, WPT, 6 * W1, 1, BM, DM)


@triton.jit
def _unpack(P, rows, rmask, BITS: tl.constexpr, LAYOUT: tl.constexpr, BM: tl.constexpr, DM: tl.constexpr = 2048):
    W1: tl.constexpr = DM // 32
    WPT: tl.constexpr = W1 * BITS
    if LAYOUT == 0:
        u = _unpack_field(P, rows, rmask, WPT, 0, 1, BM, DM)
        for k in tl.static_range(1, BITS):
            u = u | (_unpack_field(P, rows, rmask, WPT, W1 * k, 1, BM, DM) << k)
    else:
        if BITS == 8:
            u = _unpack_field(P, rows, rmask, WPT, 0, 8, BM, DM)
        elif BITS == 4:
            u = _unpack_field(P, rows, rmask, WPT, 0, 4, BM, DM)
        elif BITS == 5:
            u = (_unpack_field(P, rows, rmask, WPT, 0, 4, BM, DM) << 1) | _unpack_field(P, rows, rmask, WPT, 4 * W1, 1, BM, DM)
        elif BITS == 6:
            u = (_unpack_field(P, rows, rmask, WPT, 0, 4, BM, DM) << 2) | _unpack_field(P, rows, rmask, WPT, 4 * W1, 2, BM, DM)
        else:
            u = ((_unpack_field(P, rows, rmask, WPT, 0, 4, BM, DM) << 3)
                 | (_unpack_field(P, rows, rmask, WPT, 4 * W1, 2, BM, DM) << 1)
                 | _unpack_field(P, rows, rmask, WPT, 6 * W1, 1, BM, DM))
    return u


@triton.jit
def _pack_bf16(v, P, rows, rmask, BM: tl.constexpr, DM: tl.constexpr):
    """BITS=16 (rotated BF16, no quantization): v fp32 (BM, DM) -> bf16, two per int32 word (element 2k low half,
    2k+1 high half), DM/2 words per token -- the same words_per_token(16, DM) as the formula for quantized widths."""
    b = v.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    lo, hi = tl.split(tl.reshape(b, (BM, DM // 2, 2)))
    cols = tl.arange(0, DM // 2)
    tl.store(P + rows[:, None] * (DM // 2) + cols[None, :], lo | (hi << 16), mask=rmask[:, None])


@triton.jit
def _unpack_bf16(P, rows, rmask, BM: tl.constexpr, DM: tl.constexpr):
    """Inverse of _pack_bf16 -> bf16 (BM, DM)."""
    cols = tl.arange(0, DM // 2)
    w = tl.load(P + rows[:, None] * (DM // 2) + cols[None, :], mask=rmask[:, None], other=0)
    lo = (w & 0xFFFF).to(tl.int16)
    hi = ((w >> 16) & 0xFFFF).to(tl.int16)
    return tl.reshape(tl.join(lo, hi), (BM, DM)).to(tl.bfloat16, bitcast=True)


# ──────────────────────────────────────────────────────────────
# G1: standalone fused codec kernels
# BITS=16 everywhere below = rotated BF16: Hadamard rotation, no quantization, BF16 on the wire (scale slot unused,
# written as 1.0). Needed by the rate controller: with FFN weight folding the FFN expects rotated inputs, so the
# uncompressed mode must still rotate (docs/rate_controller.md 3.2).
# ──────────────────────────────────────────────────────────────
@triton.jit
def enc_kernel(X, H128, H16, P, S, B, BITS: tl.constexpr, LAYOUT: tl.constexpr, BM: tl.constexpr, ROTATE: tl.constexpr,
               IS_BF16: tl.constexpr = 1, DM: tl.constexpr = 2048):
    """ROTATE=1: x bf16 -> Hadamard -> quant -> pack (one pass). ROTATE=0: input already rotated (fht path)."""
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rows < B
    cols = tl.arange(0, DM)
    x = tl.load(X + rows[:, None] * DM + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    if ROTATE:
        x = _had(x, H128, H16, BM, EXACT_IN=IS_BF16, DM=DM)
    if BITS == 16:
        _pack_bf16(x, P, rows, rmask, BM, DM)
        tl.store(S + rows, tl.full((BM,), 1.0, tl.float32), mask=rmask)
    else:
        u, scale = _quant(x, BITS)
        _pack(u, P, rows, rmask, BITS, LAYOUT, BM, DM)
        tl.store(S + rows, scale, mask=rmask)


@triton.jit
def dec_kernel(P, S, H128, H16, Y, B, BITS: tl.constexpr, LAYOUT: tl.constexpr, BM: tl.constexpr, ROTATE: tl.constexpr,
               DM: tl.constexpr = 2048):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rows < B
    cols = tl.arange(0, DM)
    if BITS == 16:
        xb = _unpack_bf16(P, rows, rmask, BM, DM)
        if ROTATE:
            v = _had(xb.to(tl.float32), H128, H16, BM, EXACT_IN=1, DM=DM)    # bf16 input: exact inner stage
        else:
            v = xb.to(tl.float32)
    else:
        u = _unpack(P, rows, rmask, BITS, LAYOUT, BM, DM)
        scale = tl.load(S + rows, mask=rmask, other=0.0)
        q = (u - (1 << (BITS - 1))).to(tl.float32)
        if ROTATE:
            v = _had(q, H128, H16, BM, EXACT_IN=1, DM=DM) * scale[:, None]     # H(q * s) = s * H(q); q is exact in bf16
        else:
            v = q * scale[:, None]
    tl.store(Y + rows[:, None] * DM + cols[None, :], v.to(Y.dtype.element_ty), mask=rmask[:, None])


def alloc_wire(B, bits, device="cuda", d=D):
    wpt = words_per_token(bits, d)
    buf = torch.empty(B * (wpt + 1), dtype=torch.int32, device=device)
    return buf, buf[: B * wpt], buf[B * wpt:].view(torch.float32)


def _check_bm(d, BM):
    if BM * _nb(d) > 128:
        raise ValueError(f"g_kernels: BM={BM} too large for hidden size {d} (BM * {d // 128} must be <= 128)")


def encode(x, bits, layout="split", BM=4, out=None, rotate=True):
    B, d = x.shape[0], x.shape[-1]
    _check_bm(d, BM)
    buf, P, S = out if out is not None else alloc_wire(B, bits, x.device, d)
    h128, h16 = hmats(x.device.type if x.device.index is None else f"cuda:{x.device.index}", d)
    enc_kernel[(triton.cdiv(B, BM),)](x, h128, h16, P, S, B, BITS=bits, LAYOUT=LAYOUTS[layout], BM=BM,
                                     ROTATE=int(rotate), IS_BF16=int(x.dtype == torch.bfloat16), DM=d, num_warps=4)
    return buf, P, S


def decode(P, S, bits, B, layout="split", BM=4, out=None, rotate=True, dtype=torch.bfloat16, d=None):
    """d: hidden size; taken from `out` when given, else D (2048)."""
    d = d or (out.shape[-1] if out is not None else D)
    _check_bm(d, BM)
    y = out if out is not None else torch.empty(B, d, dtype=dtype, device=P.device)
    h128, h16 = hmats(f"cuda:{P.device.index}", d)
    dec_kernel[(triton.cdiv(B, BM),)](P, S, h128, h16, y, B, BITS=bits, LAYOUT=LAYOUTS[layout], BM=BM,
                                     ROTATE=int(rotate), DM=d, num_warps=4)
    return y


# fast-hadamard-transform (CUDA) for the rotation, Triton for quant/pack
def encode_fht(x, bits, layout="split", BM=4, out=None):
    from fast_hadamard_transform import hadamard_transform
    r = hadamard_transform(x, scale=INV_SQRT_D)                       # bf16 in, bf16 out
    return encode(r, bits, layout, BM, out, rotate=False)


def decode_fht(P, S, bits, B, layout="split", BM=4, out=None):
    from fast_hadamard_transform import hadamard_transform
    v = decode(P, S, bits, B, layout, BM, rotate=False, dtype=torch.bfloat16)
    return hadamard_transform(v, scale=INV_SQRT_D) if out is None else out.copy_(hadamard_transform(v, scale=INV_SQRT_D))


# ──────────────────────────────────────────────────────────────
# PyTorch references
# ──────────────────────────────────────────────────────────────
def fwht_ref(x):
    """Same algorithm as orion_emulation.fwht (normalized, pads to power of two)."""
    n = x.shape[-1]
    lead = x.shape[:-1]
    h = 1
    while h < n:
        x = x.reshape(*lead, n // (2 * h), 2, h)
        a, b = x[..., 0, :], x[..., 1, :]
        x = torch.stack((a + b, a - b), dim=-2)
        h *= 2
    return x.reshape(*lead, n) / math.sqrt(n)


def ref_encode(x, bits):
    """codec_feasibility.rot_symbols semantics -> (u int64, scale fp32)."""
    r = fwht_ref(x.float())
    maxv = 2 ** (bits - 1) - 1
    scale = r.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10) / maxv
    q = torch.round(r / scale).clamp(-maxv - 1, maxv)
    return (q + maxv + 1).long(), scale.squeeze(-1)


def ref_decode(u, scale, bits, dtype=torch.bfloat16):
    q = u.float() - 2 ** (bits - 1)
    return fwht_ref(q * scale[:, None]).to(dtype)


def split_fields(bits):
    return {4: [(4, 0)], 5: [(4, 1), (1, 0)], 6: [(4, 2), (2, 0)], 7: [(4, 3), (2, 1), (1, 0)], 8: [(8, 0)]}[bits]


def ref_pack(u, bits, layout):
    """Torch packing, bit-identical to the Triton layouts -> int32 (B, D/32*bits)."""
    B = u.shape[0]
    out = []
    if layout == "bitplane":
        fields = [(1, k, (u >> k) & 1) for k in range(bits)]
    else:
        fields = [(w, sh, (u >> sh) & ((1 << w) - 1)) for w, sh in split_fields(bits)]
    for w, _, v in fields:
        per = 32 // w
        v3 = v.reshape(B, -1, per)
        word = sum(v3[:, :, j] << (w * j) for j in range(per))
        out.append(word)
    words = torch.cat(out, 1)
    return torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)


def ref_unpack(words, bits, layout):
    B = words.shape[0]
    D = words.shape[1] * 32 // bits                   # hidden size from the packed width (local; shadows the module D)
    w64 = words.long() & 0xFFFFFFFF
    u = torch.zeros(B, D, dtype=torch.long, device=words.device)
    fields = [(1, k) for k in range(bits)] if layout == "bitplane" else split_fields(bits)
    off = 0
    for w, sh in fields:
        per = 32 // w
        nw = D // per
        seg = w64[:, off: off + nw]
        v = torch.stack([(seg >> (w * j)) & ((1 << w) - 1) for j in range(per)], 2).reshape(B, D)
        u |= v << sh
        off += nw
    return u


def torch_encode(x, bits, layout="split"):
    """The unfused PyTorch path (orion_emulation-style fwht + quant) plus torch packing."""
    u, s = ref_encode(x, bits)
    return ref_pack(u, bits, layout), s


def torch_decode(words, s, bits, layout="split"):
    return ref_decode(ref_unpack(words, bits, layout), s, bits)


def encode_fht32(x, bits, layout="split", BM=4, out=None):
    """fht path with an fp32 rotation (exact; costs a cast pass): x.float() -> FHT fp32 -> quant/pack."""
    from fast_hadamard_transform import hadamard_transform
    return encode(hadamard_transform(x.float(), scale=INV_SQRT_D), bits, layout, BM, out, rotate=False)


def decode_fht32(P, S, bits, B, layout="split", BM=4):
    from fast_hadamard_transform import hadamard_transform
    v = decode(P, S, bits, B, layout, BM, rotate=False, dtype=torch.float32)
    return hadamard_transform(v, scale=INV_SQRT_D).to(torch.bfloat16)


# ──────────────────────────────────────────────────────────────
# G2: GEMM with codec in epilogue (a: split Hadamard) / prologue (packed A, H folded into W)
# ──────────────────────────────────────────────────────────────
@triton.jit
def _unpack_field_k(P, rows, rmask, k0, WPT: tl.constexpr, OFF: tl.constexpr, W: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    PER: tl.constexpr = 32 // W
    NW: tl.constexpr = BK // PER
    cols = k0 // PER + tl.arange(0, NW)
    w = tl.load(P + rows[:, None] * WPT + OFF + cols[None, :], mask=rmask[:, None], other=0)
    sh = tl.arange(0, PER) * W
    v = (w[:, :, None] >> sh[None, None, :]) & ((1 << W) - 1)
    return tl.reshape(v, (BM, BK))


@triton.jit
def _unpack_k(P, rows, rmask, k0, BITS: tl.constexpr, LAYOUT: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    WPT: tl.constexpr = 64 * BITS
    if LAYOUT == 0:
        u = _unpack_field_k(P, rows, rmask, k0, WPT, 0, 1, BM, BK)
        for k in tl.static_range(1, BITS):
            u = u | (_unpack_field_k(P, rows, rmask, k0, WPT, 64 * k, 1, BM, BK) << k)
    else:
        if BITS == 8:
            u = _unpack_field_k(P, rows, rmask, k0, WPT, 0, 8, BM, BK)
        elif BITS == 4:
            u = _unpack_field_k(P, rows, rmask, k0, WPT, 0, 4, BM, BK)
        elif BITS == 5:
            u = (_unpack_field_k(P, rows, rmask, k0, WPT, 0, 4, BM, BK) << 1) | _unpack_field_k(P, rows, rmask, k0, WPT, 256, 1, BM, BK)
        elif BITS == 6:
            u = (_unpack_field_k(P, rows, rmask, k0, WPT, 0, 4, BM, BK) << 2) | _unpack_field_k(P, rows, rmask, k0, WPT, 256, 2, BM, BK)
        else:
            u = ((_unpack_field_k(P, rows, rmask, k0, WPT, 0, 4, BM, BK) << 3)
                 | (_unpack_field_k(P, rows, rmask, k0, WPT, 256, 2, BM, BK) << 1)
                 | _unpack_field_k(P, rows, rmask, k0, WPT, 384, 1, BM, BK))
    return u


@triton.jit
def gemm_kernel(A, W, C, Z, P, S, H128, M, N, K,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr,
                EPI: tl.constexpr, OUT32: tl.constexpr, A_PACKED: tl.constexpr, BITS: tl.constexpr, LAYOUT: tl.constexpr):
    """
    C[M,N] = A[M,K] @ W[K,N].  EPI=1: apply the inner 128-point Hadamard to each 128-column tile (BN==128)
    in the epilogue.  OUT32: write fp32 Z (atomic add when SPLIT_K > 1) instead of bf16 C.
    A_PACKED: A is the wire buffer (symbols P, scales S); the tile is unpacked in the prologue, the
    per-row scale applied in the epilogue (H must already be folded into W).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    rmask = rows < M
    cmask = cols < N
    kchunk = K // SPLIT_K
    k_start = pid_k * kchunk
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in range(0, kchunk, BK):
        ks = k_start + kk + tl.arange(0, BK)
        if A_PACKED:
            u = _unpack_k(P, rows, rmask, k_start + kk, BITS, LAYOUT, BM, BK)
            a = (u - (1 << (BITS - 1))).to(tl.bfloat16)
        else:
            a = tl.load(A + rows[:, None] * K + ks[None, :], mask=rmask[:, None], other=0.0)
        w = tl.load(W + ks[:, None] * N + cols[None, :], mask=cmask[None, :], other=0.0)
        acc += tl.dot(a, w)
    if A_PACKED:
        sc = tl.load(S + rows, mask=rmask, other=0.0)
        acc = acc * sc[:, None]
    if EPI == 1:
        i128 = tl.arange(0, 128)
        h128 = tl.load(H128 + i128[:, None] * 128 + i128[None, :])
        acc = _dot_split(acc, h128)
    if OUT32:
        if SPLIT_K == 1:
            tl.store(Z + rows[:, None] * N + cols[None, :], acc, mask=rmask[:, None] & cmask[None, :])
        else:
            tl.atomic_add(Z + rows[:, None] * N + cols[None, :], acc, mask=rmask[:, None] & cmask[None, :])
    else:
        tl.store(C + rows[:, None] * N + cols[None, :], acc.to(tl.bfloat16), mask=rmask[:, None] & cmask[None, :])


@triton.jit
def outer_enc_kernel(Z, H16, P, S, B, BITS: tl.constexpr, LAYOUT: tl.constexpr, BM: tl.constexpr):
    """G2a second pass: rows already carry the inner 128-point stage (fp32) -> outer 16-point stage, quant, pack."""
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rows < B
    cols = tl.arange(0, 2048)
    z = tl.load(Z + rows[:, None] * 2048 + cols[None, :], mask=rmask[:, None], other=0.0)
    r = _had_outer(z, H16, BM)
    u, scale = _quant(r, BITS)
    _pack(u, P, rows, rmask, BITS, LAYOUT, BM)
    tl.store(S + rows, scale, mask=rmask)


@triton.jit
def rowres_kernel(A, W, C, Z, P, S, H128, H16, M, K,
                  BMR: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr, CODEC: tl.constexpr,
                  BITS: tl.constexpr, LAYOUT: tl.constexpr):
    """
    G2b row-resident GEMM, N = 2048: each program owns BMR complete output rows (all 16 chunks of 128) and a
    K-slice. CODEC=1: inner Hadamard per chunk + outer stage accumulated in registers (the rotation is linear,
    so it commutes with the split-K sum). SPLIT_K == 1: quant + pack in the same kernel (zero extra passes);
    SPLIT_K > 1: atomic-add rotated partials into Z, finalized by a quant/pack-only pass.
    CODEC=0: the same tiling without the codec (to price the retiling itself).
    """
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    rows = pid_m * BMR + tl.arange(0, BMR)
    rmask = rows < M
    kchunk = K // SPLIT_K
    k_start = pid_k * kchunk
    i128 = tl.arange(0, 128)
    i16 = tl.arange(0, 16)
    if CODEC:
        h128 = tl.load(H128 + i128[:, None] * 128 + i128[None, :])
        out3 = tl.zeros((16, BMR, 128), dtype=tl.float32)
    for c in range(16):
        acc = tl.zeros((BMR, 128), dtype=tl.float32)
        ccols = c * 128 + i128
        for kk in range(0, kchunk, BK):
            ks = k_start + kk + tl.arange(0, BK)
            a = tl.load(A + rows[:, None] * K + ks[None, :], mask=rmask[:, None], other=0.0)
            w = tl.load(W + ks[:, None] * 2048 + ccols[None, :])
            acc += tl.dot(a, w)
        if CODEC:
            inner = _dot_split(acc, h128)
            sgn = tl.load(H16 + c * 16 + i16)
            out3 += sgn[:, None, None] * inner[None, :, :]
        else:
            if SPLIT_K == 1:
                tl.store(C + rows[:, None] * 2048 + ccols[None, :], acc.to(tl.bfloat16), mask=rmask[:, None])
            else:
                tl.atomic_add(Z + rows[:, None] * 2048 + ccols[None, :], acc, mask=rmask[:, None])
    if CODEC:
        full = tl.reshape(tl.permute(out3, (1, 0, 2)), (BMR, 2048)) * 0.02209708691207961
        cols = tl.arange(0, 2048)
        if SPLIT_K == 1:
            u, scale = _quant(full, BITS)
            _pack(u, P, rows, rmask, BITS, LAYOUT, BMR)
            tl.store(S + rows, scale, mask=rmask)
        else:
            tl.atomic_add(Z + rows[:, None] * 2048 + cols[None, :], full, mask=rmask[:, None])


# ──────────────────────────────────────────────────────────────
# G2c: codec in the row-wise kernels that already exist around the boundary
#   attention node:  fused residual-add + RMSNorm (forward encode), next layer's add + RMSNorm (return decode)
#   expert node:     MoE combine / unpermute-sum (return encode); expert up/gate GEMM prologue (forward decode,
#                    rotation folded into the weights)
# ──────────────────────────────────────────────────────────────
@triton.jit
def _add_rmsnorm(h, a, g, eps, DM: tl.constexpr = 2048):
    """HF Qwen2/DeepSeek semantics: r = bf16(h + a); x = g * bf16(r * rsqrt(mean(r^2) + eps)) (bf16)."""
    r = (h.to(tl.float32) + a.to(tl.float32)).to(tl.bfloat16)
    rf = r.to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(rf * rf, axis=1) / DM + eps)
    xn = (rf * inv[:, None]).to(tl.bfloat16)
    x = (g[None, :].to(tl.float32) * xn.to(tl.float32)).to(tl.bfloat16)
    return r, x


@triton.jit
def add_rmsnorm_kernel(Hs, Aa, G, R, X, P, S, H128, H16, B, eps,
                       ENC: tl.constexpr, DEC_A: tl.constexpr, BITS: tl.constexpr, LAYOUT: tl.constexpr, BM: tl.constexpr,
                       DM: tl.constexpr = 2048):
    """
    Baseline (ENC=0, DEC_A=0): r = h + a, x = RMSNorm(r); writes r and x.
    ENC=1  (forward encode): writes r and the packed codec of x instead of x.
    DEC_A=1 (return decode): the addend a arrives packed (P, S) and is decoded in-kernel.
    """
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rows < B
    cols = tl.arange(0, DM)
    offs = rows[:, None] * DM + cols[None, :]
    h = tl.load(Hs + offs, mask=rmask[:, None], other=0.0)
    if DEC_A:
        if BITS == 16:
            a = _had(_unpack_bf16(P, rows, rmask, BM, DM).to(tl.float32), H128, H16, BM, EXACT_IN=1, DM=DM).to(tl.bfloat16)
        else:
            u = _unpack(P, rows, rmask, BITS, LAYOUT, BM, DM)
            sc = tl.load(S + rows, mask=rmask, other=0.0)
            a = (_had((u - (1 << (BITS - 1))).to(tl.float32), H128, H16, BM, EXACT_IN=1, DM=DM) * sc[:, None]).to(tl.bfloat16)
    else:
        a = tl.load(Aa + offs, mask=rmask[:, None], other=0.0)
    g = tl.load(G + cols)
    r, x = _add_rmsnorm(h, a, g, eps, DM)
    tl.store(R + offs, r, mask=rmask[:, None])
    if ENC:
        rr = _had(x, H128, H16, BM, EXACT_IN=1, DM=DM)
        if BITS == 16:
            _pack_bf16(rr, P, rows, rmask, BM, DM)
            tl.store(S + rows, tl.full((BM,), 1.0, tl.float32), mask=rmask)
        else:
            u2, scale = _quant(rr, BITS)
            _pack(u2, P, rows, rmask, BITS, LAYOUT, BM, DM)
            tl.store(S + rows, scale, mask=rmask)
    else:
        tl.store(X + offs, x, mask=rmask[:, None])


@triton.jit
def combine_kernel(E, Wt, Sh, Y, P, S, H128, H16, B, TOPK: tl.constexpr,
                   ENC: tl.constexpr, BITS: tl.constexpr, LAYOUT: tl.constexpr, BM: tl.constexpr):
    """MoE combine: y = bf16(sum_k w_k * E[:, k] + shared). ENC=1: write the packed codec of y instead of y."""
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rows < B
    cols = tl.arange(0, 2048)
    y = tl.load(Sh + rows[:, None] * 2048 + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    for k in tl.static_range(TOPK):
        e = tl.load(E + (rows[:, None] * TOPK + k) * 2048 + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        wk = tl.load(Wt + rows * TOPK + k, mask=rmask, other=0.0).to(tl.float32)
        y += wk[:, None] * e
    yb = y.to(tl.bfloat16)
    if ENC:
        rr = _had(yb, H128, H16, BM, EXACT_IN=1)
        u, scale = _quant(rr, BITS)
        _pack(u, P, rows, rmask, BITS, LAYOUT, BM)
        tl.store(S + rows, scale, mask=rmask)
    else:
        tl.store(Y + rows[:, None] * 2048 + cols[None, :], yb, mask=rmask[:, None])


# ──────────────────────────────────────────────────────────────
# G3: static-table interleaved rANS (32-bit state, 16-bit renormalization, 12-bit probabilities)
#   One lane = one stream of S consecutive symbols of a token (S divides 2048). Each stream owns a
#   fixed slot of SLOT 16-bit words (no compaction pass); the encoder writes the slot back to front.
#   A stream whose code does not fit its slot is flagged (OVF) and would fall back to fixed-b packing.
# ──────────────────────────────────────────────────────────────
PROB_BITS = 12
RANS_L = 1 << 16


def rans_tables(hist, bits, device="cuda"):
    """Quantize a symbol histogram (2^b,) to frequencies summing to 4096, every symbol >= 1."""
    import numpy as np
    n = 1 << bits
    M = 1 << PROB_BITS
    h = np.asarray(hist, dtype=np.float64) + 1e-9
    f = np.maximum(1, np.floor(h / h.sum() * (M - n))).astype(np.int64)
    f[np.argmax(h)] += M - f.sum()                     # exact total
    assert f.min() >= 1 and f.sum() == M
    cum = np.concatenate([[0], np.cumsum(f)[:-1]])
    slot2sym = np.repeat(np.arange(n), f)
    t = lambda a, dt: torch.as_tensor(a, dtype=dt, device=device)
    return {"freq": t(f, torch.int32), "cum": t(cum, torch.int32), "slot2sym": t(slot2sym, torch.int32),
            "bits_per_sym_ideal": float(-(h / h.sum() * np.log2(f / M)).sum())}


@triton.jit
def rans_enc_kernel(SYM, FREQ, CUM, OUT, START, OVF, NSTREAMS, S: tl.constexpr, SLOT: tl.constexpr, NS: tl.constexpr):
    lanes = tl.program_id(0) * NS + tl.arange(0, NS)
    lmask = lanes < NSTREAMS
    x = tl.full((NS,), 65536, tl.int64)
    ptr = tl.full((NS,), SLOT, tl.int32)
    ovf = tl.zeros((NS,), tl.int32)
    base = lanes.to(tl.int64) * SLOT
    for i in range(S):
        t = S - 1 - i
        s = tl.load(SYM + lanes.to(tl.int64) * S + t, mask=lmask, other=0).to(tl.int32)
        f = tl.load(FREQ + s).to(tl.int64)
        c = tl.load(CUM + s).to(tl.int64)
        emit = x >= (f << 20)
        ok = emit & (ptr > 0)
        tl.store(OUT + base + ptr - 1, (x & 0xFFFF).to(tl.int16), mask=lmask & ok)
        ovf = ovf | (emit & (ptr <= 0)).to(tl.int32)
        ptr = ptr - ok.to(tl.int32)
        x = tl.where(emit, x >> 16, x)
        x = ((x // f) << 12) + (x % f) + c
    ok2 = ptr >= 2
    tl.store(OUT + base + ptr - 1, (x & 0xFFFF).to(tl.int16), mask=lmask & ok2)
    tl.store(OUT + base + ptr - 2, ((x >> 16) & 0xFFFF).to(tl.int16), mask=lmask & ok2)
    ovf = ovf | (ptr < 2).to(tl.int32)
    tl.store(START + lanes, ptr - 2, mask=lmask)
    tl.store(OVF + lanes, ovf, mask=lmask)


@triton.jit
def rans_dec_kernel(IN, START, FREQ, CUM, SLOT2SYM, SYM, NSTREAMS, S: tl.constexpr, SLOT: tl.constexpr, NS: tl.constexpr):
    lanes = tl.program_id(0) * NS + tl.arange(0, NS)
    lmask = lanes < NSTREAMS
    base = lanes.to(tl.int64) * SLOT
    pos = tl.load(START + lanes, mask=lmask, other=0)
    hi = tl.load(IN + base + pos, mask=lmask, other=0).to(tl.int64) & 0xFFFF
    lo = tl.load(IN + base + pos + 1, mask=lmask, other=0).to(tl.int64) & 0xFFFF
    x = (hi << 16) | lo
    pos = pos + 2
    for t in range(S):
        slot = x & 4095
        s = tl.load(SLOT2SYM + slot)
        f = tl.load(FREQ + s).to(tl.int64)
        c = tl.load(CUM + s).to(tl.int64)
        x = f * (x >> 12) + slot - c
        need = x < 65536
        w = tl.load(IN + base + pos, mask=lmask & need & (pos < SLOT), other=0).to(tl.int64) & 0xFFFF
        x = tl.where(need, (x << 16) | w, x)
        pos = pos + need.to(tl.int32)
        tl.store(SYM + lanes.to(tl.int64) * S + t, s.to(tl.uint8), mask=lmask)


def rans_encode(sym_u8, tabs, S, slot, NS=128):
    n = sym_u8.numel() // S
    out = torch.zeros(n * slot, dtype=torch.int16, device=sym_u8.device)
    start = torch.empty(n, dtype=torch.int32, device=sym_u8.device)
    ovf = torch.empty(n, dtype=torch.int32, device=sym_u8.device)
    rans_enc_kernel[(triton.cdiv(n, NS),)](sym_u8, tabs["freq"], tabs["cum"], out, start, ovf, n, S=S, SLOT=slot, NS=NS)
    return out, start, ovf


def rans_decode(out, start, tabs, S, slot, n_sym, NS=128):
    n = n_sym // S
    sym = torch.empty(n_sym, dtype=torch.uint8, device=out.device)
    rans_dec_kernel[(triton.cdiv(n, NS),)](out, start, tabs["freq"], tabs["cum"], tabs["slot2sym"], sym, n, S=S, SLOT=slot, NS=NS)
    return sym


# ──────────────────────────────────────────────────────────────
# G4: standalone pack / unpack (u8 symbols <-> packed words), per layout
# ──────────────────────────────────────────────────────────────
@triton.jit
def pack_only_kernel(U, P, B, BITS: tl.constexpr, LAYOUT: tl.constexpr, BM: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rows < B
    cols = tl.arange(0, 2048)
    u = tl.load(U + rows[:, None] * 2048 + cols[None, :], mask=rmask[:, None], other=0).to(tl.int32)
    _pack(u, P, rows, rmask, BITS, LAYOUT, BM)


@triton.jit
def unpack_only_kernel(P, U, B, BITS: tl.constexpr, LAYOUT: tl.constexpr, BM: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rows < B
    cols = tl.arange(0, 2048)
    u = _unpack(P, rows, rmask, BITS, LAYOUT, BM)
    tl.store(U + rows[:, None] * 2048 + cols[None, :], u.to(tl.uint8), mask=rmask[:, None])


@triton.jit
def enc_sym_kernel(X, H128, H16, U, S, B, BITS: tl.constexpr, BM: tl.constexpr):
    """Codec encode that emits one byte per symbol (entropy-coder input) instead of packed words."""
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rows < B
    cols = tl.arange(0, 2048)
    x = tl.load(X + rows[:, None] * 2048 + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    u, scale = _quant(_had(x, H128, H16, BM, EXACT_IN=1), BITS)
    tl.store(U + rows[:, None] * 2048 + cols[None, :], u.to(tl.uint8), mask=rmask[:, None])
    tl.store(S + rows, scale, mask=rmask)


@triton.jit
def dec_sym_kernel(U, S, H128, H16, Y, B, BITS: tl.constexpr, BM: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rows < B
    cols = tl.arange(0, 2048)
    u = tl.load(U + rows[:, None] * 2048 + cols[None, :], mask=rmask[:, None], other=0).to(tl.int32)
    sc = tl.load(S + rows, mask=rmask, other=0.0)
    v = _had((u - (1 << (BITS - 1))).to(tl.float32), H128, H16, BM, EXACT_IN=1) * sc[:, None]
    tl.store(Y + rows[:, None] * 2048 + cols[None, :], v.to(tl.bfloat16), mask=rmask[:, None])
