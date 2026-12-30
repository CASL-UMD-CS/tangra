# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
#
# Parts of this file are derived from upstream code (Apache License 2.0, docs/licenses/):
#   - decoder-layer forward passes re-implemented with the AFD boundary transfer replaced by the codec ops defined here:
#     afd-plugin 205bd770113a afd_plugin/model_executor/models/deepseek_v2.py (AFDDeepseekV2DecoderLayer.forward);
#     vLLM v0.26.0 vllm/model_executor/models/qwen3_moe.py (Qwen3MoeDecoderLayer.forward),
#     qwen3_next.py (Qwen3NextDecoderLayer.forward) and mixtral.py (MixtralDecoderLayer.forward);
#   - P2pNcclAFDConnector methods (init_afd_connector, send/recv_attn_output, send/recv_ffn_output) that follow the
#     structure of afd-plugin 205bd770113a afd_plugin/connectors/gpu/p2p.py.
# The DeepEP baseline (AFD_CODEC_BASELINE=deepep_fp8) calls two functions of third_party/deepep_math.py, an unmodified copy of
# DeepEP's deep_ep/utils/math.py (MIT License, Copyright (c) 2025 DeepSeek; third_party/DEEPEP_LICENSE); no DeepEP code is
# copied into this file.
# The headers of those upstream files read:
#   afd-plugin deepseek_v2.py:
#   | SPDX-License-Identifier: Apache-2.0
#   | SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#   afd-plugin connectors/gpu/p2p.py:
#   | SPDX-License-Identifier: Apache-2.0
#   | SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#   vLLM qwen3_next.py:
#   | SPDX-License-Identifier: Apache-2.0
#   | SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#   vLLM qwen3_moe.py:
#   | SPDX-License-Identifier: Apache-2.0
#   | SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#   |
#   | Copyright 2024 The Qwen team.
#   | Copyright 2023 The vLLM team.
#   | Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#   |
#   | This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
#   | and OPT implementations in this library. It has been modified from its
#   | original forms to accommodate minor architectural differences compared
#   | to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#   |
#   | Licensed under the Apache License, Version 2.0 (the "License");
#   | you may not use this file except in compliance with the License.
#   | You may obtain a copy of the License at
#   |
#   |     http://www.apache.org/licenses/LICENSE-2.0
#   |
#   | Unless required by applicable law or agreed to in writing, software
#   | distributed under the License is distributed on an "AS IS" BASIS,
#   | WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   | See the License for the specific language governing permissions and
#   | limitations under the License.
#   vLLM mixtral.py:
#   | SPDX-License-Identifier: Apache-2.0
#   | SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#   |
#   | Adapted from
#   | https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/llama/modeling_llama.py
#   | Copyright 2023 The vLLM team.
#   | Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#   |
#   | This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
#   | and OPT implementations in this library. It has been modified from its
#   | original forms to accommodate minor architectural differences compared
#   | to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#   |
#   | Licensed under the Apache License, Version 2.0 (the "License");
#   | you may not use this file except in compliance with the License.
#   | You may obtain a copy of the License at
#   |
#   |     http://www.apache.org/licenses/LICENSE-2.0
#   |
#   | Unless required by applicable law or agreed to in writing, software
#   | distributed under the License is distributed on an "AS IS" BASIS,
#   | WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   | See the License for the specific language governing permissions and
#   | limitations under the License.
#
# Modified by the Tangra authors (2026): the re-implemented forwards send the hidden states through the fused
# add + RMSNorm + encode / decode + add + RMSNorm codec ops instead of the plugin's BF16 send / receive, and the
# connector methods send and receive the codec's int32 wire buffers.

# AFD boundary codec wrapper (v3: custom ops). Loaded via sitecustomize in
# every process with $PROJ/monkeypatch on PYTHONPATH; inert unless
# AFD_CODEC_BITS > 0. Does not modify afd-plugin or tangra/codec/.
#
# Codes the hidden_states payload crossing the AFD boundary in both
# directions with the G1 fused codec (tangra/codec/profiling/g_kernels.py): Hadamard
# + per-token INT-b quant + pack, one int32 wire buffer per transfer laid out
# as [B * 64*bits packed words | B fp32 scales].
#
# Why custom ops: the attention forward runs under torch.compile. The native
# connector's send/recv methods are thin Python that end in the opaque
# custom ops torch.ops.vllm.afd_p2p_send / afd_p2p_recv. v2 of this wrapper
# replaced those methods with Python that Dynamo then traced INTO -- module-
# level buffer dicts became graph inputs, dtype-reinterpreting views of them
# broke aot_autograd ("aot_autograd() does not yet handle input mutations
# on views with different dtypes"), and in shape-only mode the two roles
# ended up both blocked in recv. v3 does all codec work and the transfer inside two custom ops
# registered exactly like the plugin's (same helper, same mutates_args
# convention), so Dynamo only sees an opaque call with a fake impl:
#   torch.ops.vllm.tangra_encode_send(hidden_states, bits, dst, comm_id, slot)
#   torch.ops.vllm.tangra_recv_decode(out, bits, src, comm_id, slot)
# The Python methods left around them mirror the native methods line for line.
#
# Buffers: one fixed int32 wire buffer per (direction, comm_id, peer, slot),
# slot = ubatch/stage index (0, 1 for DBO), sized for
# scheduler_config.max_num_batched_tokens, allocated once right after
# init_afd_connector() and never reallocated. Each call uses the prefix
# buf[:B*(wpt+1)] and takes P/S views relative to B, so the single-transfer
# wire layout holds for any B without padding. Nothing grows over a run
# (no per-call allocation, so no memory growth), and addresses are stable across CUDA graph capture and
# replay. Decoded output goes into the caller's tensor, as the native recv
# does: attention recvs into ref_tensor; the FFN side uses the connector's
# own preallocated _recv_attn_buffers entry when not enforce_eager (native
# behaviour), else a fresh tensor (native eager behaviour).
#
# Warm-up: right after allocation, encode+decode run once per bit-width for
# batch sizes covering each Triton integer specialization (==1, %16==0,
# other), so no Triton JIT compile or hmats() allocation happens during
# stream capture.
#
# Scope: hidden_states only; calls carrying router_logits / input_ids /
# routing_spec fall back to the original uncoded method. D must be 2048
# (DeepSeek-V2-Lite hidden_size).

import os

CODEC_BITS = int(os.environ.get("AFD_CODEC_BITS", "0"))
# "both" (default), "forward" (attention->FFN only), "return" (FFN->attention only)
CODEC_DIRECTION = os.environ.get("AFD_CODEC_DIRECTION", "both")
# Ablation switches. Per-direction widths: AFD_CODEC_BITS_FWD (attention->FFN) and AFD_CODEC_BITS_RET
# (FFN->attention); each defaults to AFD_CODEC_BITS when its direction is enabled by AFD_CODEC_DIRECTION, else 0.
# 0 = that direction stays BF16 (native plugin path). AFD_CODEC_ROTATE=0 disables the Hadamard rotation (encode and
# decode, both roles); incompatible with weight folding and attention fusion (both rely on the rotation).
BITS_FWD = int(os.environ["AFD_CODEC_BITS_FWD"]) if os.environ.get("AFD_CODEC_BITS_FWD") else (
    CODEC_BITS if CODEC_DIRECTION in ("both", "forward") else 0)
BITS_RET = int(os.environ["AFD_CODEC_BITS_RET"]) if os.environ.get("AFD_CODEC_BITS_RET") else (
    CODEC_BITS if CODEC_DIRECTION in ("both", "return") else 0)
_CODE_FORWARD = BITS_FWD > 0
_CODE_RETURN = BITS_RET > 0
_ROTATE = os.environ.get("AFD_CODEC_ROTATE", "1") != "0"
_NUM_SLOTS = 2
# Which ubatch slot a transfer uses. "dbo" (default): read at run time inside
# the op via vllm's dbo_current_ubatch_id() (per-thread, correct under DBO).
# "arg": use the slot argument passed from Python -- on the attention side
# that int is read at trace time and vLLM compiles once with guards skipped
# (vllm/compilation/decorators.py:619), so it is frozen to its trace-time
# value and both DBO ubatches would share one wire buffer. Kept only to test
# that hypothesis (it produces garbage output).
_SLOT_MODE = os.environ.get("AFD_CODEC_SLOT", "dbo")
_WARMUP_SIZES = (1, 3, 16, 17, 48)
# AFD_CODEC_CHECKSUM=1: for the first AFD_CODEC_CHECKSUM_CALLS (default 5)
# non-capturing calls per op per rank, log a checksum of the wire words (sender:
# as sent; receiver: as received) plus layer, direction, slot, tokens, DBO
# state, and on the sender the relative error of decode(encode(x)) vs x.
# Computed on the GPU and printed by a background thread once a CUDA event
# completes -- never a host sync inside the op (a sync inside a DBO ubatch
# thread could wait on an event the other ubatch has not recorded yet).
# Checksum = (sum of words, sum of word*index), int64 with wraparound; both
# sides compute it identically, so equal pairs mean identical bytes.
_CKSUM = os.environ.get("AFD_CODEC_CHECKSUM") == "1"
_CKSUM_CALLS = int(os.environ.get("AFD_CODEC_CHECKSUM_CALLS", "5"))
# Only checksum calls with at most this many tokens (0 = no filter). Used to
# skip the startup profile pass (2048 tokens) and log real-request batches.
_CKSUM_MAXTOK = int(os.environ.get("AFD_CODEC_CHECKSUM_MAXTOK", "0"))
# AFD_CODEC_CHECKSUM_ARM=<path>: log nothing until this file exists (the job
# creates it once the server is healthy), so logged calls are real requests,
# not the startup profile / warm-up passes. Only calls that run Python are
# logged: eager, and compiled-but-not-graphed prefill. CUDA graph replays
# (graph-mode decode) execute no Python and so are never logged.
_CKSUM_ARM = os.environ.get("AFD_CODEC_CHECKSUM_ARM", "")
# Diagnostics for the compiled-mode output bug:
# AFD_CODEC_PROBE=1: after the attention-side recv, an opaque probe op
#   checksums the tensor the compiled graph actually uses next; the recv op
#   also logs a checksum of the decoded tensor it wrote ("op=dec"). Equal ->
#   the graph sees what the op wrote.
# AFD_CODEC_FFN_PREALLOC=0: FFN decodes into a fresh tensor instead of the
#   connector's preallocated _recv_attn_buffers entry.
# AFD_CODEC_RECV_FUNCTIONAL=1: attention recv uses an op that RETURNS a new
#   tensor (no mutated argument), instead of mutating ref_tensor.
_PROBE = os.environ.get("AFD_CODEC_PROBE") == "1"
_FFN_PREALLOC = os.environ.get("AFD_CODEC_FFN_PREALLOC", "1") == "1"
_RECV_FUNCTIONAL = os.environ.get("AFD_CODEC_RECV_FUNCTIONAL") == "1"
# AFD_CODEC_GDEBUG=1: replay-visible debug recorder (DBO off only). Python
# logging cannot see CUDA-graph replays, so each op also enqueues small GPU
# copies into a fixed per-process table _GD[key, field, row] (rows = first 4
# tokens). Those copies are recorded at capture time and therefore repeat on
# every replay. After each model step (armed by AFD_CODEC_CHECKSUM_ARM, first
# AFD_CODEC_GDEBUG_STEPS steps) the runner hook syncs, prints one [afd-gd]
# line per layer, and zeroes the table. Fields: 0 send ||x|| per row,
# 1 send scale per row, 2 send wire sum, 3 recv scale per row, 4 recv wire
# sum, 5 decoded ||out|| per row, 6 [send B, recv B] as captured, 7 layer_idx.
# Key = layer_idx on attention; on the FFN, the recv sequence number within
# one _ffn_forward (the matching send uses the same key).
_GDEBUG = os.environ.get("AFD_CODEC_GDEBUG") == "1"
# AFD_CODEC_SCRUB (default 1): replace NaN/inf with 0 before encoding.
# Why: in FULL_DECODE_ONLY replay the batch is padded to a capture size and the
# padding rows can hold NaN (observed send norms: 1.701, nan, nan, nan).
# The codec encodes BM=4 rows per tile and its outer Hadamard stage is a
# tensor-core dot with the block-diagonal kron(I_BM, H_16) (g_kernels.py _had);
# 0 * NaN = NaN, so one NaN padding row poisons every real row of its tile
# (scale collapses to 1e-10/127, output 0). Native BF16 transfer is per-row,
# so the same NaN padding is harmless there. Eager/prefill have no padding.
_SCRUB = os.environ.get("AFD_CODEC_SCRUB", "1") == "1"
# AFD_CODEC_FOLD=1 (G2c stage 1, FFN role only): forward-direction weight folding. The attention side encodes
# r = H x (H = normalized 2048-point Hadamard, symmetric, H H = I). Instead of decoding x_hat = H v on the FFN,
# the FFN decodes only v = q * scale (codec decode with rotate=False) and every linear that reads the MoE
# input uses W' = W H, since W x_hat = W H v. Consumers on the FFN are all linear: router gate
# (DeepseekV2MoE.gate), shared-expert and dense-MLP gate_up_proj, routed experts' w13_weight. Folded once
# after the FFN model loads (before any graph capture). Return direction unchanged. tangra/codec/ not modified.
_FOLD = os.environ.get("AFD_CODEC_FOLD") == "1"
# AFD_CODEC_ENC_BM (default 4): token rows per program in the G1 encode kernel. BM=1 is 2-2.5x faster for
# B <= 64 on A100 (3.3-4.8 us vs 7.5-9.6 us) and NaN-safe by construction: with one row per
# program the Hadamard's block-diagonal stage never mixes rows, so a NaN padding row cannot poison a real row.
# With BM=1 the scrub can be turned off (AFD_CODEC_SCRUB=0). Decode is per-row either way.
_ENC_BM = int(os.environ.get("AFD_CODEC_ENC_BM", "4"))
# AFD_CODEC_FUSE_ATTN=1 (G2c stage 2, attention role): fused add+RMSNorm+encode+send per layer, and the return decoded
# inside the next layer's add+RMSNorm (ops tangra_addnorm_encode_send / tangra_recv_decode_addnorm; patched
# AFDDeepseekV2DecoderLayer.forward). FFN side unchanged (same wire format).
_FUSE_ATTN = os.environ.get("AFD_CODEC_FUSE_ATTN") == "1"
# AFD_DEBUG_STARTUP=1: one timestamped [afd-op] line per codec op call (first 3000 per process): op, layer, B, slot,
# thread, DBO ubatch, capturing. Python-side only (graph replays run no Python).
_DBG_OPS = os.environ.get("AFD_DEBUG_STARTUP") == "1"
# AFD_CODEC_BM_TABLE: per-batch-size tile choice, measured with a tile-size benchmark on A100.
# Format "B:e<bm>[s],d<bm>,n<bm>;..." (e = encode BM, trailing s = scrub needed, d = decode BM, n = decode BM
# without rotation for AFD_CODEC_FOLD). A call with B tokens uses the entry of the smallest listed size >= B
# (the largest entry beyond that). Safety: any encode with BM > 1 always scrubs, because the encode rotation
# mixes the rows of a tile and graph padding rows can hold NaN; decode is row-safe at any BM.
def _parse_bm_table(txt):
    out = []
    for part in filter(None, (p.strip() for p in txt.split(";"))):
        size, spec = part.split(":")
        d = {}
        for f in spec.split(","):
            if f[0] == "e":
                d["scrub"] = f.endswith("s")
                d["e"] = int(f[1:].rstrip("s"))
            else:
                d[f[0]] = int(f[1:])
        out.append((int(size), d))
    return sorted(out)


_BM_TABLE = _parse_bm_table(os.environ.get("AFD_CODEC_BM_TABLE", ""))


def _bm_for_uncached(B):
    for size, d in _BM_TABLE:
        if B <= size:
            return d
    return _BM_TABLE[-1][1] if _BM_TABLE else None


_BM_CACHE: dict = {}    # tile choice cached per batch size


def _bm_for(B):
    try:
        return _BM_CACHE[B]
    except KeyError:
        d = _BM_CACHE[B] = _bm_for_uncached(B)
        return d
_GDEBUG_STEPS = int(os.environ.get("AFD_CODEC_GDEBUG_STEPS", "4"))

if _FOLD and not (_CODE_FORWARD and _ROTATE):
    raise RuntimeError("AFD_CODEC_FOLD needs a coded forward direction with rotation (AFD_CODEC_BITS_FWD > 0, AFD_CODEC_ROTATE=1)")
if _FUSE_ATTN and not (_CODE_FORWARD and _ROTATE):
    raise RuntimeError("AFD_CODEC_FUSE_ATTN needs a coded forward direction with rotation (the fused kernels always rotate)")
# AFD_CODEC_FUSE_ATTN with AFD_CODEC_BITS_RET=0 (Fwd-8: forward-only baseline on the Riptide path): forward
# encoded inside add+RMSNorm as usual; the return arrives as plain BF16 through the plugin's own afd_p2p_recv op (which
# joins the side stream, afd_side_stream.py) and is added inside the same codec add_rmsnorm_kernel in its baseline mode
# (ENC=0, DEC_A=0: r = h + a, x = RMSNorm(r)), op tangra_addnorm_bf16. FFN side: native BF16 send (_CODE_RETURN False).

# ---- AFD_CODEC_BASELINE: DeepEP FP8 baseline codec ---------------------------------------------------------------------
# A third-party codec on the SAME hook points, wire buffers and transport as Riptide (custom ops tangra_encode_send /
# tangra_recv_decode, fixed int32 wire buffers, side-stream send); only the encode and decode inside the ops change.
#   "deepep_fp8": DeepEP's own per_token_cast_to_fp8 (encode) and per_token_cast_back (decode), imported from
#                 third_party/deepep_math.py, an unmodified copy of DeepEP's deep_ep/utils/math.py (commit b306af06, MIT
#                 License, Copyright (c) 2025 DeepSeek; see third_party/DEEPEP_LICENSE and docs/THIRD_PARTY.md).
#                 E4M3 values + one fp32 scale (amax/448) per 128 channels per token. No rotation, no folding.
#                 The coded directions are chosen as for Riptide: AFD_CODEC_BITS_FWD / AFD_CODEC_BITS_RET > 0 (the value
#                 itself is not used by this codec). DeepEP-8 = forward only (AFD_CODEC_BITS_RET=0: native BF16 return);
#                 DeepEP-8/8 = both directions (our extension: DeepEP itself compresses only the forward direction).
#                 Needs FP8 support in the GPU (H3, H100).
# AFD_DEEPEP_MODE: "compiled" (default; the mode of the evaluated runs) calls the functions as released (decorated
#                  @torch.compile(dynamic=True)); "eager" calls the same Python functions with Dynamo bypassed (their
#                  _torchdynamo_orig_callable), no source change. Triton enables fp8e4nv only on compute capability >= 89
#                  (triton/backends/nvidia/compiler.py in the container), so the compiled mode needs such a GPU. The eager
#                  mode was not used in the evaluated runs.
_BASELINE = os.environ.get("AFD_CODEC_BASELINE", "")
_DEEPEP_MODE = os.environ.get("AFD_DEEPEP_MODE", "compiled")
if _BASELINE not in ("", "deepep_fp8"):
    raise RuntimeError(f"AFD_CODEC_BASELINE={_BASELINE!r}: supported values are '' and 'deepep_fp8'")
if _BASELINE:
    if _DEEPEP_MODE not in ("compiled", "eager"):
        raise RuntimeError(f"AFD_DEEPEP_MODE={_DEEPEP_MODE!r}: use 'compiled' or 'eager'")
    _bad = [n for n, on in (("AFD_CODEC_ROTATE!=0", _ROTATE), ("AFD_CODEC_FOLD", _FOLD), ("AFD_CODEC_FUSE_ATTN", _FUSE_ATTN),
                            ("AFD_CODEC_BM_TABLE", bool(_BM_TABLE)), ("AFD_CODEC_CHECKSUM", _CKSUM),
                            ("AFD_CODEC_GDEBUG", _GDEBUG), ("AFD_CODEC_PROBE", _PROBE),
                            ("AFD_RATE_CONTROLLER", os.environ.get("AFD_RATE_CONTROLLER") == "1")) if on]
    if _bad:
        raise RuntimeError(f"AFD_CODEC_BASELINE={_BASELINE} is a plain third-party codec; turn off: {', '.join(_bad)}")
    if not (_CODE_FORWARD or _CODE_RETURN):
        raise RuntimeError("AFD_CODEC_BASELINE needs at least one coded direction (AFD_CODEC_BITS_FWD/_RET > 0)")

if _CODE_FORWARD or _CODE_RETURN:
    import socket
    import sys

    _codec_path = os.environ.get("AFD_CODEC_PATH")
    if _codec_path and _codec_path not in sys.path:
        sys.path.insert(0, _codec_path)

    import torch
    from vllm.utils.torch_utils import direct_register_custom_op

    from g_kernels import D as _D_DEFAULT, encode as _encode, decode as _decode_k, words_per_token as _wpt_k

    import afd_side_stream as _SS
    import afd_rate_ctl as _RC

    # Rate controller (AFD_RATE_CONTROLLER=1, tangra/controller/afd_rate_ctl.py): the bit widths come from the step mode, read
    # here at execution time; the `bits` argument traced into the compiled model is ignored. Forward = attention
    # send / FFN receive; return = FFN send / attention receive.
    def _bits_send(bits):
        if not _RC.ENABLED:
            return bits
        return _RC.bits_fwd() if _ROLE[0] == "attention" else _RC.bits_ret()

    def _bits_recv(bits):
        if not _RC.ENABLED:
            return bits
        return _RC.bits_ret() if _ROLE[0] == "attention" else _RC.bits_fwd()

    # Hidden size of the served model (2048 or 4096; g_kernels DM). Set from the model config at connector init
    # (and from the router weight in the fold); every wire size, kernel launch and decode uses it.
    _D = [_D_DEFAULT]

    # num_warps of the fused add_rmsnorm_kernel: 4 on sm90 at hidden 4096,
    # where num_warps=8 gives a run-to-run non-reproducible decode x at BM=2 (num_warps=4 -> 0
    # differences in all self-check cases and 10 repeats). Everything else (hidden 2048, A100) keeps 8, the kernel of all
    # existing results.
    _ADDNORM_NW = [8]

    def _set_hidden(d):
        if d not in (2048, 4096):
            raise RuntimeError(f"codec supports hidden size 2048 or 4096, model has {d}")
        _D[0] = int(d)
        _ADDNORM_NW[0] = 4 if (int(d) == 4096 and torch.cuda.get_device_capability()[0] == 9) else 8

    def _wpt(bits):
        return _wpt_k(bits, _D[0])

    # AFD_CODEC_BASELINE=deepep_fp8: DeepEP's functions, imported from the byte-identical copy of deep_ep/utils/math.py
    if _BASELINE == "deepep_fp8":
        import importlib.util as _ilu
        _de_spec = _ilu.spec_from_file_location(
            "deepep_math", os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party", "deepep_math.py"))
        _DEM = _ilu.module_from_spec(_de_spec)
        _de_spec.loader.exec_module(_DEM)
        if _DEEPEP_MODE == "eager":
            _DE_CAST = _DEM.per_token_cast_to_fp8._torchdynamo_orig_callable
            _DE_BACK = _DEM.per_token_cast_back._torchdynamo_orig_callable
        else:
            _DE_CAST, _DE_BACK = _DEM.per_token_cast_to_fp8, _DEM.per_token_cast_back

    def _wire_words(bits):
        # int32 words per token on the wire: payload + scales. Riptide: wpt payload words + 1 fp32 scale.
        # deepep_fp8: d fp8 bytes (d/4 words) + d/128 fp32 scales.
        if _BASELINE == "deepep_fp8":
            return _D[0] // 4 + _D[0] // 128
        return _wpt(bits) + 1

    def _decode(*a, **k):
        k.setdefault("d", _D[0])
        return _decode_k(*a, **k)
    import g_kernels as _GK
    import triton as _triton
    from triton import knobs as _knobs

    # Hadamard matrices cached per device index
    _HM: dict = {}

    def _hm(device):
        idx = device.index
        v = _HM.get(idx)
        if v is None:
            v = _HM[idx] = _GK.hmats(f"cuda:{idx}", _D[0])
        return v

    # Triton kernels launched through a cached compiled-kernel handle. The first call with a
    # given key goes through Triton's JIT launcher (compiles if needed, launches, returns the CompiledKernel); later calls
    # call CompiledKernel.run directly, as JITFunction.run does after its cache lookup (triton/runtime/jit.py:695-746), so
    # the binder, specialization key and cache lookup are skipped. The key covers what the JIT specializes on: every int
    # argument's value (batch size and constexprs), each tensor's dtype and 16-byte alignment, None pointers, num_warps.
    _KH: dict = {}
    _KNAMES: dict = {}
    _DRV = _triton.runtime.driver.active

    def _launch(fn, grid0, kw, nw):
        names = _KNAMES.get(fn)
        if names is None:
            names = _KNAMES[fn] = list(fn.arg_names)
        vals = [kw[n] for n in names]
        key = (fn, nw, tuple(None if v is None else ((v.dtype, v.data_ptr() % 16 == 0) if isinstance(v, torch.Tensor)
                                                     else (v if isinstance(v, int) else type(v))) for v in vals))
        k = _KH.get(key)
        if k is None:
            _KH[key] = fn[(grid0,)](**kw, num_warps=nw)
            return
        dev = _DRV.get_current_device()
        stream = _DRV.get_current_stream(dev)
        k.run(grid0, 1, 1, stream, k.function, k.packed_metadata, k.launch_metadata((grid0, 1, 1), stream, *vals),
              _knobs.runtime.launch_enter_hook, _knobs.runtime.launch_exit_hook, *vals)

    def _enc_launch(x, bits, P, S, B, BM, rotate):
        h128, h16 = _hm(x.device)
        _launch(_GK.enc_kernel, -(-B // BM), dict(X=x, H128=h128, H16=h16, P=P, S=S, B=B, BITS=bits, LAYOUT=1, BM=BM,
                                                   ROTATE=int(rotate), IS_BF16=int(x.dtype == torch.bfloat16), DM=_D[0]), 4)

    def _dec_launch(P, S, bits, B, out, BM, rotate):
        h128, h16 = _hm(out.device)
        _launch(_GK.dec_kernel, -(-B // BM), dict(P=P, S=S, H128=h128, H16=h16, Y=out, B=B, BITS=bits, LAYOUT=1, BM=BM,
                                                   ROTATE=int(rotate), DM=_D[0]), 4)

    def _addnorm_launch(B, bm, Hs, Aa, G, R, X, P, S, h128, h16, eps, ENC, DEC_A, BITS):
        _launch(_GK.add_rmsnorm_kernel, -(-B // bm), dict(Hs=Hs, Aa=Aa, G=G, R=R, X=X, P=P, S=S, H128=h128, H16=h16, B=B,
                                                           eps=eps, ENC=ENC, DEC_A=DEC_A, BITS=BITS, LAYOUT=1, BM=bm,
                                                           DM=_D[0]), _ADDNORM_NW[0])
    from afd_plugin.connectors.gpu import p2p as _p2p
    from vllm.v1.worker.ubatching import dbo_current_ubatch_id, dbo_enabled
    from afd_plugin.connectors.gpu.p2p import P2pNcclAFDConnector
    from afd_plugin.connectors.metadata import AFDTransferContext, AFDTransferMetadata, AFDA2FTransferPayload

    _WIRE: dict = {}  # (kind, comm_id, peer, slot) -> int32 tensor, fixed size
    _NUM_LAYERS = [None]  # hf_config.num_hidden_layers, set at connector init
    _ROLE = ["?"]  # set at init: "attention" or "ffn"

    def _resolve_slot(slot):
        if _SLOT_MODE == "dbo" and dbo_enabled():
            return dbo_current_ubatch_id()
        return slot

    # wire views cached per (direction, communicator, peer, slot, batch, bits); the buffers are
    # allocated once at init and never replaced, so the views stay valid. The send callable (side stream) is cached with
    # the views it sends, once per destination and view.
    _WV: dict = {}
    _SENDFN: dict = {}

    def _wire_view(kind, comm_id, peer, slot, B, bits):
        k = (kind, comm_id, peer, slot, B, bits)
        v = _WV.get(k)
        if v is None:
            v = _WV[k] = _wire_view_uncached(kind, comm_id, peer, slot, B, bits)
        return v

    def _send_fn(comm_id, dst, slot, B, bits, w):
        k = (comm_id, dst, slot, B, bits)
        f = _SENDFN.get(k)
        if f is None:
            c = _comm(comm_id)
            f = _SENDFN[k] = (lambda st, _c=c, _w=w, _d=dst: _c.send(_w, _d, stream=st))
        return f

    def _wire_view_uncached(kind, comm_id, peer, slot, B, bits):
        buf = _WIRE.get((kind, comm_id, peer, slot))
        if buf is None:
            raise RuntimeError(f"codec wire buffer {(kind, comm_id, peer, slot)} was not allocated at init")
        if _BASELINE == "deepep_fp8":
            # [B*d fp8 bytes as B*d/4 int32 words | B*d/128 fp32 scales]; P viewed as fp8 [B, d], S as fp32 [B, d/128]
            pw, nw = B * (_D[0] // 4), B * _wire_words(bits)
            if nw > buf.numel():
                raise RuntimeError(f"codec batch {B} exceeds wire buffer capacity {buf.numel() // _wire_words(bits)} tokens")
            w = buf[:nw]
            return w, w[:pw], w[pw:].view(torch.float32)
        wpt = _wpt(bits)
        n = B * (wpt + 1)
        if n > buf.numel():
            raise RuntimeError(f"codec batch {B} exceeds wire buffer capacity {buf.numel() // (wpt + 1)} tokens")
        w = buf[:n]
        return w, w[: B * wpt], w[B * wpt :].view(torch.float32)

    _GD = [None]            # float64 [64, 8, 4] on this process's GPU, allocated at init
    _gd_last_send = [-1]    # attention: layer of the most recent send (the recv that follows is its return)
    _gd_seq = [0]           # FFN: recv sequence number within one _ffn_forward
    _gd_pycalls = [0]       # op calls that ran Python outside capture (0 in a step => it was a replay)

    def _gd_send(layer, x, w, S, B):
        if _ROLE[0] == "attention":
            key = layer
            _gd_last_send[0] = layer
        else:
            key = _gd_seq[0] - 1
        g, n = _GD[0], min(B, 4)
        if g is None or not 0 <= key < g.shape[0]:
            return
        g[key, 0, :n].copy_(x[:n].float().norm(dim=1))
        g[key, 1, :n].copy_(S[:n])
        g[key, 2, 0].copy_(w.double().sum())
        g[key, 6, 0].fill_(B)
        g[key, 7, 0].fill_(layer)

    def _gd_recv(out, w, S, B):
        if _ROLE[0] == "attention":
            key = _gd_last_send[0]
        else:
            key = _gd_seq[0]
            _gd_seq[0] += 1
        g, n = _GD[0], min(B, 4)
        if g is None or not 0 <= key < g.shape[0]:
            return
        g[key, 3, :n].copy_(S[:n])
        g[key, 4, 0].copy_(w.double().sum())
        g[key, 5, :n].copy_(out[:n].float().norm(dim=1))
        g[key, 6, 1].fill_(B)

    _dbg_n = [0]

    def _dbg_op(op, layer, B, slot):
        if not _DBG_OPS or _dbg_n[0] >= 3000:
            return
        _dbg_n[0] += 1
        import datetime
        import threading
        try:
            ub = dbo_current_ubatch_id() if dbo_enabled() else None
        except Exception:
            ub = "?"
        print(f"[afd-op] {datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]} role={_ROLE[0]} pid={os.getpid()} "
              f"thread={threading.current_thread().name} n={_dbg_n[0]} op={op} layer={layer} B={B} slot={slot} "
              f"ubatch={ub} capturing={torch.cuda.is_current_stream_capturing()}", flush=True)

    if not _DBG_OPS:   # no-op when the debug log is off (no env / counter checks per call)
        def _dbg_op(op, layer, B, slot):
            return None

    def _comm(comm_id):
        c = _p2p._AFD_COMMUNICATORS.get(comm_id)
        if c is None:
            raise RuntimeError(f"AFD communicator id {comm_id} is not registered")
        return c

    if _CKSUM:
        import queue
        import threading

        _ck_count = {"send": 0, "recv": 0, "probe": 0}
        _ck_q: "queue.Queue" = queue.Queue()

        def _ck_printer():
            while True:
                ev, vals, meta = _ck_q.get()
                ev.synchronize()
                s1, s2 = int(vals[0].item()), int(vals[1].item())
                extra = "".join(f" {k}={v.item():.4e}" for k, v in vals[2:])
                print(f"[afd-cksum] {meta} sum={s1} wsum={s2}{extra}", flush=True)

        threading.Thread(target=_ck_printer, name="afd-cksum", daemon=True).start()

        _ck_armed = [not _CKSUM_ARM]

        def _ck_take(op, B):
            if _ck_count[op] >= _CKSUM_CALLS or torch.cuda.is_current_stream_capturing():
                return None
            if not _ck_armed[0]:
                if not os.path.exists(_CKSUM_ARM):
                    return None
                _ck_armed[0] = True
            if _CKSUM_MAXTOK and B > _CKSUM_MAXTOK:
                return None
            _ck_count[op] += 1
            return _ck_count[op]

        def _ck_submit(op, call, w, direction, layer, slot_arg, slot, B, extra=(), note=""):
            # extra: (name, 0-dim GPU tensor) pairs, printed after the checksum
            w = w.contiguous().reshape(-1)
            if w.dtype in (torch.bfloat16, torch.float16):
                w = w.view(torch.int16)
            w64 = w.to(torch.int64)
            idx = torch.arange(w64.numel(), device=w.device, dtype=torch.int64)
            vals = [w64.sum(), (w64 * idx).sum(), *extra]
            ev = torch.cuda.Event()
            ev.record()
            meta = (f"role={_ROLE[0]} pid={os.getpid()} op={op} call={call} dir={direction} layer={layer} "
                    f"slot_arg={slot_arg} slot_used={slot} dbo_split={dbo_enabled()} "
                    f"ubatch={dbo_current_ubatch_id()} tokens={B} words={w.numel()}{note}")
            _ck_q.put((ev, vals, meta))

    def _direction(op):
        # attention sends a2f and receives f2a; FFN the reverse
        return ("a2f" if op == "send" else "f2a") if _ROLE[0] == "attention" else ("f2a" if op == "send" else "a2f")

    def tangra_encode_send_impl(hidden_states: torch.Tensor, bits: int, dst: int, comm_id: int, slot: int,
                               layer: int) -> None:
        if hidden_states.shape[-1] != _D[0]:
            raise RuntimeError(f"codec set up for hidden_size {_D[0]}, got {hidden_states.shape[-1]}")
        bits = _bits_send(bits)
        B = hidden_states.shape[0]
        slot_used = _resolve_slot(slot)
        _dbg_op("encode_send", layer, B, slot_used)
        w, P, S = _wire_view("send", comm_id, dst, slot_used, B, bits)
        if _BASELINE == "deepep_fp8":
            # DeepEP per_token_cast_to_fp8 (as released): fp8 [B, d], fp32 scales [B, d/128]; copied into the wire
            q, s = _DE_CAST(hidden_states)
            P.view(torch.float8_e4m3fn).view(B, _D[0]).copy_(q)
            S.view(B, _D[0] // 128).copy_(s)
            _SS.send(_send_fn(comm_id, dst, slot_used, B, bits, w), hidden_states.device)
            return
        d = _bm_for(B)
        bm = d["e"] if d else _ENC_BM
        scrub = _SCRUB or bm > 1
        src = torch.nan_to_num(hidden_states, nan=0.0, posinf=0.0, neginf=0.0) if scrub else hidden_states
        _enc_launch(src, bits, P, S, B, bm, _ROTATE)
        if _CKSUM and (call := _ck_take("send", B)) is not None:
            x = src.float()
            xhat = _decode(P, S, bits, B, out=torch.empty_like(hidden_states), dtype=hidden_states.dtype,
                           rotate=_ROTATE).float()
            rel = (xhat - x).norm() / x.norm().clamp_min(1e-30)
            note = (f" in_shape={'x'.join(map(str, hidden_states.shape))}"
                    f" in_stride={','.join(map(str, hidden_states.stride()))}"
                    f" in_offset={hidden_states.storage_offset()} in_contig={hidden_states.is_contiguous()}")
            _ck_submit("send", call, w, _direction("send"), layer, slot, slot_used, B,
                       extra=(("rel_err", rel), ("in_norm", x.norm())), note=note)
        if _GDEBUG:
            if not torch.cuda.is_current_stream_capturing():
                _gd_pycalls[0] += 1
            _gd_send(layer, hidden_states, w, S, B)
        # attention role: side-stream send (tangra/afd/afd_side_stream.py); FFN role: current stream
        _SS.send(_send_fn(comm_id, dst, slot_used, B, bits, w), hidden_states.device)

    def tangra_encode_send_fake(hidden_states: torch.Tensor, bits: int, dst: int, comm_id: int, slot: int,
                               layer: int) -> None:
        pass

    def _scrub_payload16(P, bits, bm, rot):
        # Mode-0 return-decode scrub: mirrors the
        # encode rule above (scrub = _SCRUB or bm > 1). A BITS=16 payload is bf16 and goes straight into the kernel's
        # _had, whose outer stage is a dot with kron(I_BM, H_NB): with BM > 1, 0 x NaN carries a NaN graph-padding row
        # into its tile partner (first real-row NaN: attn_res_ret, 128 rows, rows 126/127, decode BM=2 from the table).
        # Real rows are finite, so zeroing non-finite payload values changes only padding rows. BITS < 16 payloads are
        # packed integers (dequantized per row after _had): no cross-row path, untouched. No rotation: no _had, untouched.
        if bits == 16 and rot and (_SCRUB or bm > 1):
            torch.nan_to_num_(P.view(torch.bfloat16), nan=0.0, posinf=0.0, neginf=0.0)

    def tangra_recv_decode_impl(out: torch.Tensor, bits: int, src: int, comm_id: int, slot: int, layer: int) -> None:
        bits = _bits_recv(bits)
        B = out.shape[0]
        slot_used = _resolve_slot(slot)
        _dbg_op("recv_decode", layer, B, slot_used)
        w, P, S = _wire_view("recv", comm_id, src, slot_used, B, bits)
        _SS.join_before_recv(out.device)     # attention role: wait for this ubatch's side-stream send first
        _comm(comm_id).recv(w, src, stream=torch.cuda.current_stream(out.device))
        if _BASELINE == "deepep_fp8":
            # DeepEP per_token_cast_back (as released): x = fp8 * scale per 128-channel block -> bf16; on the FFN this
            # is the input of the router and the experts
            out.copy_(_DE_BACK(P.view(torch.float8_e4m3fn).view(B, _D[0]), S.view(B, _D[0] // 128)))
            return
        call = _ck_take("recv", B) if _CKSUM else None
        if call is not None:
            _ck_submit("recv", call, w, _direction("recv"), layer, slot, slot_used, B)
        rot = _ROTATE and not (_FOLD and _ROLE[0] == "ffn")
        d = _bm_for(B)
        bm = (d["d"] if rot else d["n"]) if d else 4
        _scrub_payload16(P, bits, bm, rot)
        _dec_launch(P, S, bits, B, out, bm, rot)
        if _GDEBUG:
            _gd_recv(out, w, S, B)
        if call is not None and (_PROBE or _CKSUM_ARM):
            _ck_submit("dec", call, out, _direction("recv"), layer, slot, slot_used, B,
                       extra=(("out_norm", out.float().norm()),))

    def tangra_recv_decode_fake(out: torch.Tensor, bits: int, src: int, comm_id: int, slot: int, layer: int) -> None:
        pass

    def tangra_recv_decode_new_impl(like: torch.Tensor, bits: int, src: int, comm_id: int, slot: int,
                                   layer: int) -> torch.Tensor:
        out = torch.empty_like(like)
        tangra_recv_decode_impl(out, bits, src, comm_id, slot, layer)
        return out

    def tangra_recv_decode_new_fake(like: torch.Tensor, bits: int, src: int, comm_id: int, slot: int,
                                   layer: int) -> torch.Tensor:
        return torch.empty_like(like)

    def tangra_probe_impl(t: torch.Tensor, tag: int) -> None:
        if _CKSUM and (call := _ck_take("probe", t.shape[0])) is not None:
            _ck_submit("probe", call, t, _direction("recv"), tag, -1, -1, t.shape[0])

    def tangra_probe_fake(t: torch.Tensor, tag: int) -> None:
        pass

    # ---- G2c stage 2 (AFD_CODEC_FUSE_ATTN): attention-side fused ops, codec add_rmsnorm_kernel ----
    # Forward: residual <- h + residual (bf16), x = RMSNorm(residual) * w, x encoded straight into the wire, sent.
    # Return: wire received, decoded inside the NEXT layer's add+RMSNorm: residual <- decode(wire) + residual,
    # returns x = RMSNorm(residual) * w. Differences vs vLLM's fused_add_rms_norm (vllm/ir/ops/layernorm.py:40):
    # the codec kernel takes the variance of the bf16-rounded sum, vLLM of the fp32 sum (<= ~2^-8 relative per
    # element inside the mean). Encode tiles: BM=1 for B <= 256 (graph padding rows may hold NaN; one row per
    # program never mixes rows), BM=2 above (prefill only, no padding rows). Decode tiles: from the BM
    # table if set (row-safe at any BM), else 1.
    def _fuse_enc_bm(B):
        # Fix: BM=1 at every B. BM=2 above 256 assumed "prefill only, no padding rows", which holds
        # only while max_num_batched_tokens <= 256. With --max-num-batched-tokens 2048, DP padding gives eager steps
        # above 256 tokens WITH padding rows; a 2-row tile mixes a padding row into a real row. The fused
        # kernel has no scrub, so stay at one row per program. Not the cause of the budget-2048 FFN crash (that was
        # the unlocked FFN workspace; see afd_ffn_ws_lock.py).
        return 1

    def _fuse_dec_bm(B):
        d = _bm_for(B)
        return d["d"] if d else 1

    def tangra_addnorm_encode_send_impl(h: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float,
                                       bits: int, dst: int, comm_id: int, slot: int, layer: int) -> None:
        bits = _bits_send(bits)
        B = h.shape[0]
        slot_used = _resolve_slot(slot)
        _dbg_op("addnorm_encode_send", layer, B, slot_used)
        w, P, S = _wire_view("send", comm_id, dst, slot_used, B, bits)
        h128, h16 = _hm(h.device)
        bm = _fuse_enc_bm(B)
        _addnorm_launch(B, bm, h, residual, weight, residual, None, P, S, h128, h16, eps, 1, 0, bits)
        if _GDEBUG:
            if not torch.cuda.is_current_stream_capturing():
                _gd_pycalls[0] += 1
            _gd_send(layer, residual, w, S, B)   # stage 2 has no x tensor; ||residual|| logged instead
        _SS.send(_send_fn(comm_id, dst, slot_used, B, bits, w), h.device)

    def tangra_addnorm_encode_send_fake(h: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float,
                                       bits: int, dst: int, comm_id: int, slot: int, layer: int) -> None:
        pass

    def tangra_recv_decode_addnorm_impl(residual: torch.Tensor, weight: torch.Tensor, eps: float, bits: int,
                                       src: int, comm_id: int, slot: int, layer: int) -> torch.Tensor:
        bits = _bits_recv(bits)
        B = residual.shape[0]
        slot_used = _resolve_slot(slot)
        _dbg_op("recv_decode_addnorm", layer, B, slot_used)
        w, P, S = _wire_view("recv", comm_id, src, slot_used, B, bits)
        _SS.join_before_recv(residual.device)
        _comm(comm_id).recv(w, src, stream=torch.cuda.current_stream(residual.device))
        x = torch.empty_like(residual)
        h128, h16 = _hm(residual.device)
        bm = _fuse_dec_bm(B)
        _scrub_payload16(P, bits, bm, True)     # fused decode always rotates (_had in add_rmsnorm_kernel DEC_A=1)
        _addnorm_launch(B, bm, residual, None, weight, residual, x, P, S, h128, h16, eps, 0, 1, bits)
        if _GDEBUG:
            _gd_recv(x, w, S, B)
        return x

    def tangra_recv_decode_addnorm_fake(residual: torch.Tensor, weight: torch.Tensor, eps: float, bits: int,
                                       src: int, comm_id: int, slot: int, layer: int) -> torch.Tensor:
        return torch.empty_like(residual)

    def tangra_addnorm_bf16_impl(a: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        # residual <- a + residual (bf16), returns x = RMSNorm(residual) * weight; codec kernel baseline mode
        B = residual.shape[0]
        x = torch.empty_like(residual)
        h128, h16 = _hm(residual.device)
        bm = _fuse_enc_bm(B)
        _addnorm_launch(B, bm, residual, a, weight, residual, x, None, None, h128, h16, eps, 0, 0, 8)
        return x

    def tangra_addnorm_bf16_fake(a: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        return torch.empty_like(residual)

    # Same registration helper and mutates_args convention as the plugin's
    # afd_p2p_send (declares its input mutated so the op is never
    # dead-code-eliminated) / afd_p2p_recv (mutates its output buffer).
    for _name, _impl, _mut, _fake in (
        ("tangra_encode_send", tangra_encode_send_impl, ["hidden_states"], tangra_encode_send_fake),
        ("tangra_recv_decode", tangra_recv_decode_impl, ["out"], tangra_recv_decode_fake),
        ("tangra_recv_decode_new", tangra_recv_decode_new_impl, [], tangra_recv_decode_new_fake),
        ("tangra_probe", tangra_probe_impl, ["t"], tangra_probe_fake),
        ("tangra_addnorm_encode_send", tangra_addnorm_encode_send_impl, ["residual"], tangra_addnorm_encode_send_fake),
        ("tangra_recv_decode_addnorm", tangra_recv_decode_addnorm_impl, ["residual"], tangra_recv_decode_addnorm_fake),
        ("tangra_addnorm_bf16", tangra_addnorm_bf16_impl, ["residual"], tangra_addnorm_bf16_fake),
    ):
        if not hasattr(torch.ops.vllm, _name):
            direct_register_custom_op(op_name=_name, op_func=_impl, mutates_args=_mut, fake_impl=_fake)

    def _klaunch_selfcheck(device, bits_used, fused_attention):
        """the cached-handle launches (_enc_launch, _dec_launch, _addnorm_launch) must give the same bytes as the JIT
        path (g_kernels encode / decode, add_rmsnorm_kernel[grid]) -- second call of each key, i.e. through the cached handle.
        Raises on any difference (the server then fails to start)."""
        n = 0
        gw = torch.ones(_D[0], dtype=torch.bfloat16, device=device)
        for b in bits_used:
            wp = _wpt(b)
            for B in (1, 16, 48, 130):
                x = torch.randn(B, _D[0], dtype=torch.bfloat16, device=device)
                for bm in (1, 2, 4):
                    if bm * _D[0] // 128 > 128:
                        continue
                    ref = torch.zeros(B * (wp + 1), dtype=torch.int32, device=device)
                    rP, rS = ref[: B * wp], ref[B * wp:].view(torch.float32)
                    _encode(x, b, out=(ref, rP, rS), BM=bm, rotate=_ROTATE)
                    yref = _decode(rP, rS, b, B, out=torch.empty_like(x), dtype=torch.bfloat16, BM=bm, rotate=_ROTATE)
                    for rep in (0, 1):
                        t = torch.zeros_like(ref)
                        _enc_launch(x, b, t[: B * wp], t[B * wp:].view(torch.float32), B, bm, _ROTATE)
                        y = torch.empty_like(x)
                        _dec_launch(rP, rS, b, B, y, bm, _ROTATE)
                        if rep == 1 and not (torch.equal(t, ref) and torch.equal(y, yref)):
                            raise RuntimeError(f"cached-handle launch differs from the JIT path: encode/decode bits={b} B={B} BM={bm}")
                    n += 2
                if not fused_attention:
                    continue
                h128, h16 = _hm(device)
                for bm in (1, 2):
                    r0 = torch.randn(B, _D[0], dtype=torch.bfloat16, device=device)
                    ref = torch.zeros(B * (wp + 1), dtype=torch.int32, device=device)
                    rP, rS = ref[: B * wp], ref[B * wp:].view(torch.float32)
                    rr = r0.clone()
                    _GK.add_rmsnorm_kernel[(-(-B // bm),)](x, rr, gw, rr, None, rP, rS, h128, h16, B, 1e-6, ENC=1, DEC_A=0,
                                                          BITS=b, LAYOUT=1, BM=bm, DM=_D[0], num_warps=_ADDNORM_NW[0])
                    rd = r0.clone(); xd = torch.empty_like(x)
                    _GK.add_rmsnorm_kernel[(-(-B // bm),)](rd, None, gw, rd, xd, rP, rS, h128, h16, B, 1e-6, ENC=0, DEC_A=1,
                                                          BITS=b, LAYOUT=1, BM=bm, DM=_D[0], num_warps=_ADDNORM_NW[0])
                    for rep in (0, 1):
                        t = torch.zeros_like(ref); tr = r0.clone()
                        _addnorm_launch(B, bm, x, tr, gw, tr, None, t[: B * wp], t[B * wp:].view(torch.float32), h128, h16,
                                        1e-6, 1, 0, b)
                        td = r0.clone(); tx = torch.empty_like(x)
                        _addnorm_launch(B, bm, td, None, gw, td, tx, rP, rS, h128, h16, 1e-6, 0, 1, b)
                        if rep == 1 and not (torch.equal(t, ref) and torch.equal(tr, rr) and torch.equal(td, rd)
                                             and torch.equal(tx, xd)):
                            raise RuntimeError(f"cached-handle launch differs from the JIT path: add_rmsnorm bits={b} B={B} BM={bm}")
                    n += 2
        torch.cuda.synchronize(device)
        print(f"[afd-klaunch] pid={os.getpid()} self-check PASS: {n} kernel pairs bitwise equal (JIT vs cached handle), "
              f"bits={list(bits_used)} hidden={_D[0]} fused_attention={fused_attention} addnorm_num_warps={_ADDNORM_NW[0]}", flush=True)

    def _baseline_warmup(device):
        # Run DeepEP's cast and cast-back at every warm-up size before any CUDA-graph capture (compiled mode: Dynamo /
        # Inductor compile here, not during capture) and check the round trip on random BF16 rows. Prints one line.
        worst = 0.0
        for B in _WARMUP_SIZES:
            x = torch.randn(B, _D[0], dtype=torch.bfloat16, device=device)
            q, s = _DE_CAST(x)
            if q.dtype != torch.float8_e4m3fn or tuple(q.shape) != (B, _D[0]) or tuple(s.shape) != (B, _D[0] // 128) \
                    or s.dtype != torch.float32:
                raise RuntimeError(f"deepep_fp8: unexpected cast output {q.dtype} {tuple(q.shape)} {s.dtype} {tuple(s.shape)}")
            y = _DE_BACK(q, s)
            rel = ((y.float() - x.float()).norm() / x.float().norm()).item()
            worst = max(worst, rel)
        torch.cuda.synchronize(device)
        if not worst < 0.05:
            raise RuntimeError(f"deepep_fp8 round-trip self-check FAILED: worst relative L2 error {worst:.4f}")
        print(f"[afd-baseline] pid={os.getpid()} deepep_fp8 mode={_DEEPEP_MODE} self-check PASS: worst rel L2 err "
              f"{worst:.4f} over B={_WARMUP_SIZES} hidden={_D[0]}", flush=True)

    # ---- allocate fixed buffers + warm up, once, after the connector's own init ----
    _orig_init_afd_connector = P2pNcclAFDConnector.init_afd_connector

    def _codec_init_afd_connector(self):
        already = self.is_initialized
        _orig_init_afd_connector(self)
        if already:
            return
        _ROLE[0] = self.afd_config.role
        _mc = self.vllm_config.model_config
        _NUM_LAYERS[0] = int(getattr(_mc, "hf_text_config", _mc.hf_config).num_hidden_layers)
        _set_hidden(int(getattr(_mc, "hf_text_config", _mc.hf_config).hidden_size))
        device = torch.device("cuda", self.local_rank)
        # AFD_CODEC_MEMLOG=1: GPU memory the codec adds on this rank -- torch allocator
        # (allocated / reserved) and driver free memory (cudaMemGetInfo; includes Triton modules, NCCL) before the codec's
        # buffers, warm-up and self-check, and after them. Printed once per rank as one [afd-codec-mem] line.
        if os.environ.get("AFD_CODEC_MEMLOG") == "1":
            torch.cuda.synchronize(device)
            _mem0 = (torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device), torch.cuda.mem_get_info(device)[0])
        max_tokens = int(self.vllm_config.scheduler_config.max_num_batched_tokens)
        _bits_used = sorted({b for b in (BITS_FWD, BITS_RET) if b > 0} | (set(_RC.all_bits()) if _RC.ENABLED else set()))
        wire_len = max_tokens * max(_wire_words(b) for b in _bits_used)   # sized for the wider direction
        if self.afd_config.role == "attention":
            peers = [("send", self.a2e_comm_id, 0), ("recv", self.e2a_comm_id, 0)]
        else:
            peers = [(k, cid, p) for p in range(1, self.group_size)
                     for k, cid in (("recv", self.a2e_comm_id), ("send", self.e2a_comm_id))]
        with torch.cuda.device(device):
            for kind, cid, peer in peers:
                for slot in range(_NUM_SLOTS):
                    _WIRE[(kind, cid, peer, slot)] = torch.empty(wire_len, dtype=torch.int32, device=device)
            if _BASELINE:
                _baseline_warmup(device)
            wbuf = torch.empty(max(_WARMUP_SIZES) * (max(_wpt(b) for b in _bits_used) + 1), dtype=torch.int32,
                               device=device)
            for b in (() if _BASELINE else _bits_used):   # Riptide kernel warm-up; not used by a baseline codec
                for B in _WARMUP_SIZES:
                    x = torch.randn(B, _D[0], dtype=torch.bfloat16, device=device)
                    w = wbuf[: B * (_wpt(b) + 1)]
                    P, S = w[: B * _wpt(b)], w[B * _wpt(b) :].view(torch.float32)
                    # compile every tile variant this process can use (table + defaults) before any graph capture
                    for bm in sorted({_ENC_BM, 4} | {v for _, dd in _BM_TABLE for k, v in dd.items() if k != "scrub"}):
                        _encode(x, b, out=(w, P, S), BM=bm, rotate=_ROTATE)
                        _decode(P, S, b, B, out=torch.empty_like(x), dtype=torch.bfloat16, BM=bm, rotate=_ROTATE)
                        if _FOLD and self.afd_config.role == "ffn":
                            _decode(P, S, b, B, out=torch.empty_like(x), dtype=torch.bfloat16, rotate=False, BM=bm)
            if _FUSE_ATTN and self.afd_config.role == "attention":
                h128, h16 = _GK.hmats(f"cuda:{device.index}", _D[0])
                # norm weight: bf16 (vLLM RMSNorm: DeepSeek, Qwen3) or fp32 w+1 (GemmaRMSNorm: Qwen3.5/3.6)
                for gw, B in ((torch.ones(_D[0], dtype=dt, device=device), B) for dt in (torch.bfloat16, torch.float32)
                              for B in _WARMUP_SIZES):
                    x = torch.randn(B, _D[0], dtype=torch.bfloat16, device=device)
                    r = torch.randn(B, _D[0], dtype=torch.bfloat16, device=device)
                    _pairs = ([(b, e) for b in _bits_used for e in (1, 0)] if _RC.ENABLED
                              else [(BITS_FWD, 1), (BITS_RET, 0)])
                    if not _CODE_RETURN:    # forward-only fused path: baseline-mode add+RMSNorm (tangra_addnorm_bf16)
                        for bm in (1, 2):
                            _GK.add_rmsnorm_kernel[(-(-B // bm),)](r, x, gw, r, torch.empty_like(x), None, None, h128,
                                                                  h16, B, 1e-6, ENC=0, DEC_A=0, BITS=8, LAYOUT=1, BM=bm,
                                                                  DM=_D[0], num_warps=_ADDNORM_NW[0])
                    _pairs = [(b, e) for b, e in _pairs if b > 0]
                    for b, enc in _pairs:   # fused encode uses the forward width, decode the return width
                        w = wbuf[: B * (_wpt(b) + 1)]
                        P, S = w[: B * _wpt(b)], w[B * _wpt(b) :].view(torch.float32)
                        for bm in sorted({1, 2} | {dd.get("d", 1) for _, dd in _BM_TABLE}):
                            if enc:
                                _GK.add_rmsnorm_kernel[(-(-B // bm),)](x, r, gw, r, None, P, S, h128, h16, B, 1e-6, ENC=1,
                                                                      DEC_A=0, BITS=b, LAYOUT=1, BM=bm, DM=_D[0], num_warps=_ADDNORM_NW[0])
                            else:
                                _GK.add_rmsnorm_kernel[(-(-B // bm),)](r, None, gw, r, x, P, S, h128, h16, B, 1e-6, ENC=0,
                                                                      DEC_A=1, BITS=b, LAYOUT=1, BM=bm, DM=_D[0], num_warps=_ADDNORM_NW[0])
            torch.cuda.synchronize(device)
            if not _BASELINE:
                _klaunch_selfcheck(device, _bits_used, _FUSE_ATTN and self.afd_config.role == "attention")
            if _GDEBUG and _GD[0] is None:
                _GD[0] = torch.zeros(64, 8, 4, dtype=torch.float64, device=device)
                _install_gd_hooks()
        mine = [b for k, b in _WIRE.items() if k[1] in (self.a2e_comm_id, self.e2a_comm_id)]
        _log_install(self, max_tokens, len(mine), sum(b.numel() * b.element_size() for b in mine))
        if os.environ.get("AFD_CODEC_MEMLOG") == "1":
            torch.cuda.synchronize(device)
            _m1 = (torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device), torch.cuda.mem_get_info(device)[0])
            _wb = sum(b.numel() * b.element_size() for b in mine)
            print(f"[afd-codec-mem] pid={os.getpid()} role={self.afd_config.role} rank={self.local_rank} bits={_bits_used} "
                  f"max_tokens={max_tokens} wire_MiB={_wb / 2**20:.1f} allocated_MiB={_mem0[0] / 2**20:.1f}->{_m1[0] / 2**20:.1f} "
                  f"(+{(_m1[0] - _mem0[0]) / 2**20:.1f}) reserved_MiB={_mem0[1] / 2**20:.1f}->{_m1[1] / 2**20:.1f} "
                  f"(+{(_m1[1] - _mem0[1]) / 2**20:.1f}) driver_used_delta_MiB=+{(_mem0[2] - _m1[2]) / 2**20:.1f}", flush=True)

    P2pNcclAFDConnector.init_afd_connector = _codec_init_afd_connector

    # ---- attention side ----
    _orig_send_attn_output = P2pNcclAFDConnector.send_attn_output
    _orig_recv_ffn_output = P2pNcclAFDConnector.recv_ffn_output

    def _codec_send_attn_output(self, hidden_states, context, **kwargs):
        if kwargs or not _CODE_FORWARD:
            return _orig_send_attn_output(self, hidden_states, context, **kwargs)
        metadata = context.metadata
        if not torch.compiler.is_compiling() and not metadata.validate_tensor_shape(tuple(hidden_states.shape)):
            raise ValueError(f"hidden_states shape {hidden_states.shape!r} does not match AFD metadata")
        torch.ops.vllm.tangra_encode_send(hidden_states, BITS_FWD, 0, self.a2e_comm_id, metadata.stage_idx,
                                         metadata.layer_idx)

    def _codec_recv_ffn_output(self, ref_tensor, ubatch_idx=0, **kwargs):
        if kwargs or not _CODE_RETURN:
            return _orig_recv_ffn_output(self, ref_tensor, ubatch_idx=ubatch_idx, **kwargs)
        if _RECV_FUNCTIONAL:
            out = torch.ops.vllm.tangra_recv_decode_new(ref_tensor, BITS_RET, 0, self.e2a_comm_id, ubatch_idx, -1)
        else:
            torch.ops.vllm.tangra_recv_decode(ref_tensor, BITS_RET, 0, self.e2a_comm_id, ubatch_idx, -1)
            out = ref_tensor
        if _PROBE:
            torch.ops.vllm.tangra_probe(out, -1)
        return out

    P2pNcclAFDConnector.send_attn_output = _codec_send_attn_output
    P2pNcclAFDConnector.recv_ffn_output = _codec_recv_ffn_output

    # ---- FFN side ----
    _orig_recv_attn_output = P2pNcclAFDConnector.recv_attn_output
    _orig_send_ffn_output = P2pNcclAFDConnector.send_ffn_output

    def _codec_recv_attn_output(self, ubatch_idx=0, **kwargs):
        if kwargs.get("routing_spec") is not None or kwargs.get("recv_input_ids", False) or not _CODE_FORWARD:
            return _orig_recv_attn_output(self, ubatch_idx=ubatch_idx, **kwargs)
        hidden_states_list, seq_lens = [], []
        for src in range(1, self.group_size):
            md = self._recv_attn_tensor_metadata_list.get((ubatch_idx, src), self.tensor_metadata_list[ubatch_idx])
            out = None
            if _FFN_PREALLOC and not self.vllm_config.model_config.enforce_eager:
                out = self._recv_attn_buffers.get((ubatch_idx, src, tuple(md.size)))
            if out is None:
                out = torch.empty(tuple(md.size), dtype=md.dtype, device=md.device)
            torch.ops.vllm.tangra_recv_decode(out, BITS_FWD, src, self.a2e_comm_id, ubatch_idx, -1)
            hidden_states_list.append(out)
            seq_lens.append(md.size[0])
        if not hidden_states_list:
            raise RuntimeError("P2P FFN rank has no Attention peers")
        hidden_states = torch.cat(hidden_states_list, dim=0) if len(hidden_states_list) > 1 else hidden_states_list[0]
        metadata = AFDTransferMetadata.create_ffn_metadata(layer_idx=0, stage_idx=ubatch_idx, seq_lens=seq_lens)
        return AFDA2FTransferPayload(
            hidden_states=hidden_states,
            context=AFDTransferContext(metadata=metadata),
            router_logits=None,
            input_ids=None,
        )

    def _codec_send_ffn_output(self, ffn_output, context, **kwargs):
        if not _CODE_RETURN:
            return _orig_send_ffn_output(self, ffn_output, context, **kwargs)
        metadata = context.metadata
        if not torch.compiler.is_compiling() and not metadata.validate_tensor_shape(tuple(ffn_output.shape)):
            raise ValueError(f"ffn_output shape {ffn_output.shape!r} does not match metadata")
        if self.ratio == 1:
            torch.ops.vllm.tangra_encode_send(ffn_output, BITS_RET, 1, self.e2a_comm_id, metadata.stage_idx,
                                             metadata.layer_idx)
            return
        split_sizes = metadata.seq_lens
        if len(split_sizes) != self.ratio:
            n = ffn_output.shape[0] // self.ratio
            split_sizes = [n] * self.ratio
        start = 0
        for dst, count in zip(range(1, self.group_size), split_sizes, strict=False):
            torch.ops.vllm.tangra_encode_send(ffn_output[start:start + count], BITS_RET, dst, self.e2a_comm_id,
                                             metadata.stage_idx, metadata.layer_idx)
            start += count

    P2pNcclAFDConnector.recv_attn_output = _codec_recv_attn_output
    P2pNcclAFDConnector.send_ffn_output = _codec_send_ffn_output

    # One-time install/allocation record, written from init (outside any capture).
    def _log_install(conn, max_tokens, n_buffers, n_bytes):
        log_dir = os.environ.get("AFD_CODEC_LOG_DIR")
        if not log_dir:
            return
        os.makedirs(log_dir, exist_ok=True)
        path = os.path.join(log_dir, f"codecinstall_{socket.gethostname()}_{os.getpid()}.log")
        with open(path, "w") as f:
            f.write(
                f"INSTALLED pid={os.getpid()} host={socket.gethostname()} role={conn.afd_config.role} "
                f"local_rank={conn.local_rank} bits={CODEC_BITS} bits_fwd={BITS_FWD} bits_ret={BITS_RET} baseline={_BASELINE or 'none'} deepep_mode={_DEEPEP_MODE if _BASELINE else 'na'} rotate={_ROTATE} direction={CODEC_DIRECTION} slot_mode={_SLOT_MODE} checksum={_CKSUM} "
                f"maxtok={_CKSUM_MAXTOK} arm={_CKSUM_ARM or None} scrub={_SCRUB} fold={_FOLD} fuse_attn={_FUSE_ATTN} enc_bm={_ENC_BM} bm_table={os.environ.get('AFD_CODEC_BM_TABLE') or None} probe={_PROBE} ffn_prealloc={_FFN_PREALLOC} recv_functional={_RECV_FUNCTIONAL} "
                f"max_tokens={max_tokens} wire_buffers={n_buffers} wire_bytes={n_bytes} "
                f"({n_bytes / 2**20:.2f} MiB) warmup_sizes={_WARMUP_SIZES}\n"
            )

    # ---- AFD_CODEC_GDEBUG: per-step dump of the replay-visible table ----
    # Installed from connector init (inside the worker, after the runner
    # modules are importable). Wraps the attention runner's execute_model (v1
    # and v2 classes; the first call prints which one is live) and the FFN
    # runner's execute_model / _ffn_forward. The dump syncs the GPU, which is
    # safe here: it runs after the step, outside any op and outside capture.
    def _install_gd_hooks():
        import functools
        from afd_plugin.v1.worker import ffn_model_runner as _ffnm

        state = {"steps": 0, "announced": False}

        def _dump(runner_cls, py_before, extra):
            if not (_CKSUM_ARM and os.path.exists(_CKSUM_ARM)) or state["steps"] >= _GDEBUG_STEPS:
                return
            state["steps"] += 1
            torch.cuda.synchronize()
            g = _GD[0].cpu()
            _GD[0].zero_()
            py = _gd_pycalls[0] - py_before
            head = (f"[afd-gd] role={_ROLE[0]} pid={os.getpid()} step={state['steps']} cls={runner_cls} "
                    f"python_op_calls={py} ({'replay' if py == 0 else 'python'}) {extra}")
            print(head, flush=True)
            f = lambda v: ",".join(f"{x:.4g}" for x in v)
            for k in range(g.shape[0]):
                if not g[k].any():
                    continue
                print(f"[afd-gd] role={_ROLE[0]} pid={os.getpid()} step={state['steps']} key={k} "
                      f"layer={int(g[k, 7, 0])} B_send={int(g[k, 6, 0])} B_recv={int(g[k, 6, 1])} "
                      f"send_norm={f(g[k, 0])} send_scale={f(g[k, 1])} send_wsum={g[k, 2, 0]:.0f} "
                      f"recv_scale={f(g[k, 3])} recv_wsum={g[k, 4, 0]:.0f} dec_norm={f(g[k, 5])}", flush=True)

        def _wrap_exec(cls, extra_fn):
            orig = cls.execute_model

            @functools.wraps(orig)
            def execute_model(self, *a, **kw):
                if not state["announced"]:
                    state["announced"] = True
                    print(f"[afd-gd] role={_ROLE[0]} pid={os.getpid()} live runner class={cls.__module__}.{cls.__name__}",
                          flush=True)
                before = _gd_pycalls[0]
                out = orig(self, *a, **kw)
                _dump(cls.__name__, before, extra_fn(self, kw))
                return out

            cls.execute_model = execute_model

        if _ROLE[0] == "attention":
            from afd_plugin.v1.worker import attention_model_runner as _am
            _wrap_exec(_am.AFDAttentionModelRunner, lambda s, kw: "")
            try:
                from afd_plugin.v1.worker import attention_model_runner_v2 as _am2
                _wrap_exec(_am2.AFDAttentionModelRunnerV2, lambda s, kw: "")
            except ImportError:
                pass
        else:
            _wrap_exec(_ffnm.GPUFFNModelRunner,
                       lambda s, kw: f"is_graph_replaying={kw.get('is_graph_replaying')} "
                                     f"graph_key={_ffnm.make_ffn_graph_key(kw['dp_metadata_list']) if kw.get('dp_metadata_list') else None}")
            orig_fwd = _ffnm.GPUFFNModelRunner._ffn_forward

            @functools.wraps(orig_fwd)
            def _ffn_forward(self, *a, **kw):
                _gd_seq[0] = 0
                return orig_fwd(self, *a, **kw)

            _ffnm.GPUFFNModelRunner._ffn_forward = _ffn_forward


    # ---- AFD_CODEC_FOLD: fold H into the FFN's input linears after the FFN model loads ----
    if _FOLD:
        import importlib.abc
        import importlib.util
        import math

        import g_kernels as _K

        def _fold_ffn_model(model):
            # Select by parameter name, not module type: in vLLM 0.26 FusedMoE is a factory returning a
            # runner, and w13_weight lives on a nested RoutedExperts module (fused_moe/layer.py:100,
            # routed_experts.py:44), so `mlp.experts.w13_weight` does not exist (a first version that
            # looked for it folded only 27 tensors). Consumers of the MoE input on the FFN, per layer:
            #   *.mlp.gate_up_proj.weight            dense MLP (layer 0)
            #   *.mlp.shared_experts.gate_up_proj.weight
            #   *.mlp.gate.weight                    router
            #   *w13_weight (under *.mlp.experts)    routed experts gate/up, [E_local, 2I, 2048]
            # Qwen3-MoE has no shared expert; Qwen3.5/3.6 (Qwen3NextSparseMoeBlock) names it
            #   *.mlp.shared_expert.gate_up_proj.weight and adds a sigmoid gate *.mlp.shared_expert_gate.weight
            #   [1, 2048] that also reads the MoE input (vllm/model_executor/models/qwen3_next.py:148).
            # Any other 2-D+ *.mlp.* parameter whose last dim is 2048 is a consumer we do not know: fail loudly.
            dev = next(model.parameters()).device
            routers = [p for n_, p in model.named_parameters()
                       if n_.endswith((".mlp.gate.weight", ".block_sparse_moe.gate.weight"))]
            if not routers:
                raise RuntimeError("AFD_CODEC_FOLD: no router weight found")
            _set_hidden(int(routers[0].shape[-1]))
            D = _D[0]
            H = _K.sylvester(D, dev).float() / math.sqrt(D)
            kinds = {"dense_gate_up": [], "shared_gate_up": [], "shared_gate": [], "router": [], "w13": []}
            other = []
            for name, p in model.named_parameters():
                if name.endswith((".mlp.shared_experts.gate_up_proj.weight", ".mlp.shared_expert.gate_up_proj.weight")):
                    kinds["shared_gate_up"].append((name, p))
                elif name.endswith(".mlp.shared_expert_gate.weight"):
                    kinds["shared_gate"].append((name, p))
                elif name.endswith(".mlp.gate_up_proj.weight"):
                    kinds["dense_gate_up"].append((name, p))
                elif name.endswith((".mlp.gate.weight", ".block_sparse_moe.gate.weight")):   # Mixtral: block_sparse_moe
                    kinds["router"].append((name, p))
                elif name.endswith("w13_weight") and (".mlp.experts" in name or ".block_sparse_moe.experts" in name):
                    kinds["w13"].append((name, p))
                elif (".mlp." in name or ".block_sparse_moe." in name) and p.dim() >= 2 and p.shape[-1] == D:
                    # only layer MLP parameters can read the MoE input; the FFN role also allocates embed_tokens
                    # and lm_head [vocab, 2048], which are not consumers
                    other.append((name, tuple(p.shape)))
            n_moe = len(kinds["router"])
            if not (n_moe > 0 and len(kinds["w13"]) == n_moe and len(kinds["shared_gate_up"]) in (0, n_moe)
                    and len(kinds["shared_gate"]) in (0, n_moe) and not other):
                raise RuntimeError("AFD_CODEC_FOLD: unexpected structure "
                                   + str({k: (len(v), [n for n, _ in v][:2]) for k, v in kinds.items()})
                                   + f" unknown input consumers={other[:4]}")
            rname, rparam = kinds["router"][0]
            W_ref = rparam.detach().float().clone()
            for kind, lst in kinds.items():
                for name, p in lst:
                    if p.shape[-1] != D or not p.is_contiguous():
                        raise RuntimeError(f"AFD_CODEC_FOLD: cannot fold {name} shape={tuple(p.shape)} "
                                           f"contiguous={p.is_contiguous()}")
                    with torch.no_grad():
                        flat = p.data.view(-1, D)
                        for i in range(0, flat.shape[0], 4096):
                            blk = flat[i:i + 4096]
                            blk.copy_((blk.float() @ H).to(p.dtype))
            # self-test on the first router gate: W x_hat (unfolded, rotated decode) vs W' v (folded, no rotation)
            x = torch.randn(16, D, device=dev, dtype=torch.bfloat16)
            w, P, S = _K.alloc_wire(16, BITS_FWD, dev, D)
            _encode(x, BITS_FWD, out=(w, P, S))
            xh = _decode(P, S, BITS_FWD, 16, dtype=torch.bfloat16).float()
            v = _decode(P, S, BITS_FWD, 16, dtype=torch.bfloat16, rotate=False).float()
            ref, got = xh @ W_ref.t(), v @ rparam.detach().float().t()
            rel = float((got - ref).norm() / ref.norm())
            counts = {k: len(v) for k, v in kinds.items()}
            shapes = {k: (tuple(v[0][1].shape), str(v[0][1].dtype).replace("torch.", "")) for k, v in kinds.items() if v}
            print(f"[afd-fold] pid={os.getpid()} folded {counts} shapes={shapes} self-test {rname}: "
                  f"rel_diff(W x_hat, W' v)={rel:.3e}", flush=True)
            if not rel < 1e-2:
                raise RuntimeError(f"AFD_CODEC_FOLD self-test failed: rel_diff={rel}")

        def _patch_ffn_runner(mod):
            orig = mod.GPUFFNModelRunner.load_model

            def load_model(self, *a, **kw):
                orig(self, *a, **kw)
                _fold_ffn_model(self.model)

            mod.GPUFFNModelRunner.load_model = load_model

        _FFN_MOD = "afd_plugin.v1.worker.ffn_model_runner"

        class _FoldOnImport(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path, target=None):
                if name != _FFN_MOD:
                    return None
                sys.meta_path.remove(self)
                try:
                    spec = importlib.util.find_spec(name)
                finally:
                    sys.meta_path.insert(0, self)
                if spec is None or spec.loader is None:
                    return spec
                orig_exec = spec.loader.exec_module

                def exec_module(module):
                    orig_exec(module)
                    _patch_ffn_runner(module)

                spec.loader.exec_module = exec_module
                return spec

        if _FFN_MOD in sys.modules:
            _patch_ffn_runner(sys.modules[_FFN_MOD])
        else:
            sys.meta_path.insert(0, _FoldOnImport())


    # ---- AFD_CODEC_FUSE_ATTN: patched attention decoder-layer forward (G2c stage 2) ----
    if _FUSE_ATTN:
        import importlib.abc
        import importlib.util

        def _recv_return_addnorm(conn, residual, w_in, eps_in, stage, L):
            # layer L's input: receive layer L-1's FFN output and add it into residual inside add+RMSNorm
            if _CODE_RETURN:
                return torch.ops.vllm.tangra_recv_decode_addnorm(residual, w_in, eps_in, BITS_RET, 0, conn.e2a_comm_id,
                                                                stage, L - 1)
            a = _orig_recv_ffn_output(conn, torch.empty_like(residual), ubatch_idx=stage)   # BF16 return, plugin op
            return torch.ops.vllm.tangra_addnorm_bf16(a, residual, w_in, eps_in)

        def _recv_return_last(conn, residual, stage):
            if _CODE_RETURN:
                out = torch.empty_like(residual)
                torch.ops.vllm.tangra_recv_decode(out, BITS_RET, 0, conn.e2a_comm_id, stage, -1)
                return out
            return _orig_recv_ffn_output(conn, torch.empty_like(residual), ubatch_idx=stage)

        def _patch_attn_layer(mod):
            cls, Proxy, orig = mod.AFDDeepseekV2DecoderLayer, mod.RemoteFFNProxy, mod.AFDDeepseekV2DecoderLayer.forward

            MoEShell = mod.AFDDeepseekV2RemoteExpertsMoE

            def _is_pure_proxy(mlp):
                # Layer 0 (dense): RemoteFFNProxy. MoE layers: AFDDeepseekV2RemoteExpertsMoE whose native forward, with
                # the gate on the FFN side (experts.is_internal_router, gate None) and no sequence-parallel MoE, is
                # exactly experts._send_and_receive(hidden_states) (plugin deepseek_v2.py:174-186, 295-318; vLLM
                # deepseek_v2.py:410-413). Anything else is not supported by stage 2.
                if type(mlp) is Proxy:
                    return True
                return (type(mlp) is MoEShell and getattr(mlp.experts, "is_internal_router", False)
                        and mlp.gate is None and not mlp.is_sequence_parallel)

            def forward(self, positions, hidden_states, residual, llama_4_scaling=None):
                # All-or-nothing: a layer falling back to the original forward would break the deferred-receive chain
                # (layer 0 fused, layers 1-26 original -> send/recv order shifted by one -> hang).
                if not _is_pure_proxy(self.mlp):
                    raise RuntimeError(f"AFD_CODEC_FUSE_ATTN: layer {self.layer_idx} mlp {type(self.mlp).__name__} is not "
                                       "a pure AFD proxy; stage 2 cannot be used with this model/config")
                if self.use_sequence_parallel_moe or hidden_states.dtype != torch.bfloat16 or _NUM_LAYERS[0] is None:
                    raise RuntimeError("AFD_CODEC_FUSE_ATTN supports bf16, no sequence-parallel MoE, and needs the "
                                       "connector initialised before the first forward")
                L = self.layer_idx
                md = mod.get_afd_metadata_from_forward_context()
                stage = int(getattr(mod.get_forward_context(), "ubatch_idx", md.stage_idx))
                md.stage_idx = stage
                conn = md.connector
                ln_in, ln_post = self.input_layernorm, self.post_attention_layernorm
                if residual is None:            # layer 0: embeddings in, plain norm
                    residual = hidden_states
                    hidden_states = ln_in(hidden_states)
                else:                           # receive layer L-1's FFN output, decode inside this add+RMSNorm
                    hidden_states = _recv_return_addnorm(conn, residual, ln_in.weight, ln_in.variance_epsilon, stage, L)
                if self.use_mha:
                    hidden_states = self.self_attn(positions, hidden_states)
                else:
                    hidden_states = self.self_attn(positions, hidden_states, llama_4_scaling)
                torch.ops.vllm.tangra_addnorm_encode_send(hidden_states, residual, ln_post.weight,
                                                         ln_post.variance_epsilon, BITS_FWD, 0, conn.a2e_comm_id,
                                                         stage, L)
                residual = mod.maybe_apply_dbo_yield(residual, role="attention")
                if L == _NUM_LAYERS[0] - 1:     # last layer: model.norm follows outside the loop -> plain decode
                    return _recv_return_last(conn, residual, stage), residual
                return residual, residual       # hidden_states placeholder; the next layer receives + decodes

            cls.forward = forward

        def _fused_layer(ds, L, hidden_states, residual, w_in, eps_in, w_post, eps_post, ln_in, run_attn):
            # Model-independent part of the stage-2 layer (same op order as the DeepSeek forward above):
            # recv+decode inside input add+RMSNorm, attention, fused add+RMSNorm+encode+send, DBO yield, and a plain
            # decode on the last layer (model.norm follows the loop). ds = the plugin's deepseek_v2 module (helpers).
            md = ds.get_afd_metadata_from_forward_context()
            stage = int(getattr(ds.get_forward_context(), "ubatch_idx", md.stage_idx))
            md.stage_idx = stage
            conn = md.connector
            if residual is None:
                residual = hidden_states
                hidden_states = ln_in(hidden_states)
            else:
                hidden_states = _recv_return_addnorm(conn, residual, w_in, eps_in, stage, L)
            hidden_states = run_attn(hidden_states)
            torch.ops.vllm.tangra_addnorm_encode_send(hidden_states, residual, w_post, eps_post, BITS_FWD, 0,
                                                     conn.a2e_comm_id, stage, L)
            residual = ds.maybe_apply_dbo_yield(residual, role="attention")
            if L == _NUM_LAYERS[0] - 1:
                return _recv_return_last(conn, residual, stage), residual
            return residual, residual

        def _check_bf16(L, hidden_states):
            if hidden_states.dtype != torch.bfloat16 or _NUM_LAYERS[0] is None:
                raise RuntimeError("AFD_CODEC_FUSE_ATTN supports bf16 and needs the connector initialised before the "
                                   f"first forward (layer {L})")

        def _patch_qwen3_moe(mod):
            # Native Qwen3MoeDecoderLayer.forward (vllm/model_executor/models/qwen3_moe.py:409-429) with the attention-role
            # mlp = RemoteFFNProxy on every layer (plugin qwen3_moe.py:150): input add+RMSNorm, self_attn,
            # post_attention add+RMSNorm, mlp = send/yield/recv. Same op order as DeepSeek; vLLM RMSNorm (.weight bf16).
            ds = sys.modules["afd_plugin.model_executor.models.deepseek_v2"]
            cls = mod.AFDQwen3MoeDecoderLayer

            def forward(self, positions, hidden_states, residual):
                L = self.layer_idx
                if type(self.mlp) is not ds.RemoteFFNProxy:
                    raise RuntimeError(f"AFD_CODEC_FUSE_ATTN: Qwen3 layer {L} mlp {type(self.mlp).__name__} is not "
                                       "RemoteFFNProxy")
                _check_bf16(L, hidden_states)
                ln_in, ln_post = self.input_layernorm, self.post_attention_layernorm
                return _fused_layer(ds, L, hidden_states, residual, ln_in.weight, ln_in.variance_epsilon,
                                    ln_post.weight, ln_post.variance_epsilon, ln_in,
                                    lambda h: self.self_attn(positions=positions, hidden_states=h))

            cls.forward = forward

        def _patch_qwen3_5(mod):
            # Native Qwen3NextDecoderLayer.forward (vllm/model_executor/models/qwen3_next.py:492-580), inherited by
            # AFDQwen3_5DecoderLayer. Attention-role mlp = AFDQwen3_5RemoteExpertsMoE (gate None, experts =
            # AFDAttentionFusedMoE with is_internal_router) whose Qwen3NextSparseMoeBlock.forward is exactly
            # experts(h, router_logits=h) -> send/yield/recv (qwen3_next.py:197-228, plugin deepseek_v2.py:162-190).
            # Norms are GemmaRMSNorm: weight used as fp32 (w + 1) (layers/layernorm.py:157), passed as such to the
            # kernel (it multiplies by G in fp32). Not supported (raise): layer_scale, SP MoE (reduce-scatter).
            ds = sys.modules["afd_plugin.model_executor.models.deepseek_v2"]
            cls, Shell = mod.AFDQwen3_5DecoderLayer, mod.AFDQwen3_5RemoteExpertsMoE

            def forward(self, hidden_states, residual, positions=None, **kwargs):
                L = self.layer_idx
                m = self.mlp
                if not (type(m) is Shell and m.gate is None and getattr(m.experts, "is_internal_router", False)
                        and not m.is_sequence_parallel):
                    raise RuntimeError(f"AFD_CODEC_FUSE_ATTN: Qwen3.5 layer {L} mlp {type(m).__name__} is not a pure "
                                       "remote-experts shell")
                if self.layer_scale or self.use_attn_reduce_scatter_for_moe:
                    raise RuntimeError("AFD_CODEC_FUSE_ATTN: Qwen3.5 layer_scale / SP MoE not supported")
                _check_bf16(L, hidden_states)
                ln_in, ln_post = self.input_layernorm, self.post_attention_layernorm
                if self.layer_type == "linear_attention":
                    run = lambda h: self.linear_attn(hidden_states=h)
                elif self.layer_type == "full_attention":
                    run = lambda h: self.self_attn(hidden_states=h, positions=positions)
                else:
                    raise ValueError("Invalid layer_type")
                return _fused_layer(ds, L, hidden_states, residual, ln_in.weight.float() + 1.0, ln_in.variance_epsilon,
                                    ln_post.weight.float() + 1.0, ln_post.variance_epsilon, ln_in, run)

            cls.forward = forward

        def _patch_mixtral(mod):
            # tangra/afd/afd_mixtral.py keeps the native MixtralDecoderLayer.forward (mixtral.py:268-289): same op
            # order as Qwen3-MoE, with the proxy at .block_sparse_moe; vLLM RMSNorm (.weight bf16); hidden 4096.
            ds = sys.modules["afd_plugin.model_executor.models.deepseek_v2"]
            cls = mod.AFDMixtralDecoderLayer

            def forward(self, positions, hidden_states, residual):
                L = self.layer_idx
                if type(self.block_sparse_moe) is not ds.RemoteFFNProxy:
                    raise RuntimeError(f"AFD_CODEC_FUSE_ATTN: Mixtral layer {L} block_sparse_moe "
                                       f"{type(self.block_sparse_moe).__name__} is not RemoteFFNProxy")
                _check_bf16(L, hidden_states)
                ln_in, ln_post = self.input_layernorm, self.post_attention_layernorm
                return _fused_layer(ds, L, hidden_states, residual, ln_in.weight, ln_in.variance_epsilon,
                                    ln_post.weight, ln_post.variance_epsilon, ln_in,
                                    lambda h: self.self_attn(positions=positions, hidden_states=h))

            cls.forward = forward

        _ATTN_MODS = {"afd_plugin.model_executor.models.deepseek_v2": _patch_attn_layer,
                      "afd_mixtral": _patch_mixtral,
                      "afd_plugin.model_executor.models.qwen3_moe": _patch_qwen3_moe,
                      "afd_plugin.model_executor.models.qwen3_5": _patch_qwen3_5}

        class _FuseOnImport(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path, target=None):
                if name not in _ATTN_MODS:
                    return None
                sys.meta_path.remove(self)
                try:
                    spec = importlib.util.find_spec(name)
                finally:
                    sys.meta_path.insert(0, self)
                if spec is None or spec.loader is None:
                    return spec
                orig_exec = spec.loader.exec_module

                def exec_module(module, _patch=_ATTN_MODS[name]):
                    orig_exec(module)
                    _patch(module)
                    print(f"[afd-fuse] pid={os.getpid()} patched {name}", flush=True)

                spec.loader.exec_module = exec_module
                return spec

        _pending = [n for n in _ATTN_MODS if n not in sys.modules]
        for _n in _ATTN_MODS:
            if _n in sys.modules:
                _ATTN_MODS[_n](sys.modules[_n])
        if _pending:
            sys.meta_path.insert(0, _FuseOnImport())
