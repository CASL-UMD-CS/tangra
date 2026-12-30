# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
# Decode-step profiling (AFD_PROF=1).
#
# What: GPU timestamps around every AFD NCCL send / recv on both roles, and per-step tokens per expert on the FFN role,
# for CUDA-graph decode replays (no Python runs during a replay, so host timestamps cannot see decode steps).
# How: during graph CAPTURE only, a one-thread Triton kernel is launched on the stream that carries the NCCL call,
# right before and right after it (4 markers per layer per micro-batch per role: send_pre, send_post, recv_pre,
# recv_post). The kernel reads the GPU's %globaltimer (ns) and appends it to that marker's ring buffer
# (atomic per-marker counter), so every replay of the graph writes one timestamp per marker. Eager (prefill / mixed)
# steps are not recorded. A second kernel after FusedMoERouter.select_experts adds the step's topk_ids into a
# per-call expert histogram ring (FFN role).
# Patch points: vllm PyNcclCommunicator.send / recv (used by the plugin's afd_p2p ops and by our codec ops alike, from
# inside opaque custom ops, so this Python runs at capture time) and FusedMoERouter.select_experts (counting inside a
# registered custom op, opaque to torch.compile).
# Meaning of the markers (per layer l, micro-batch u):
#   attention: send_pre = attention (incl. norm / router) done, forward send starts; recv_post = return received.
#   FFN:       recv_post = forward received (FFN starts); send_pre = FFN done, return send starts.
#   recv_post - recv_pre = waiting for the peer + transfer; the split needs the peer's send_pre on a common clock.
# Clocks: %globaltimer is per GPU; the analysis aligns each (attention rank, FFN rank) pair once, NTP style, from the
# minimum forward and return one-way delays over the warm-up replays (the one-time sync).
# Buffers are preallocated on the first (eager) call, never inside a capture: memsets in a capture would replay.
# Readout: a daemon thread polls $AFD_PROF_DIR for dump_req_<n>; it then copies counters / rings to host (the job
# writes the request only between benches, server idle, after "healthy") and writes prof_<host>_<pid>_<n>.npz plus
# the marker registry; then dump_done_<n>_<host>_<pid>.
import json
import os
import socket
import sys
import threading
import time

ENABLED = os.environ.get("AFD_PROF") == "1"
DIR = os.environ.get("AFD_PROF_DIR", "/tmp")
RING = int(os.environ.get("AFD_PROF_RING", "1024"))        # replays kept per marker
NMAX = int(os.environ.get("AFD_PROF_NMAX", "8192"))        # markers per process
RING_E = int(os.environ.get("AFD_PROF_RING_E", "128"))     # replays kept per expert-count call
NEMAX = int(os.environ.get("AFD_PROF_NEMAX", "1024"))      # expert-count calls per process
_st = {"buf": None, "cnt": None, "ebuf": None, "ecnt": None, "E": 0, "n": 0, "ne": 0, "reg": [], "ereg": [],
       "seq": 0, "lock": threading.Lock(), "thread": False}
_tl = threading.local()
_K = {}


def _kernels():
    if _K:
        return _K
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["m"])   # one compile for every marker id (no recompiles inside a capture)
    def ts_kernel(buf, cnt, m, RING: tl.constexpr):
        c = tl.load(cnt + m)
        t = tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,r", [c], dtype=tl.int64, is_pure=False, pack=1)
        i = tl.atomic_add(cnt + m, 1)
        tl.store(buf + m * RING + (i % RING), t)

    @triton.jit(do_not_specialize=["n", "m"])
    def ex_kernel(ids, n, ebuf, ecnt, m, E: tl.constexpr, EP: tl.constexpr, RING_E: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.atomic_add(ecnt + m, 1)
        base = ebuf + (m * RING_E + (i % RING_E)) * E
        e = tl.arange(0, EP)
        tl.store(base + e, tl.zeros([EP], dtype=tl.int32), mask=e < E)
        tl.debug_barrier()
        for s in range(0, n, BLOCK):
            o = s + tl.arange(0, BLOCK)
            v = tl.load(ids + o, mask=o < n, other=0).to(tl.int32)
            tl.atomic_add(base + v, tl.full([BLOCK], 1, tl.int32), mask=(o < n) & (v >= 0) & (v < E))

    _K["ts"], _K["ex"] = ts_kernel, ex_kernel
    return _K


def _role():
    try:
        import codec_wrapper
        return codec_wrapper._ROLE[0] or "unknown"
    except Exception:
        return "unknown"


def _rank():
    try:
        import torch.distributed as d
        return d.get_rank() if d.is_initialized() else -1
    except Exception:
        return -1


def _ubatch():
    try:
        from vllm.v1.worker.ubatching import dbo_current_ubatch_id, dbo_enabled
        return int(dbo_current_ubatch_id()) if dbo_enabled() else -1
    except Exception:
        return -1


def _alloc(device):
    import torch
    if _st["buf"] is None:
        _st["buf"] = torch.empty(NMAX * RING, dtype=torch.int64, device=device)
        _st["cnt"] = torch.zeros(NMAX, dtype=torch.int32, device=device)
        _start_thread()


def _ord(kind):
    d = getattr(_tl, "ord", None)
    if d is None:
        d = _tl.ord = {}
    v = d.get(kind, 0)
    d[kind] = v + 1
    return v


def mark(kind, stream, B, peer, numel=0):
    """launch one timestamp marker on `stream` if that stream is being captured"""
    import torch
    if stream is None:
        stream = torch.cuda.current_stream()
    with torch.cuda.stream(stream):
        cap = torch.cuda.is_current_stream_capturing()
    if not cap:
        if _st["buf"] is None:
            _alloc(stream.device)      # first eager call (profile / warm-up run): preallocate outside any capture
            with torch.cuda.stream(stream):   # compile + load the kernel now, never inside a capture (reserved slot)
                _kernels()["ts"][(1,)](_st["buf"], _st["cnt"], NMAX - 1, RING=RING)
        return
    _alloc(stream.device)
    with _st["lock"]:
        m = _st["n"]
        if m >= NMAX - 1:      # last slot reserved for the warm-up launch
            return
        _st["n"] += 1
        _st["seq"] += 1
        _st["reg"].append({"id": m, "kind": kind, "B": int(B), "peer": int(peer), "numel": int(numel), "ubatch": _ubatch(),
                           "ord": _ord(kind), "seq": _st["seq"], "thread": threading.current_thread().name})
    with torch.cuda.stream(stream):
        _kernels()["ts"][(1,)](_st["buf"], _st["cnt"], m, RING=RING)


def experts(topk_ids, E):
    import torch
    if not torch.cuda.is_current_stream_capturing():
        if _st["ebuf"] is None and E:      # first eager call: allocate
            _st["E"] = int(E)
            _st["ebuf"] = torch.empty(NEMAX * RING_E * int(E), dtype=torch.int32, device=topk_ids.device)
            _st["ecnt"] = torch.zeros(NEMAX, dtype=torch.int32, device=topk_ids.device)
            _alloc(topk_ids.device)
            ids = topk_ids.contiguous().view(-1)
            ep = 1
            while ep < E:
                ep *= 2
            _kernels()["ex"][(1,)](ids, ids.numel(), _st["ebuf"], _st["ecnt"], NEMAX - 1, E=int(E), EP=ep,
                                   RING_E=RING_E, BLOCK=256)   # compile + load now (reserved slot)
        return
    if _st["ebuf"] is None or E != _st["E"]:
        return
    with _st["lock"]:
        m = _st["ne"]
        if m >= NEMAX - 1:
            return
        _st["ne"] += 1
        _st["seq"] += 1
        _st["ereg"].append({"id": m, "B": int(topk_ids.shape[0]), "k": int(topk_ids.shape[-1]), "ubatch": _ubatch(),
                            "ord": _ord("experts"), "seq": _st["seq"], "thread": threading.current_thread().name})
    ids = topk_ids.contiguous().view(-1)
    n = ids.numel()
    ep = 1
    while ep < E:
        ep *= 2
    _kernels()["ex"][(1,)](ids, n, _st["ebuf"], _st["ecnt"], m, E=int(E), EP=ep, RING_E=RING_E, BLOCK=256)


def _host(t, stream):
    """GPU -> pinned host copy on the dump thread's own non-blocking stream, synchronizing only that stream
    (a plain .cpu() from this thread did not complete on idle FFN ranks until new traffic arrived, so the
    last bench of every server lost its FFN dump)"""
    import torch
    h = torch.empty(tuple(t.shape), dtype=t.dtype, pin_memory=True)
    with torch.cuda.stream(stream):
        h.copy_(t, non_blocking=True)
    return h


def _dump(n):
    import numpy as np
    import torch
    host, pid = socket.gethostname(), os.getpid()
    try:
        dev = _st["buf"].device
        with torch.cuda.device(dev):
            s = torch.cuda.Stream(device=dev)
            out = {"cnt": _host(_st["cnt"], s), "buf": _host(_st["buf"].view(NMAX, RING)[: max(1, _st["n"])], s)}
            if _st["ebuf"] is not None:
                out["ecnt"] = _host(_st["ecnt"], s)
                out["ebuf"] = _host(_st["ebuf"].view(NEMAX, RING_E, _st["E"])[: max(1, _st["ne"])], s)
            s.synchronize()
        out = {k: v.numpy() for k, v in out.items()}
        np.savez_compressed(os.path.join(DIR, f"prof_{host}_{pid}_{n}.npz"), **out)
        meta = {"host": host, "pid": pid, "role": _role(), "rank": _rank(), "ring": RING, "ring_e": RING_E,
                "E": _st["E"], "markers": _st["reg"], "experts": _st["ereg"], "t_wall": time.time()}
        with open(os.path.join(DIR, f"prof_{host}_{pid}_{n}.json"), "w") as f:
            json.dump(meta, f)
        open(os.path.join(DIR, f"dump_done_{n}_{host}_{pid}"), "w").close()
    except Exception as e:  # noqa: BLE001 -- diagnostics only: a failed dump must never affect serving
        print(f"[afd-prof] DUMPFAIL pid={pid} dump {n}: {e!r}", file=sys.stderr, flush=True)


def _start_thread():
    if _st["thread"]:
        return
    _st["thread"] = True

    def loop():
        done = set()
        while True:
            time.sleep(2)
            try:
                for f in os.listdir(DIR):
                    if f.startswith("dump_req_") and f not in done:
                        done.add(f)
                        _dump(f[len("dump_req_"):])
            except Exception as e:  # noqa: BLE001
                print(f"[afd-prof] DUMPFAIL pid={os.getpid()} dump loop: {e!r}", file=sys.stderr, flush=True)
    threading.Thread(target=loop, daemon=True, name="afd-prof-dump").start()


def _on_import(name, fn):
    import importlib.abc as ia
    import importlib.util as iu
    if name in sys.modules:
        fn(sys.modules[name])
        return

    class F(ia.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != name:
                return None
            sys.meta_path.remove(self)
            spec = iu.find_spec(fullname)
            if spec is None or spec.loader is None:
                return spec
            orig = spec.loader.exec_module

            def exec_module(module):
                orig(module)
                fn(module)
            spec.loader.exec_module = exec_module
            return spec
    sys.meta_path.insert(0, F())


def install():
    if not ENABLED:
        return
    os.makedirs(DIR, exist_ok=True)

    def patch_pynccl(mod):
        C = mod.PyNcclCommunicator
        o_send, o_recv = C.send, C.recv

        def send(self, tensor, dst, stream=None):
            B = tensor.shape[0] if tensor.dim() else 0
            mark("send_pre", stream, B, dst, tensor.numel())
            r = o_send(self, tensor, dst, stream=stream)
            mark("send_post", stream, B, dst, tensor.numel())
            return r

        def recv(self, tensor, src, stream=None):
            B = tensor.shape[0] if tensor.dim() else 0
            mark("recv_pre", stream, B, src, tensor.numel())
            r = o_recv(self, tensor, src, stream=stream)
            mark("recv_post", stream, B, src, tensor.numel())
            return r
        C.send, C.recv = send, recv
        print(f"[afd-prof] pid={os.getpid()} PyNcclCommunicator send/recv markers installed (ring {RING})", flush=True)

    def patch_router(mod):
        import torch
        from vllm.utils.torch_utils import direct_register_custom_op

        def _impl(topk_ids: torch.Tensor, n_experts: int) -> None:
            experts(topk_ids, n_experts)

        def _fake(topk_ids: torch.Tensor, n_experts: int) -> None:
            pass
        try:
            direct_register_custom_op(op_name="afd_prof_experts", op_func=_impl, mutates_args=[], fake_impl=_fake)
        except Exception as e:  # noqa: BLE001
            print(f"[afd-prof] expert op not registered: {e!r}", flush=True)
            return
        R = mod.FusedMoERouter
        o_sel = R.select_experts

        def select_experts(self, hidden_states, router_logits, *a, **kw):
            w, ids = o_sel(self, hidden_states, router_logits, *a, **kw)
            torch.ops.vllm.afd_prof_experts(ids, int(router_logits.shape[-1]))
            return w, ids
        R.select_experts = select_experts
        print(f"[afd-prof] pid={os.getpid()} expert counting installed (ring {RING_E})", flush=True)

    _on_import("vllm.distributed.device_communicators.pynccl", patch_pynccl)
    _on_import("vllm.model_executor.layers.fused_moe.router.fused_moe_router", patch_router)
