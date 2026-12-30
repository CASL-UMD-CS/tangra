# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
# Runtime patches for the AFD plugin, loaded automatically at Python startup
# (standard sitecustomize hook) in every process with $PROJ/monkeypatch on
# PYTHONPATH, including vLLM's worker subprocesses. Each block is env-gated:
#   AFD_XFER_MONKEYPATCH=1     transfer timing (afd_xfer_timing.py), per send/recv
#   AFD_GRAPH_LOG=1            UBatchWrapper capture log
#   AFD_RENDEZVOUS_TIMEOUT_S   AFD world rendezvous timeout + timing log
#   AFD_GRAPH_REPLAY_LOG=1     CUDA-graph replay counter
# and finally imports codec_wrapper (inert unless AFD_CODEC_BITS > 0).
# The afd-plugin and vLLM sources are not modified.

import os

# ---- NPU-import stub ----------------------------------
# afd_plugin/v1/worker/dbo.py:_yield_if_dbo_enabled() runs `from afd_plugin.v1.worker.npu.ubatching import ...` at EVERY
# DBO yield; that module imports torch_npu (absent on CUDA), Python does not cache a failed import, so every yield
# re-searched sys.path and re-read the file from a network file system (seen in 38 of 64 stack dumps of slow steps). A None entry in
# sys.modules makes the import raise ImportError at once, without file access. AFD_NPU_IMPORT_STUB=0 turns it off (A/B).
if os.environ.get("AFD_NPU_IMPORT_STUB", "1") == "1":
    import sys as _sys
    _sys.modules.setdefault("afd_plugin.v1.worker.npu.ubatching", None)

if os.environ.get("AFD_XFER_MONKEYPATCH") == "1":
    # (see afd_xfer_timing.py for the two defects fixed in this version):
    # times vLLM's PyNcclCommunicator.send/recv, which run inside the plugin's
    # afd_p2p_* ops and our codec ops alike (opaque to torch.compile), with no
    # host sync in the forward path.
    def _install():
        try:
            from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
        except ImportError:
            return
        import afd_xfer_timing

        _orig_send, _orig_recv = PyNcclCommunicator.send, PyNcclCommunicator.recv

        def send(self, tensor, dst, stream=None):
            return afd_xfer_timing.timed("send", tensor.numel() * tensor.element_size(), dst,
                                         lambda: _orig_send(self, tensor, dst, stream=stream))

        def recv(self, tensor, src, stream=None):
            return afd_xfer_timing.timed("recv", tensor.numel() * tensor.element_size(), src,
                                         lambda: _orig_recv(self, tensor, src, stream=stream))

        PyNcclCommunicator.send, PyNcclCommunicator.recv = send, recv

    _install()

# Opt-in CUDA-graph capture/replay logging (AFD_GRAPH_LOG=1). Separate from the
# transfer-timing patch above so it can run alone during the graph-mode
# validation check. Patches vllm.v1.worker.gpu_ubatch_wrapper.UBatchWrapper.
# _capture_ubatches (the AFD wrapper subclasses this without overriding it) to
# count and log every capture call. check_ubatch_thresholds in vllm's own
# ubatch_utils.py keys replay/capture off num_tokens summed across ALL
# ubatches (the full batch size, not per-ubatch half) -- so this does not
# assume DBO halves the capture-size key; it just counts what actually
# happens and reports it, since that's the only way to know for sure.
if os.environ.get("AFD_GRAPH_LOG") == "1":
    # Written immediately per event (not atexit/batched) -- capture events are
    # rare (one per unique batch size seen), and atexit is unreliable here for
    # the same reason noted above (SIGKILL on shutdown).
    _capture_log_dir = os.environ.get("AFD_XFER_LOG_DIR", ".")
    os.makedirs(_capture_log_dir, exist_ok=True)
    _capture_path = os.path.join(_capture_log_dir, f"graphcapture_{os.getpid()}.log")
    _capture_count = [0]

    def _log_capture_event():
        _capture_count[0] += 1
        with open(_capture_path, "a") as f:
            f.write(f"capture_call {_capture_count[0]}\n")

    def _install_graph_log():
        try:
            from vllm.v1.worker.gpu_ubatch_wrapper import UBatchWrapper
        except ImportError:
            return

        _orig_capture = UBatchWrapper._capture_ubatches

        def _logged_capture(self, ubatch_metadata, model):
            _log_capture_event()
            return _orig_capture(self, ubatch_metadata, model)

        UBatchWrapper._capture_ubatches = _logged_capture

    _install_graph_log()

# AFD world rendezvous timeout (AFD_RENDEZVOUS_TIMEOUT_S, seconds). The
# plugin's init_afd_connector joins the "afd" world group with a hard-coded
# 2-minute timeout, which bounds both the FFN-hosted TCPStore's wait for all
# ranks and the clients' connect retries. Our launcher starts attention only
# after the FFN store is listening, so attention's whole startup (weights,
# imports) must fit inside that window; when it doesn't, FFN TP0 raises
# "Timed out after 121 seconds waiting for clients. 2/4 clients joined" and
# the survivors hang. Rebinding
# the name p2p.py imported (not editing the plugin) raises it for the "afd"
# group only. Applied lazily when afd_plugin.connectors.gpu.p2p is first
# imported, so helper python processes don't pay for importing torch/vllm.
if os.environ.get("AFD_RENDEZVOUS_TIMEOUT_S"):
    import importlib.abc
    import sys as _sys

    _RDV_TIMEOUT_S = float(os.environ["AFD_RENDEZVOUS_TIMEOUT_S"])
    _P2P_MOD = "afd_plugin.connectors.gpu.p2p"

    def _patch_rendezvous(mod):
        import socket
        import time
        from datetime import timedelta

        orig = mod.init_afd_process_group

        def init_afd_process_group(*args, **kwargs):
            group = kwargs.get("group_name")
            if group == "afd":
                kwargs["timeout"] = max(kwargs.get("timeout") or timedelta(0), timedelta(seconds=_RDV_TIMEOUT_S))
            # One line before and after, per rank, so a job can measure how
            # long each rank waited and compare arrival times across roles.
            t0 = time.time()
            tag = (f"[afd-rendezvous] group={group} rank={kwargs.get('rank')} "
                   f"world={kwargs.get('world_size')} host={socket.gethostname()} pid={os.getpid()}")
            print(f"{tag} start={t0:.3f} timeout_s={kwargs['timeout'].total_seconds():.0f}", flush=True)
            try:
                pg = orig(*args, **kwargs)
            except BaseException as e:
                print(f"{tag} FAILED after {time.time() - t0:.1f}s: {type(e).__name__}: {e}", flush=True)
                raise
            print(f"{tag} done={time.time():.3f} took={time.time() - t0:.1f}s", flush=True)
            return pg

        mod.init_afd_process_group = init_afd_process_group

    class _PatchP2POnImport(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != _P2P_MOD:
                return None
            _sys.meta_path.remove(self)
            try:
                import importlib.util
                spec = importlib.util.find_spec(name)
            finally:
                _sys.meta_path.insert(0, self)
            if spec is None or spec.loader is None:
                return spec
            orig_exec = spec.loader.exec_module

            def exec_module(module):
                orig_exec(module)
                _patch_rendezvous(module)

            spec.loader.exec_module = exec_module
            return spec

    if _P2P_MOD in _sys.modules:
        _patch_rendezvous(_sys.modules[_P2P_MOD])
    else:
        _sys.meta_path.insert(0, _PatchP2POnImport())

# CUDA graph replay counter (AFD_GRAPH_REPLAY_LOG=1): proof that captured
# graphs are actually replayed, not just captured. Wraps
# torch.cuda.CUDAGraph.replay (a host-side call, never inside a capture) and
# prints at replay counts 1, 10, 100, ... per process, so the log stays small.
# torch is imported only when the process imports it anyway.
if os.environ.get("AFD_GRAPH_REPLAY_LOG") == "1":
    import importlib.abc
    import sys as _sys2

    def _patch_replay(cuda_graphs_mod):
        cls = cuda_graphs_mod.CUDAGraph
        if getattr(cls, "_afd_replay_patched", False):
            return
        orig_replay = cls.replay
        count = [0]
        marks = {10 ** i for i in range(9)}

        def replay(self, *a, **k):
            count[0] += 1
            if count[0] in marks:
                print(f"[afd-graph] pid={os.getpid()} cudagraph_replays={count[0]}", flush=True)
            return orig_replay(self, *a, **k)

        cls.replay = replay
        cls._afd_replay_patched = True

    class _PatchGraphsOnImport(importlib.abc.MetaPathFinder):
        _NAME = "torch.cuda.graphs"

        def find_spec(self, name, path, target=None):
            if name != self._NAME:
                return None
            _sys2.meta_path.remove(self)
            try:
                import importlib.util
                spec = importlib.util.find_spec(name)
            finally:
                _sys2.meta_path.insert(0, self)
            if spec is None or spec.loader is None:
                return spec
            orig_exec = spec.loader.exec_module

            def exec_module(module):
                orig_exec(module)
                _patch_replay(module)

            spec.loader.exec_module = exec_module
            return spec

    if "torch.cuda.graphs" in _sys2.modules:
        _patch_replay(_sys2.modules["torch.cuda.graphs"])
    else:
        _sys2.meta_path.insert(0, _PatchGraphsOnImport())

# Load the codec wrapper too (inert unless AFD_CODEC_BITS is set).
import codec_wrapper  # noqa: F401,E402

# ---------------------------------------------------------------------------------------------------------------
# DBO micro-batch threads: set the CUDA device (default on; AFD_UBATCH_SET_DEVICE=0 disables).
# vLLM's non-captured DBO path starts its ubatch threads without setting the device (gpu_ubatch_wrapper.py:306-315,
# _run_ubatches._ubatch_thread; the capture path does, line 237). A new thread's current device is 0, so any CUDA work
# that uses the current device (torch.compile/Triton during profile_run, allocations without an explicit device)
# creates a context on GPU 0 from every worker whose GPU is not 0. Observed: 4A2F attention DP4xTP1, DP1-3 each
# 436 MiB on GPU 0 -> DP0 OOM; caught in Thread-2 (_ubatch_thread) inside torch.compile
# by the AFD_DEBUG_GPUCTX watcher. Fix: UBatchContext.__enter__ (runs in the ubatch
# thread, vllm/v1/worker/ubatching.py:51) first sets the device of its compute stream.
# ---------------------------------------------------------------------------------------------------------------
if os.environ.get("AFD_UBATCH_SET_DEVICE", "1") == "1":
    def _patch_ubatching(mod):
        C = mod.UBatchContext
        orig = C.__enter__
        if getattr(orig, "_afd_wrapped", False):
            return

        def __enter__(self):
            import torch
            torch.cuda.set_device(self.compute_stream.device)
            return orig(self)

        __enter__._afd_wrapped = True
        C.__enter__ = __enter__

    def _install_ubatch_hook():
        import importlib.abc as _ia
        import importlib.util as _iu
        import sys as _s
        name = "vllm.v1.worker.ubatching"
        if name in _s.modules:
            _patch_ubatching(_s.modules[name])
            return

        class _UBOnImport(_ia.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname != name:
                    return None
                _s.meta_path.remove(self)
                spec = _iu.find_spec(fullname)
                if spec is None or spec.loader is None:
                    return spec
                orig_exec = spec.loader.exec_module

                def exec_module(module):
                    orig_exec(module)
                    _patch_ubatching(module)

                spec.loader.exec_module = exec_module
                return spec

        _s.meta_path.insert(0, _UBOnImport())

    _install_ubatch_hook()

# ---------------------------------------------------------------------------------------------------------------
# No runtime autotuning inside DBO ubatch threads (default on; AFD_DBO_AUTOTUNE_GUARD=0 disables). Applies to all models.
# Inductor benchmarks a Triton kernel with >1 config on its first run (CachingAutotuner.run -> autotune_to_one_config
# -> benchmark_all_configs), which calls torch.cuda.synchronize(). Inside a DBO ubatch thread that host sync deadlocks
# once a transfer is outstanding. Mixtral (hidden 4096) hit it: the attention graph's
# add+RMSNorm reduction right after afd_p2p_recv (size_hints r0_=4096) has 2 configs and was benchmarked in
# Thread-2 (_ubatch_thread) while Thread-3 sat in the DBO yield and the FFN waited in synchronize (stack dumps:
# inside the compiled graph's benchmark call). At hidden 2048 the same reduction has one config
# and never autotunes (none of 402 logged [afd-autotune] events was for it), which is why the 2048 models ran.
# Guard: inside a ubatch thread, keep the first (heuristic-preferred) config and do not benchmark or cache it; a
# later call outside a ubatch thread still autotunes normally. Configs differ only in tiling, not results.
# ---------------------------------------------------------------------------------------------------------------
if os.environ.get("AFD_DBO_AUTOTUNE_GUARD", "1") == "1":
    def _patch_autotune_guard(mod):
        CA = mod.CachingAutotuner
        orig = CA.autotune_to_one_config
        if getattr(orig, "_afd_guard", False):
            return

        def autotune_to_one_config(self, *args, **kwargs):
            import sys as _s
            import threading as _t
            ub = _s.modules.get("vllm.v1.worker.ubatching")
            if ub is not None and _t.get_ident() in getattr(ub, "_THREAD_ID_TO_CONTEXT", {}):
                name = self.inductor_meta.get("kernel_name") or getattr(self.fn, "__name__", "?")
                print(f"[afd-autotune-guard] pid={os.getpid()} thread={_t.current_thread().name} kernel={name} "
                      f"configs={len(self.launchers)} -> first config {self.launchers[0].config} (no benchmark in "
                      "DBO ubatch thread)", flush=True)
                self.launchers = [self.launchers[0]]
                return
            return orig(self, *args, **kwargs)

        autotune_to_one_config._afd_guard = True
        CA.autotune_to_one_config = autotune_to_one_config

    def _install_autotune_guard():
        import importlib.abc as _ia
        import importlib.util as _iu
        import sys as _s
        name = "torch._inductor.runtime.triton_heuristics"
        if name in _s.modules:
            _patch_autotune_guard(_s.modules[name])
            return

        class _ATOnImport(_ia.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname != name:
                    return None
                _s.meta_path.remove(self)
                spec = _iu.find_spec(fullname)
                if spec is None or spec.loader is None:
                    return spec
                orig_exec = spec.loader.exec_module

                def exec_module(module):
                    orig_exec(module)
                    _patch_autotune_guard(module)

                spec.loader.exec_module = exec_module
                return spec

        _s.meta_path.insert(0, _ATOnImport())

    _install_autotune_guard()

# ---------------------------------------------------------------------------------------------------------------
# Triton MLA decode workspace inside vLLM's memory profile (default on; AFD_MLA_WS_PREALLOC=0 disables). All MLA models.
# TritonMLAMetadataBuilder.__init__ reserves the split-KV logits workspace (triton_mla.py:59-80:
# (max_num_seqs, heads_per_rank*dcp, num_kv_splits, kv_lora_rank+1) fp32) when the KV cache is set up, i.e. after
# determine_available_memory has measured the non-KV memory, so the KV budget never counts it. V2-Lite: 866 MiB at TP2
# (fits the headroom), 1731 MiB at attention TP1 -> the KV cache no longer fits (4A2F DP4xTP1: VLLM_DEBUG_WORKSPACE
# "Resized workspace from 'triton_mla.py:78:_reserve_attn_logits_workspace': 0.00 MB -> 1731.38 MB (ubatch 0)";
# AFD_DEBUG_MEM: that block is live after the profiling-KV cleanup). Fix: make the identical
# reservation (same shape, same workspace manager, ubatch 0 = main thread) at the start of profile_run, so it is part
# of the measured non-KV memory; the builder then finds the workspace large enough and allocates nothing.
# ---------------------------------------------------------------------------------------------------------------
if os.environ.get("AFD_MLA_WS_PREALLOC", "1") == "1":
    def _reserve_triton_mla_ws(runner):
        import torch
        from vllm.v1.worker.workspace import current_workspace_manager, is_workspace_manager_initialized
        if not is_workspace_manager_initialized():
            return
        layers = [l for l in runner.vllm_config.compilation_config.static_forward_context.values()
                  if getattr(getattr(l, "attn_backend", None), "get_name", lambda: None)() == "TRITON_MLA"]
        if not layers:
            return
        from vllm.distributed.parallel_state import get_dcp_group
        from vllm.platforms import current_platform
        from vllm.v1.attention.backends.mla.triton_mla import _compute_num_kv_splits
        l0 = layers[0]
        B = runner.vllm_config.scheduler_config.max_num_seqs
        heads = int(l0.num_heads) * int(get_dcp_group().world_size)
        splits = _compute_num_kv_splits(runner.vllm_config.model_config.max_model_len, current_platform.num_compute_units())
        shape = (B, heads, splits, int(l0.kv_lora_rank) + 1)
        mgr = current_workspace_manager()
        mgr.get_simultaneous((shape, torch.float32))                  # slot of the calling thread (main = ubatch 0)
        # DBO keeps one workspace per ubatch slot (WorkspaceManager._current_workspaces); ubatch 1 grew later in
        # forward_mqa (865.69 MB), also outside the measurement. Give every slot the same worst-case size.
        size = mgr._current_workspaces[0].numel()
        for i in range(len(mgr._current_workspaces)):
            wsi = mgr._current_workspaces[i]
            if wsi is None or wsi.numel() < size:
                mgr._current_workspaces[i] = None
                mgr._current_workspaces[i] = torch.empty((size,), dtype=torch.uint8, device=mgr._device)
        print(f"[afd-mla-ws] pid={os.getpid()} reserved Triton MLA logits workspace {shape} fp32 = "
              f"{size / 2**20:.1f} MiB x {len(mgr._current_workspaces)} ubatch slot(s) before profile_run", flush=True)

    def _patch_profile_run(mod):
        C = mod.GPUModelRunner
        orig = C.profile_run
        if getattr(orig, "_afd_mla_ws", False):
            return

        def profile_run(self, *a, **kw):
            try:
                _reserve_triton_mla_ws(self)
            except Exception as e:
                print(f"[afd-mla-ws] pid={os.getpid()} reservation failed: {e!r}", flush=True)
                raise
            return orig(self, *a, **kw)

        profile_run._afd_mla_ws = True
        C.profile_run = profile_run

    def _install_mla_ws_hook():
        import importlib.abc as _ia
        import importlib.util as _iu
        import sys as _s
        names = ("vllm.v1.worker.gpu_model_runner", "vllm.v1.worker.gpu.model_runner")
        pending = []
        for n in names:
            if n in _s.modules:
                _patch_profile_run(_s.modules[n])
            else:
                pending.append(n)
        if not pending:
            return

        class _MLAOnImport(_ia.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname not in pending:
                    return None
                pending.remove(fullname)
                if not pending:
                    _s.meta_path.remove(self)
                idx = _s.meta_path.index(self) if self in _s.meta_path else None
                if idx is not None:
                    _s.meta_path.remove(self)
                try:
                    spec = _iu.find_spec(fullname)
                finally:
                    if idx is not None:
                        _s.meta_path.insert(0, self)
                if spec is None or spec.loader is None:
                    return spec
                orig_exec = spec.loader.exec_module

                def exec_module(module):
                    orig_exec(module)
                    _patch_profile_run(module)

                spec.loader.exec_module = exec_module
                return spec

        _s.meta_path.insert(0, _MLAOnImport())

    _install_mla_ws_hook()

# ---------------------------------------------------------------------------------------------------------------
# Attention-side AFD sends on a per-ubatch side stream (AFD_SEND_SIDE_STREAM, default 1): tangra/afd/afd_side_stream.py.
# Removes the DBO transfer-order deadlock for transfers > 32 x NCCL_P2P_NET_CHUNKSIZE (Mixtral).
# Hooked on the plugin's P2P module: replaces _register_p2p_custom_ops (same op names/signatures) and records the role.
# ---------------------------------------------------------------------------------------------------------------
def _install_side_stream_hook():
    import importlib.abc as _ia
    import importlib.util as _iu
    import sys as _s
    name = "afd_plugin.connectors.gpu.p2p"

    def _apply(mod):
        import afd_side_stream
        afd_side_stream.patch_p2p_module(mod)

    if name in _s.modules:
        _apply(_s.modules[name])
        return

    class _SSOnImport(_ia.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != name:
                return None
            _s.meta_path.remove(self)
            spec = _iu.find_spec(fullname)
            if spec is None or spec.loader is None:
                return spec
            orig_exec = spec.loader.exec_module

            def exec_module(module):
                orig_exec(module)
                _apply(module)

            spec.loader.exec_module = exec_module
            return spec

    _s.meta_path.insert(0, _SSOnImport())


if os.environ.get("AFD_SEND_SIDE_STREAM", "1") == "1":
    _install_side_stream_hook()

# ---------------------------------------------------------------------------------------------------------------
# Rate controller mechanism (AFD_RATE_CONTROLLER=1): tangra/controller/afd_rate_ctl.py.
# ---------------------------------------------------------------------------------------------------------------
if os.environ.get("AFD_RATE_CONTROLLER") == "1":
    import afd_rate_ctl as _afd_rc
    _afd_rc.install()

# ---------------------------------------------------------------------------------------------------------------
# Extra AFD models (always on; only adds entries to the plugin's model table). The plugin decides AFD support from
# afd_plugin._MODEL_REGISTRATIONS (an immutable MappingProxyType, afd_plugin/__init__.py:134), which register_afd()
# iterates and model_utils imports by name on its first import. Replacing it with an extended copy right after
# afd_plugin executes (before register_afd() runs and before model_utils is imported) covers both.
#   MixtralForCausalLM -> tangra/afd/afd_mixtral.py:AFDMixtralForCausalLM
# ---------------------------------------------------------------------------------------------------------------
_EXTRA_AFD_MODELS = {"MixtralForCausalLM": "afd_mixtral:AFDMixtralForCausalLM"}


def _extend_afd_models(mod):
    from types import MappingProxyType
    table = dict(mod._MODEL_REGISTRATIONS)
    for arch, target in _EXTRA_AFD_MODELS.items():
        table.setdefault(arch, target)
    mod._MODEL_REGISTRATIONS = MappingProxyType(table)


def _install_afd_models_hook():
    import importlib.abc as _ia
    import importlib.util as _iu
    import sys as _s

    if "afd_plugin" in _s.modules:
        _extend_afd_models(_s.modules["afd_plugin"])
        return

    class _AFDModelsOnImport(_ia.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "afd_plugin":
                return None
            _s.meta_path.remove(self)          # one-shot
            spec = _iu.find_spec(name)
            if spec is None or spec.loader is None:
                return spec
            orig_exec = spec.loader.exec_module

            def exec_module(module):
                orig_exec(module)
                _extend_afd_models(module)

            spec.loader.exec_module = exec_module
            return spec

    _s.meta_path.insert(0, _AFDModelsOnImport())


_install_afd_models_hook()

# ---------------------------------------------------------------------------------------------------------------
# AFD_DEBUG_STARTUP=1: timestamped start-up timeline (debugging rule: instrument, don't guess). Lines:
#   [afd-phase] <iso-ms> host pid thread <class.method> start|end [dur=..s] [extra]
#       vLLM GPUModelRunner (v1 and v2 modules): load_model, initialize_kv_cache, profile_run, capture_model,
#       _dummy_run (first 8 calls); afd-plugin GPUFFNModelRunner: load_model, capture_model, execute_model (first 40
#       calls, with warm-up / capture / replay flags and the graph key).
#   [afd-autotune] <iso-ms> ... kernel=<inductor kernel_name> fn=<triton fn> configs=<n> cache=<autotune_cache_info>
#       ubatch=<DBO ubatch id or None> capturing=<bool> dur=..s cache_dir=<inductor cache dir> site=<call frames>
#       for every CachingAutotuner.benchmark_all_configs call, i.e. every runtime autotune that was not served
#       from the autotune cache.
# Dynamo/Inductor compile start/end per frame come from TORCH_LOGS (set by the diagnostic job script).
# AFD_DEBUG_GPUCTX=1 (with AFD_DEBUG_STARTUP=1): every [afd-phase] line also lists the GPUs on which THIS pid has a
#   CUDA context and its memory there, read through NVML (no CUDA context is created by the query), as
#   ctx=[nvml<i>/<busid>:<MiB>,...]. Extra phases: vLLM Worker.init_device / determine_available_memory /
#   compile_or_warm_up_model and P2pNcclAFDConnector.init_afd_connector. Used to find which phase of a DP worker
#   creates a context on another rank's GPU (4A2F OOM: DP1-3 each held 436 MiB on DP0's GPU 0).
# ---------------------------------------------------------------------------------------------------------------
if os.environ.get("AFD_DEBUG_STARTUP") == "1":
    import datetime as _dt
    import importlib.abc as _iabc
    import importlib.util as _iutil
    import socket as _socket
    import sys as _sys2
    import threading as _thr
    import time as _time
    import traceback as _tb

    _HOST = _socket.gethostname().split(".")[0]

    def _now():
        return _dt.datetime.now().strftime("%H:%M:%S.%f")[:-3]

    _GPUCTX = os.environ.get("AFD_DEBUG_GPUCTX") == "1"

    def _ctx():
        try:
            import pynvml as _nv
            _nv.nvmlInit()
            out = []
            for i in range(_nv.nvmlDeviceGetCount()):
                h = _nv.nvmlDeviceGetHandleByIndex(i)
                for pr in _nv.nvmlDeviceGetComputeRunningProcesses(h):
                    if pr.pid == os.getpid():
                        bus = _nv.nvmlDeviceGetPciInfo(h).busId
                        bus = bus.decode() if isinstance(bus, bytes) else bus
                        out.append(f"nvml{i}/{bus[-7:]}:{(pr.usedGpuMemory or 0) >> 20}")
            return " ctx=[" + ",".join(out) + "]"
        except Exception as e:
            return f" ctx_err={e!r}"

    def _say(tag, msg):
        extra = _ctx() if (_GPUCTX and tag == "afd-phase") else ""
        print(f"[{tag}] {_now()} {_HOST} pid={os.getpid()} thread={_thr.current_thread().name} {msg}{extra}", flush=True)

    def _wrap(cls, meth, label, limit=None, extra=None):
        orig = getattr(cls, meth, None)
        if orig is None or getattr(orig, "_afd_wrapped", False):
            return
        count = [0]

        def wrapper(self, *a, **kw):
            count[0] += 1
            show = limit is None or count[0] <= limit
            ex = ""
            if show and extra:
                try:
                    ex = " " + extra(self, a, kw)
                except Exception as e:  # never let logging break the run
                    ex = f" extra_err={e!r}"
            if show:
                _say("afd-phase", f"{label} start call={count[0]}{ex}")
            t0 = _time.time()
            try:
                return orig(self, *a, **kw)
            finally:
                if show:
                    _say("afd-phase", f"{label} end call={count[0]} dur={_time.time() - t0:.3f}s")

        wrapper._afd_wrapped = True
        setattr(cls, meth, wrapper)

    def _ffn_extra(self, a, kw):
        dp = kw.get("dp_metadata_list")
        key = None
        try:
            from afd_plugin.v1.worker.cuda_graph import make_ffn_graph_key
            key = make_ffn_graph_key(dp) if dp else None
        except Exception:
            pass
        return (f"warmup={kw.get('is_warmup')} capturing={kw.get('is_graph_capturing', kw.get('is_attn_graph_capturing'))} "
                f"replaying={kw.get('is_graph_replaying')} key={key}")

    def _patch_mem(c):
        # AFD_DEBUG_MEM=1: around vLLM's profiling KV step (initialize_kv_cache(..., is_profiling=True) ...
        # _cleanup_profiling_kv_cache), log torch allocated/reserved + NVML process memory, record the CUDA caching
        # allocator history, and after the cleanup list the torch blocks still allocated that were allocated in that
        # window, grouped by the innermost non-torch Python frame. NVML growth not covered by torch = non-torch memory.
        import torch

        def mem(tag):
            try:
                import pynvml as _nv
                _nv.nvmlInit()
                used = 0
                for i in range(_nv.nvmlDeviceGetCount()):
                    for pr in _nv.nvmlDeviceGetComputeRunningProcesses(_nv.nvmlDeviceGetHandleByIndex(i)):
                        if pr.pid == os.getpid():
                            used += (pr.usedGpuMemory or 0)
                _say("afd-mem", f"{tag} torch_alloc={torch.cuda.memory_allocated() >> 20}MiB "
                                f"torch_reserved={torch.cuda.memory_reserved() >> 20}MiB nvml_proc={used >> 20}MiB")
            except Exception as e:
                _say("afd-mem", f"{tag} err={e!r}")

        orig_init = c.initialize_kv_cache
        orig_clean = getattr(c, "_cleanup_profiling_kv_cache", None)
        state = {"rec": False}

        def initialize_kv_cache(self, *a, **kw):
            prof = kw.get("is_profiling", False)
            mem(f"initialize_kv_cache before is_profiling={prof}")
            if prof and not state["rec"]:
                torch.cuda.memory._record_memory_history(max_entries=500000)
                state["rec"] = True
            r = orig_init(self, *a, **kw)
            mem(f"initialize_kv_cache after is_profiling={prof}")
            return r

        def _cleanup_profiling_kv_cache(self, *a, **kw):
            mem("cleanup_profiling_kv_cache before")
            r = orig_clean(self, *a, **kw)
            mem("cleanup_profiling_kv_cache after")
            if state["rec"]:
                try:
                    snap = torch.cuda.memory._snapshot()
                    torch.cuda.memory._record_memory_history(enabled=None)
                    state["rec"] = False
                    groups = {}
                    for seg in snap.get("segments", []):
                        for blk in seg.get("blocks", []):
                            if blk.get("state") != "active_allocated":
                                continue
                            frames = blk.get("frames") or []
                            if not frames:
                                continue          # allocated before recording started
                            site = "?"
                            for fr in frames:
                                fn = fr.get("filename", "")
                                if fn.endswith(".py") and "/torch/" not in fn:
                                    site = f"{fn.split('dist-packages/')[-1]}:{fr.get('line')}:{fr.get('name')}"
                                    break
                            g = groups.setdefault(site, [0, 0])
                            g[0] += blk.get("size", 0)
                            g[1] += 1
                    top = sorted(groups.items(), key=lambda kv: -kv[1][0])[:15]
                    _say("afd-mem", "live torch blocks allocated during profiling-KV window: " +
                         "; ".join(f"{k} {v[0] >> 20}MiB x{v[1]}" for k, v in top) +
                         f" | total {sum(v[0] for v in groups.values()) >> 20}MiB")
                except Exception as e:
                    _say("afd-mem", f"snapshot err={e!r}")
            return r

        c.initialize_kv_cache = initialize_kv_cache
        if orig_clean is not None:
            c._cleanup_profiling_kv_cache = _cleanup_profiling_kv_cache

    def _patch_runner_v1(mod):
        c = mod.GPUModelRunner
        if os.environ.get("AFD_DEBUG_MEM") == "1":
            _patch_mem(c)
        for m in ("load_model", "initialize_kv_cache", "profile_run", "capture_model"):
            _wrap(c, m, f"v1.{m}")
        _wrap(c, "_dummy_run", "v1._dummy_run", limit=8,
              extra=lambda s, a, kw: f"num_tokens={a[0] if a else kw.get('num_tokens')} mode={kw.get('cudagraph_runtime_mode')}")

    def _patch_runner_v2(mod):
        c = mod.GPUModelRunner
        for m in ("load_model", "initialize_kv_cache", "profile_run", "capture_model"):
            _wrap(c, m, f"v2.{m}")
        _wrap(c, "_dummy_run", "v2._dummy_run", limit=8,
              extra=lambda s, a, kw: f"num_tokens={a[0] if a else kw.get('num_tokens')}")

    def _patch_ffn(mod):
        c = mod.GPUFFNModelRunner
        for m in ("load_model", "capture_model"):
            _wrap(c, m, f"ffn.{m}", extra=_ffn_extra if m == "capture_model" else None)
        _wrap(c, "execute_model", "ffn.execute_model", limit=40, extra=_ffn_extra)

    def _patch_autotune(mod):
        CA = mod.CachingAutotuner
        orig = CA.benchmark_all_configs
        if getattr(orig, "_afd_wrapped", False):
            return

        def benchmark_all_configs(self, *a, **kw):
            t0 = _time.time()
            try:
                return orig(self, *a, **kw)
            finally:
                try:
                    import torch
                    from torch._inductor.runtime.cache_dir_utils import cache_dir
                    try:
                        from vllm.v1.worker.ubatching import dbo_current_ubatch_id, dbo_enabled
                        ub = dbo_current_ubatch_id() if dbo_enabled() else None
                    except Exception:
                        ub = "?"
                    frames = [f for f in _tb.extract_stack()[:-1]
                              if any(k in f.filename for k in ("torch_compile_cache", "inductor_cache", "afd_plugin",
                                                               "/vllm/model_executor", "/vllm/v1/worker", "codec_wrapper"))]
                    site = " <- ".join(f"{os.path.basename(f.filename)}:{f.lineno}:{f.name}" for f in frames[-6:][::-1])
                    _say("afd-autotune",
                         f"kernel={self.inductor_meta.get('kernel_name')} fn={getattr(self.fn, '__name__', '?')} "
                         f"configs={len(self.launchers)} cache={getattr(self, 'autotune_cache_info', None)} ubatch={ub} "
                         f"capturing={torch.cuda.is_current_stream_capturing()} dur={_time.time() - t0:.3f}s "
                         f"cache_dir={cache_dir()} site={site}")
                except Exception as e:
                    _say("afd-autotune", f"log_err={e!r}")

        benchmark_all_configs._afd_wrapped = True
        CA.benchmark_all_configs = benchmark_all_configs

    def _gpus_of_pid():
        import pynvml as _nv
        _nv.nvmlInit()
        out = set()
        for i in range(_nv.nvmlDeviceGetCount()):
            for pr in _nv.nvmlDeviceGetComputeRunningProcesses(_nv.nvmlDeviceGetHandleByIndex(i)):
                if pr.pid == os.getpid():
                    out.add(i)
        return out

    def _start_ctx_watcher():
        # AFD_DEBUG_GPUCTX: after init_device, poll NVML every 20 ms (no CUDA call); when this pid appears on a GPU it
        # was not on, print every Python thread's stack at that moment (sys._current_frames), once per new GPU.
        import sys as _s3
        home = _gpus_of_pid()

        def run():
            seen = set(home)
            while True:
                _time.sleep(0.02)
                try:
                    now = _gpus_of_pid()
                except Exception:
                    continue
                for g in sorted(now - seen):
                    seen.add(g)
                    names = {t.ident: t.name for t in _thr.enumerate()}
                    lines = [f"new context on nvml{g} (home {sorted(home)}); stacks of all threads:"]
                    for ident, frame in _s3._current_frames().items():
                        if names.get(ident) == "afd-ctx-watch":
                            continue
                        st = "".join(_tb.format_stack(frame)[-14:])
                        lines.append(f"--- thread {names.get(ident, ident)}\n{st}")
                    _say("afd-ctxwatch", "\n".join(lines))
        _thr.Thread(target=run, name="afd-ctx-watch", daemon=True).start()

    def _patch_worker(mod):
        c = mod.Worker
        for m in ("init_device", "determine_available_memory", "compile_or_warm_up_model", "load_model"):
            _wrap(c, m, f"worker.{m}")
        if _GPUCTX:
            orig = c.init_device

            def init_device(self, *a, **kw):
                r = orig(self, *a, **kw)
                try:
                    _start_ctx_watcher()
                except Exception as e:
                    _say("afd-ctxwatch", f"start_err={e!r}")
                return r
            init_device._afd_wrapped = True
            c.init_device = init_device

    def _patch_p2p(mod):
        _wrap(mod.P2pNcclAFDConnector, "init_afd_connector", "p2p.init_afd_connector")

    _TARGETS = {
        "vllm.v1.worker.gpu_worker": _patch_worker,
        "afd_plugin.connectors.gpu.p2p": _patch_p2p,
        "vllm.v1.worker.gpu_model_runner": _patch_runner_v1,
        "vllm.v1.worker.gpu.model_runner": _patch_runner_v2,
        "afd_plugin.v1.worker.ffn_model_runner": _patch_ffn,
        "torch._inductor.runtime.triton_heuristics": _patch_autotune,
    }

    class _DebugOnImport(_iabc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            fn = _TARGETS.get(name)
            if fn is None:
                return None
            _sys2.meta_path.remove(self)
            try:
                spec = _iutil.find_spec(name)
            finally:
                _sys2.meta_path.insert(0, self)
            if spec is None or spec.loader is None:
                return spec
            orig_exec = spec.loader.exec_module

            def exec_module(module, _fn=fn):
                orig_exec(module)
                try:
                    _fn(module)
                except Exception as e:
                    _say("afd-phase", f"patch_err {name}: {e!r}")

            spec.loader.exec_module = exec_module
            return spec

    for _name, _fn in _TARGETS.items():
        if _name in _sys2.modules:
            _fn(_sys2.modules[_name])
    _sys2.meta_path.insert(0, _DebugOnImport())
    _say("afd-phase", "debug-startup instrumentation installed")

# ---------------------------------------------------------------------------------------------------------------
# Per-step scheduler timing + stall watchdog (AFD_STEP_LOG=1) (afd_step_log.py).
# ---------------------------------------------------------------------------------------------------------------
if os.environ.get("AFD_STEP_LOG") == "1":
    import afd_step_log as _afd_sl
    _afd_sl.install()
if os.environ.get("AFD_STEP_MODE_LOG") == "1":   # per-step CUDA-graph decision under DP (afd_step_log.install_mode_log)
    import afd_step_log as _afd_ml; _afd_ml.install_mode_log()
if os.environ.get("AFD_FFN_GRAPH_MEM") == "1":
    import afd_step_log as _afd_gm
    _afd_gm.install_ffn_graph_mem()

# decode-step profiling markers (AFD_PROF=1; tangra/afd/afd_prof.py)
if os.environ.get("AFD_PROF") == "1":
    try:
        import afd_prof
        afd_prof.install()
    except Exception as _e:  # noqa: BLE001
        print(f"[afd-prof] install failed: {_e!r}", flush=True)

# FFN workspace pre-size + lock before CUDA-graph capture (afd_ffn_ws_lock.py)
if os.environ.get("AFD_FFN_WS_LOCK") == "1":
    import afd_ffn_ws_lock as _afd_wsl; _afd_wsl.install()
