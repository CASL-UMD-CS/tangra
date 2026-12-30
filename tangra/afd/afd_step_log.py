# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
"""Per-step scheduler timing and stall watchdog (diagnostics).

Enabled with AFD_STEP_LOG=1; output directory AFD_STEP_LOG_DIR. Patches vllm.v1.core.sched.scheduler.Scheduler in the
attention engine process (the FFN runs no scheduler), the same import-hook mechanism as afd_rate_ctl.py:
  steps.csv: one row per step: wall_start, gap_ms (since the previous step ended), dur_ms (schedule -> update_from_output),
             total scheduled tokens, new requests, running requests, max tokens of one request (> 1 = a prefill chunk),
             number of requests with > 1 token (prefill chunks), number with 1 token (decodes)
  watchdog thread (0.1 s period): when the current step runs > 1 s, or the engine has been idle > 1 s since the last
  step while requests were running, dump py-spy stacks (once per stall) of this engine process, its child processes
  (workers) and its parent (API server): stall_<n>_<kind>_<pid>.txt; at most 25 stalls dumped.
"""
import os
import subprocess
import sys
import threading
import time

OUT = os.environ.get("AFD_STEP_LOG_DIR", "/tmp")
PYSPY = os.environ.get("AFD_PYSPY_BIN", "py-spy")
_state = {"cur": None, "last_done": None, "last_running": 0, "n": 0, "f": None, "lock": threading.Lock()}


def _pids():
    me = os.getpid()
    kids = []
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                with open(f"/proc/{p}/stat") as f:
                    if int(f.read().rsplit(")", 1)[1].split()[1]) == me:
                        kids.append(int(p))
            except (OSError, ValueError, IndexError):
                pass
    return [("engine", me), ("api", os.getppid())] + [("worker", k) for k in kids]


def _dump(kind):
    _state["n"] += 1
    n = _state["n"]
    if n > 25:
        return
    t = time.strftime("%H:%M:%S")
    for role, pid in _pids():
        try:
            out = subprocess.run([PYSPY, "dump", "--pid", str(pid)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 timeout=30).stdout.decode(errors="replace")
        except Exception as e:  # noqa: BLE001
            out = f"py-spy failed: {e!r}"
        with open(f"{OUT}/stall_{n}_{kind}_{role}_{pid}.txt", "w") as f:
            f.write(f"# {t} stall {n} kind={kind} role={role} pid={pid}\n{out}")
    print(f"[afd-steplog] stall {n} kind={kind} at {t}: py-spy dumps written", flush=True)


def _watch():
    while True:
        time.sleep(0.1)
        now = time.perf_counter()
        with _state["lock"]:
            cur, last, running = _state["cur"], _state["last_done"], _state["last_running"]
        if cur is not None and not cur["dumped"] and now - cur["t0"] > 1.0:
            cur["dumped"] = True
            _dump("long_step")
        elif cur is None and last is not None and running > 0 and now - last > 1.0 and not _state.get("gap_dumped"):
            _state["gap_dumped"] = True
            _dump("idle_gap")


def _patch_scheduler(mod):
    S = mod.Scheduler
    orig_s, orig_u = S.schedule, S.update_from_output
    if getattr(orig_s, "_afd_sl", False):
        return

    def schedule(self, *a, **kw):
        t0 = time.perf_counter()
        so = orig_s(self, *a, **kw)
        if _state["f"] is None:
            os.makedirs(OUT, exist_ok=True)
            _state["f"] = open(f"{OUT}/steps.csv", "a", buffering=1)
            _state["f"].write("wall_start,gap_ms,dur_ms,tokens,new_reqs,running_reqs,max_req_tokens,prefill_reqs,decode_reqs\n")
            threading.Thread(target=_watch, daemon=True).start()
            print(f"[afd-steplog] pid={os.getpid()} step log -> {OUT}/steps.csv", flush=True)
        per = dict(getattr(so, "num_scheduled_tokens", {}) or {})
        info = {"t0": t0, "wall": time.time(), "dumped": False, "tokens": int(getattr(so, "total_num_scheduled_tokens", 0)),
                "new": len(getattr(so, "scheduled_new_reqs", []) or []), "running": len(per),
                "maxtok": max(per.values()) if per else 0, "pre": sum(1 for v in per.values() if v > 1),
                "dec": sum(1 for v in per.values() if v == 1)}
        with _state["lock"]:
            info["gap"] = (t0 - _state["last_done"]) if _state["last_done"] is not None else 0.0
            _state["cur"] = info
            _state["gap_dumped"] = False
        # fix: the step's own info travels with its scheduler output (vLLM's batch queue schedules the next batch
        # before the previous one's output arrives; the single slot above paired outputs with the wrong batch)
        so._afd_sl_info = info
        return so

    def update_from_output(self, scheduler_output, *a, **kw):
        t = time.perf_counter()
        own = getattr(scheduler_output, "_afd_sl_info", None)
        with _state["lock"]:
            cur = own if own is not None else _state["cur"]
            if _state["cur"] is cur:
                _state["cur"] = None
            # step time = from max(own schedule time, previous completion) to this completion (as the rate controller)
            start = cur["t0"] if cur is not None else t
            if cur is not None and _state["last_done"] is not None:
                start = max(start, _state["last_done"])
            _state["last_done"] = t
            if cur is not None:
                _state["last_running"] = cur["running"]
        if cur is not None and _state["f"] is not None:
            _state["f"].write(f"{cur['wall']:.3f},{1000 * cur['gap']:.2f},{1000 * (t - start):.2f},{cur['tokens']},"
                              f"{cur['new']},{cur['running']},{cur['maxtok']},{cur['pre']},{cur['dec']}\n")
        return orig_u(self, scheduler_output, *a, **kw)

    schedule._afd_sl = update_from_output._afd_sl = True
    S.schedule, S.update_from_output = schedule, update_from_output


def install():
    import importlib.abc
    import importlib.util
    name = "vllm.v1.core.sched.scheduler"
    if name in sys.modules:
        _patch_scheduler(sys.modules[name])
        return

    class _OnImport(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != name:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(fullname)
            if spec is None or spec.loader is None:
                return spec
            orig_exec = spec.loader.exec_module

            def exec_module(module):
                orig_exec(module)
                _patch_scheduler(module)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _OnImport())


def install_ffn_graph_mem():
    """AFD_FFN_GRAPH_MEM=1 (overhead experiment): the plugin's GPUFFNModelRunner.capture_model returns the
    graph memory it took (free-memory difference around the capture, ffn_model_runner.py:344-376); print it per call
    ("[afd-ffn-graph] capture_model ... bytes"), so the FFN side has the same number the attention side logs in
    "Graph capturing finished ... took X GiB"."""
    import importlib.abc
    import importlib.util
    name = "afd_plugin.v1.worker.ffn_model_runner"

    def patch(mod):
        C = mod.GPUFFNModelRunner
        orig = C.capture_model
        if getattr(orig, "_afd_gm", False):
            return

        def capture_model(self, *a, **kw):
            n = orig(self, *a, **kw)
            print(f"[afd-ffn-graph] pid={os.getpid()} capture_model is_warmup={kw.get('is_warmup', a[1] if len(a) > 1 else None)} "
                  f"took {n} bytes ({n / 2**30:.3f} GiB)", flush=True)
            return n

        capture_model._afd_gm = True
        C.capture_model = capture_model

    if name in sys.modules:
        patch(sys.modules[name])
        return

    class _OnImport(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != name:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(fullname)
            if spec is None or spec.loader is None:
                return spec
            orig_exec = spec.loader.exec_module

            def exec_module(module):
                orig_exec(module)
                patch(module)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _OnImport())


def install_mode_log():
    """AFD_STEP_MODE_LOG=1: per step and attention rank, the CUDA-graph decision under DP.
    Wraps AFDAttentionModelRunner._determine_batch_execution_and_padding (afd_plugin attention_model_runner.py:198),
    AFDAttentionModelRunner._dummy_run (:362; idle DP ranks, gpu_worker.py:1233-1235) and vLLM's coordinate_batch_across_dp
    as gpu_model_runner sees it (gpu_model_runner.py:219, called at :3951). One CSV line per call, node-local
    <AFD_STEP_LOG_DIR>/mode_<pid>.csv: wall, dp_rank, dummy, capturing, warmup, num_tokens (unpadded), num_reqs,
    max_sched, uniform_decode (vLLM's test, gpu_model_runner.py:3868-3872), pre_mode (this rank's mode before the DP sync),
    synced_mode (min across DP ranks, dp_utils.py:92-98), final_mode, padded_tokens (batch descriptor), should_ubatch,
    tokens_across_dp. Modes: 0 NONE, 1 PIECEWISE, 2 FULL."""
    import importlib.abc
    import importlib.util
    import threading
    name = "afd_plugin.v1.worker.attention_model_runner"
    lock = threading.Lock()
    st = {"f": None, "coord": None, "dummy": 0}

    def out():
        if st["f"] is None:
            os.makedirs(OUT, exist_ok=True)
            st["f"] = open(os.path.join(OUT, f"mode_{os.getpid()}.csv"), "a", buffering=1)
            st["f"].write("wall,dp_rank,dummy,capturing,warmup,num_tokens,num_reqs,max_sched,uniform_decode,pre_mode,"
                          "synced_mode,final_mode,padded_tokens,should_ubatch,tokens_across_dp\n")
        return st["f"]

    def patch(mod):
        import vllm.v1.worker.gpu_model_runner as gmr
        C = mod.AFDAttentionModelRunner
        if getattr(C._determine_batch_execution_and_padding, "_afd_ml", False):
            return
        orig_coord = gmr.coordinate_batch_across_dp

        def coordinate_batch_across_dp(*a, **kw):
            r = orig_coord(*a, **kw)
            st["coord"] = (int(kw.get("cudagraph_mode", 0)), int(r[2]), r[1])
            return r

        gmr.coordinate_batch_across_dp = coordinate_batch_across_dp
        orig_det = C._determine_batch_execution_and_padding

        def _determine_batch_execution_and_padding(self, num_tokens, num_reqs, num_scheduled_tokens_np,
                                                   max_num_scheduled_tokens, *a, **kw):
            st["coord"] = None
            r = orig_det(self, num_tokens, num_reqs, num_scheduled_tokens_np, max_num_scheduled_tokens, *a, **kw)
            try:
                mode, desc, ub, across = r[0], r[1], r[2], r[3]
                pre, synced, _ = st["coord"] if st["coord"] is not None else (-1, -1, None)
                uni = int(max_num_scheduled_tokens == 1 and num_tokens == max_num_scheduled_tokens * num_reqs)
                acr = ";".join(str(int(x)) for x in across.tolist()) if across is not None else ""
                with lock:
                    out().write(f"{time.time():.4f},{int(self.parallel_config.data_parallel_rank)},{st['dummy']},"
                                f"{int(bool(getattr(self, '_afd_is_graph_capturing', False)))},"
                                f"{int(bool(getattr(self, '_is_warmup', False)))},{int(num_tokens)},{int(num_reqs)},"
                                f"{int(max_num_scheduled_tokens)},{uni},{pre},{synced},{int(mode.value)},"
                                f"{int(desc.num_tokens)},{int(bool(ub))},{acr}\n")
            except Exception as e:  # noqa: BLE001
                print(f"[afd-modelog] pid={os.getpid()} record failed: {e!r}", flush=True)
            return r

        _determine_batch_execution_and_padding._afd_ml = True
        C._determine_batch_execution_and_padding = _determine_batch_execution_and_padding
        orig_dummy = C._dummy_run

        def _dummy_run(self, *a, **kw):
            st["dummy"] += 1
            try:
                return orig_dummy(self, *a, **kw)
            finally:
                st["dummy"] -= 1

        C._dummy_run = _dummy_run
        print(f"[afd-modelog] pid={os.getpid()} per-step CUDA-graph decision log -> {OUT}/mode_<pid>.csv", flush=True)

    if name in sys.modules:
        patch(sys.modules[name])
        return

    class _OnImport(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != name:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(fullname)
            if spec is None or spec.loader is None:
                return spec
            orig_exec = spec.loader.exec_module

            def exec_module(module):
                orig_exec(module)
                patch(module)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _OnImport())
