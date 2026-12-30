# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
# FFN workspace pre-size + lock (AFD_FFN_WS_LOCK=1, installed by sitecustomize.py).
#
# Why: vLLM's GPUModelRunner locks the shared workspace after warm-up / CUDA-graph capture
# (vllm/v1/worker/gpu_model_runner.py:6836-6838, "Lock workspace to prevent resizing during execution"). The AFD
# plugin's GPUFFNModelRunner does not inherit that path (afd_plugin/v1/worker/ffn_model_runner.py:53), runs no warm-up
# (ffn_worker.py:128-133, profile_run is a no-op at ffn_model_runner.py:125-126) and never locks, so a step larger than
# any seen before reallocates the workspace (vllm/v1/worker/workspace.py:164-180: del + empty_cache + new buffer) while
# fused MoE output is a view into it (fused_moe/modular_kernel.py:1105-1112) and FFN CUDA graphs captured earlier keep
# the old address. Candidate cause of the budget-2048 FFN "illegal memory access".
#
# What: mirrors vLLM's pattern. On the FIRST GPUFFNModelRunner.capture_model call (the first warm-up / capture payload
# from the attention side, before any request traffic), run one local forward of one MoE layer on dummy hidden states
# at the largest token count the FFN can receive per call -- num_attention_ranks x max_num_batched_tokens, i.e. every
# attention rank's full budget in one stage -- so the workspace reaches its maximum size, then lock_workspace(). The
# dummy forward needs no connector traffic: on the FFN role compute_ffn_output is the native MoE block
# (afd_plugin/model_executor/models/deepseek_v2.py:609, qwen3_moe.py:182); the forward context is set up exactly as
# GPUFFNModelRunner._ffn_forward does (ffn_model_runner.py:200-228). After the lock, any larger request raises vLLM's
# AssertionError ("Workspace is locked ...") instead of reallocating under live views.
# If the dummy forward fails, the workspace is NOT locked (behaviour unchanged) and a FAILED line is printed.
#
# DP > 1 fix (seen with DS-MoE-16B 4A4F DP4+EP4 FFN: all 4 ranks "[afd-ws-lock] FAILED ... AssertionError()",
# then vLLM's own warm-up forward asserted at fused_moe/runner/shared_experts.py:165 via moe_runner.py:588): with DP > 1 the
# MoE layer does a naive EP dispatch that all-gathers every DP rank's rows and asserts that this rank's rows equal its entry in
# dp_metadata (distributed/device_communicators/all2all.py:84). The dummy tensor had na x budget rows on every rank while
# the metadata gave each rank its own count (budget), so that check fails (from code; the lock printed only a bare
# AssertionError, so the traceback below confirms it on the next run). Now, with DP > 1, each rank feeds exactly its
# metadata count; after the dispatch the experts see the sum over DP ranks (= na x budget for one FFN rank per attention
# block), the same maximum as before. DP = 1 is unchanged. Instrumentation: full traceback on failure; shared-experts output
# slots (SharedExperts._output, set at shared_experts.py:168/172 and cleared only by .output at moe_runner.py:594) are
# listed before and after the dummy forward, and any slot left occupied is cleared so vLLM's next forward does not assert.
import os
import traceback
import types


def _warm_and_lock(runner):
    import torch
    from vllm.v1.worker import workspace as ws

    from afd_plugin.v1.worker import ffn_model_runner as fmr

    pid = os.getpid()
    try:
        na = int(runner.afd_config.num_attention_ranks)
        budget = int(runner.vllm_config.scheduler_config.max_num_batched_tokens)
        m = na * budget
        layers = sorted(runner.model.get_experts_layer_indices())
        if not layers:
            print(f"[afd-ws-lock] pid={pid} no remote-expert layers; not locking", flush=True)
            return
        layer = layers[0]
        hidden = int(runner.model_config.get_hidden_size())
        dpm = runner._make_ffn_dp_metadata(types.SimpleNamespace(num_tokens_across_dp_cpu=[budget] * na))
        dp = int(runner.vllm_config.parallel_config.data_parallel_size)
        rows = m
        if dp > 1:
            from vllm.distributed.parallel_state import get_dp_group
            rows = int(dpm.num_tokens_across_dp_cpu[get_dp_group().rank_in_group])
        print(f"[afd-ws-lock] pid={pid} dummy forward: dp={dp} rows={rows} dp_counts="
              f"{dpm.num_tokens_across_dp_cpu.tolist()} slots_before={_slots(runner.model)}", flush=True)
        x = torch.zeros((rows, hidden), dtype=runner.dtype, device=runner.device)
        before = _ws_sizes(ws)
        with fmr._ffn_forward_context(runner.vllm_config) as fc:
            if fc is not None:
                fc.dp_metadata = dpm
                fmr._set_moe_layer_index(fc, layer)
            runner.model.compute_ffn_output(x, layer)
        torch.cuda.synchronize(runner.device)
        del x
        after = _ws_sizes(ws)
        ws.lock_workspace()
        print(f"[afd-ws-lock] pid={pid} pre-sized workspace with a {m}-token dummy forward (MoE layer {layer}, "
              f"{na} attention ranks x max_num_batched_tokens {budget}; {rows} rows on this rank): {before} -> {after} MB, "
              f"then lock_workspace()", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[afd-ws-lock] pid={pid} FAILED, workspace NOT locked: {e!r}\n{traceback.format_exc()}", flush=True)
    finally:
        print(f"[afd-ws-lock] pid={pid} slots_after={_slots(runner.model, clear=True)} (occupied slots cleared)", flush=True)


def _slots(model, clear=False):
    """'<n SharedExperts found> occupied=[module[idx], ...]'; clear=True resets occupied slots to None."""
    out, n = [], 0
    try:
        for name, mod in model.named_modules():
            if type(mod).__name__ != "SharedExperts" or not isinstance(getattr(mod, "_output", None), list):
                continue
            n += 1
            for i, t in enumerate(mod._output):
                if t is not None:
                    out.append(f"{name}[{i}]")
                    if clear:
                        mod._output[i] = None
    except Exception as e:  # noqa: BLE001
        out.append(f"n/a ({e!r})")
    return f"{n} SharedExperts occupied={out}"


def _ws_sizes(ws):
    try:
        mgr = ws.current_workspace_manager()
        return [round((t.numel() if t is not None else 0) / 2**20, 1) for t in mgr._current_workspaces]
    except Exception as e:  # noqa: BLE001
        return f"n/a ({e!r})"


def install():
    import importlib.abc
    import importlib.util
    import sys

    name = "afd_plugin.v1.worker.ffn_model_runner"

    def patch(mod):
        C = mod.GPUFFNModelRunner
        if getattr(C.capture_model, "_afd_ws_lock", False):
            return
        orig = C.capture_model

        def capture_model(self, *a, **kw):
            if not getattr(self, "_afd_ws_locked", False):
                self._afd_ws_locked = True
                _warm_and_lock(self)
            return orig(self, *a, **kw)

        capture_model._afd_ws_lock = True
        C.capture_model = capture_model
        print(f"[afd-ws-lock] pid={os.getpid()} GPUFFNModelRunner.capture_model patched", flush=True)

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
