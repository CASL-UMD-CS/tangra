# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
# Transfer timing for AFD P2P send/recv (AFD_XFER_MONKEYPATCH=1), shared by
# sitecustomize.py (native BF16 path) and codec_wrapper.py (codec path).
#
# Replaces the earlier version, which had two defects:
#  1. It drained with torch.cuda.synchronize() every 20 calls from inside the
#     forward. Under DBO that runs in a ubatch thread and can wait on work the
#     other ubatch has not enqueued yet -> hang. Now: a daemon thread waits on
#     each end event (cudaEventSynchronize blocks only that thread) and appends
#     one JSON line per transfer. Nothing in the forward path blocks.
#  2. It reported the sender's NCCL send-kernel time (median 19 us) as the
#     transfer time. For messages this size NCCL's send kernel finishes once the
#     data is handed to its proxy/FIFO, before delivery, so that is a LOWER
#     bound. The receiver's recv-kernel time runs until the data has landed but
#     also includes waiting for the sender to start, so it is an UPPER bound.
#     Both are logged, labelled, and paired by per-direction sequence number;
#     true wire time needs a common clock (nsys) or the stage-2a microbenchmark.
# Arming (AFD_XFER_ARM=<path>, required): nothing is recorded and the writer thread
# is not started until that file exists; the job creates it once the server is
# healthy. Reason: torch.cuda.graph captures in "global" mode, which
# forbids blocking CUDA calls from ANY thread during a capture; the writer thread's
# cudaEventSynchronize ran while the FFN was capturing and invalidated that capture
# (FFN died with custom_all_reduce.cuh:434 'invalid argument' at capture end). vLLM
# captures only at start-up, so arming after "healthy" keeps the thread out of it.
# Transfers inside CUDA-graph capture are skipped (events there are graph nodes
# and cannot be timed), so graph-mode replays are NOT covered -- only eager and
# compiled-prefill transfers.
#
# Output: $AFD_XFER_LOG_DIR/xfer_<host>_<pid>.jsonl, one object per transfer:
# {"seq", "kind": "send"|"recv", "peer", "bytes", "gpu_ms", "bound": "lower"|"upper", "ubatch"}.

import json
import os
import queue
import socket
import threading

ENABLED = os.environ.get("AFD_XFER_MONKEYPATCH") == "1"
_ARM = os.environ.get("AFD_XFER_ARM", "")
_armed = [False]
_q: "queue.Queue" = queue.Queue()
_started = [False]
_seq = {"send": 0, "recv": 0}


def _writer():
    path = os.path.join(os.environ.get("AFD_XFER_LOG_DIR", "."),
                        f"xfer_{socket.gethostname()}_{os.getpid()}.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        while True:
            start, end, rec = _q.get()
            end.synchronize()
            rec["gpu_ms"] = round(start.elapsed_time(end), 5)
            f.write(json.dumps(rec) + "\n")
            f.flush()


def timed(kind, nbytes, peer, fn):
    """Run fn() (which enqueues one NCCL send/recv on the current stream) and time it on the GPU."""
    if not ENABLED:
        return fn()
    if not _armed[0]:
        if not (_ARM and os.path.exists(_ARM)):
            return fn()
        _armed[0] = True
    import torch

    if torch.cuda.is_current_stream_capturing():
        return fn()
    if not _started[0]:
        _started[0] = True
        threading.Thread(target=_writer, name="afd-xfer-timing", daemon=True).start()
    try:
        from vllm.v1.worker.ubatching import dbo_current_ubatch_id
        ub = dbo_current_ubatch_id()
    except Exception:
        ub = None
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    out = fn()
    end.record()
    _seq[kind] += 1
    _q.put((start, end, {"seq": _seq[kind], "kind": kind, "peer": peer, "bytes": nbytes,
                         "bound": "lower" if kind == "send" else "upper", "ubatch": ub}))
    return out
