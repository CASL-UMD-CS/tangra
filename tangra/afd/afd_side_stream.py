# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
"""Attention-side AFD sends on a side stream (AFD_SEND_SIDE_STREAM, default 1): removes the DBO transfer-order deadlock.

Problem. With DBO the attention role issues, on ONE CUDA stream,
    ... send(u0,L) ... send(u1,L)  recv(u0,L)  recv(u1,L) ...
while the FFN processes ubatches in order: recv(u0,L) send(u0,L) recv(u1,L) send(u1,L).
The attention's send(u1,L) sits in front of its recv(u0,L); the FFN posts recv(u1,L) only after its send(u0,L), which
needs the attention's recv(u0,L). The cycle resolves only if send(u1,L) completes before its receive is posted, i.e.
within NCCL's in-flight capacity (32 x NCCL_P2P_NET_CHUNKSIZE = 4 MiB by default): hidden-2048 models sit exactly at
4 MiB per ubatch, Mixtral (8 MiB) hung. A plain-NCCL replay of the order reproduces it (1-4 MiB OK, 5 MiB hang).

Fix (no vLLM / plugin file edited). On the attention role every AFD send forks onto a side stream owned by the
current DBO ubatch slot:
    fork.record(compute); side.wait_event(fork); send on side; done.record(side)
and every AFD receive first makes the compute stream wait for that slot's last send:
    compute.wait_event(done); recv on compute
So a pending send never blocks the next receive, the per-communicator order of operations is unchanged (a2e is only
used by sends, e2a only by receives), and the fork/join keeps CUDA-graph capture valid (every captured send of a slot is
followed by a captured receive of the same slot, which joins the side stream back) and makes buffer reuse safe (the
receive writes into the tensor that was sent, and waits for the send first). FFN role: unchanged.

Used by: the plugin's afd_p2p_send / afd_p2p_recv ops (BF16 path; registered here in place of the plugin's
_register_p2p_custom_ops, same names, signatures and mutates_args) and the codec ops in codec_wrapper.py.
"""

import os

import torch

ENABLED = os.environ.get("AFD_SEND_SIDE_STREAM", "1") == "1"
_ROLE = [None]            # set when the AFD connector initialises in this process
_STREAMS = {}             # (device index, slot) -> (side stream, fork event, done event)


def set_role(role):
    _ROLE[0] = role


def active():
    return ENABLED and _ROLE[0] == "attention"


def _slot():
    try:
        from vllm.v1.worker.ubatching import dbo_current_ubatch_id
        return int(dbo_current_ubatch_id())
    except Exception:
        return 0


def _get(device):
    key = (device.index, _slot())
    st = _STREAMS.get(key)
    if st is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"afd_side_stream: first use of slot {key} during CUDA graph capture "
                               "(streams/events must be created by an eager run first)")
        st = (torch.cuda.Stream(device=device), torch.cuda.Event(), torch.cuda.Event())
        _STREAMS[key] = st
    return st


def send(send_fn, device):
    """send_fn(stream) issues the NCCL send on `stream`. Attention role: on the slot's side stream; else current."""
    cur = torch.cuda.current_stream(device)
    if not active():
        send_fn(cur)
        return
    side, fork, done = _get(device)
    fork.record(cur)
    side.wait_event(fork)
    send_fn(side)
    done.record(side)


def join_before_recv(device):
    """Attention role: the compute stream waits for this slot's last send before the receive is issued."""
    if not active():
        return
    _side, _fork, done = _get(device)
    torch.cuda.current_stream(device).wait_event(done)


def patch_p2p_module(mod):
    """Replace the plugin's _register_p2p_custom_ops (connectors/gpu/p2p.py) by one that registers the same two ops
    with side-stream-aware implementations, and record the role at connector init."""
    orig_register = mod._register_p2p_custom_ops

    def _register_p2p_custom_ops():
        if getattr(mod, "_AFD_CUSTOM_OPS_REGISTERED", False):
            return
        if not ENABLED:
            return orig_register()
        from vllm.utils.torch_utils import direct_register_custom_op

        def afd_p2p_send_impl(tensor: torch.Tensor, dst: int, comm_id: int) -> None:
            comm = mod._AFD_COMMUNICATORS.get(comm_id)
            if comm is None:
                raise RuntimeError(f"AFD communicator id {comm_id} is not registered")
            send(lambda s: comm.send(tensor, dst, stream=s), tensor.device)

        def afd_p2p_send_fake(tensor: torch.Tensor, dst: int, comm_id: int) -> None:
            pass

        def afd_p2p_recv_impl(out: torch.Tensor, src: int, comm_id: int) -> None:
            comm = mod._AFD_COMMUNICATORS.get(comm_id)
            if comm is None:
                raise RuntimeError(f"AFD communicator id {comm_id} is not registered")
            join_before_recv(out.device)
            comm.recv(out, src, stream=torch.cuda.current_stream(out.device))

        def afd_p2p_recv_fake(out: torch.Tensor, src: int, comm_id: int) -> None:
            pass

        for name, fn, mut, fake in (("afd_p2p_send", afd_p2p_send_impl, ["tensor"], afd_p2p_send_fake),
                                    ("afd_p2p_recv", afd_p2p_recv_impl, ["out"], afd_p2p_recv_fake)):
            if hasattr(torch.ops.vllm, name):
                raise RuntimeError(f"afd_side_stream: torch.ops.vllm.{name} already registered before the patch")
            direct_register_custom_op(op_name=name, op_func=fn, mutates_args=mut, fake_impl=fake)
        mod._AFD_CUSTOM_OPS_REGISTERED = True
        print(f"[afd-side-stream] pid={os.getpid()} registered afd_p2p_send/recv with attention side-stream sends",
              flush=True)

    mod._register_p2p_custom_ops = _register_p2p_custom_ops

    C = mod.P2pNcclAFDConnector
    orig_init = C.init_afd_connector

    def init_afd_connector(self, *a, **kw):
        set_role(self.afd_config.role)
        return orig_init(self, *a, **kw)

    C.init_afd_connector = init_afd_connector
