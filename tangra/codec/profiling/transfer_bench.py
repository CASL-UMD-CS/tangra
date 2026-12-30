# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
"""
F3 transfer benchmark (replaces gpu_transfer_bench.py for Run F).

One packed contiguous uint8 buffer per transfer; one device-to-device operation per direction;
round trip = GPU0 -> GPU1 then GPU1 -> GPU0. Sizes 1 KB .. 16 MB in powers of two. No codec
compute is included anywhere — this measures the wire only.

Two transports, both on the two GPUs of one allocation:
  copy   : dst.copy_(src) across devices (CUDA peer copy if P2P is enabled, otherwise the
           driver stages through host memory — recorded as p2p_access)
  nccl   : torch.distributed NCCL send/recv between two processes (what a serving stack uses)

One-way time = RTT / 2. Fit t(s) = alpha + s / beta by least squares on one-way times (all sizes),
and also report alpha from the smallest message and beta from the >= 4 MB messages.
The interconnect is recorded from `nvidia-smi topo -m` and the P2P capability query.

Usage (needs 2 visible GPUs):
    python profiling/transfer_bench.py [--out results/codec_2026-09/13_runF_decode_regime/transfer_bench.json]
"""

import os
import sys
import json
import time
import socket
import argparse
import subprocess
import numpy as np
import torch

SIZES = [2 ** i for i in range(10, 25)]            # 1 KB .. 16 MB


MIN_WINDOW_S = 0.15          # each size is timed over at least this long
WARM_S = 0.2                 # 16 MB ping-pong before each size, so the PCIe link is at full speed (not a power-saving state)


def link_gen():
    q = subprocess.run(["nvidia-smi", "--query-gpu=pcie.link.gen.current,pcie.link.width.current", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout.strip().replace("\n", " | ")
    return q


def timed(fn, sync, min_window=MIN_WINDOW_S):
    """Run fn repeatedly for >= min_window seconds; return mean seconds per call."""
    n, total = 16, 0.0
    while True:
        sync(); t0 = time.perf_counter()
        for _ in range(n):
            fn()
        sync(); total = time.perf_counter() - t0
        if total >= min_window:
            return total / n
        n *= 2


def fit(sizes, one_way_s):
    s, t = np.array(sizes, float), np.array(one_way_s)
    A = np.vstack([np.ones_like(s), s]).T
    # weight by 1/t so small messages (where alpha lives) are not swamped by large-message residuals
    w = 1 / t
    (alpha, inv_beta), *_ = np.linalg.lstsq(A * w[:, None], t * w, rcond=None)
    big = s >= (1 << 22)
    return {"alpha_us": float(alpha * 1e6), "beta_GBps": float(1 / inv_beta / 1e9),
            "alpha_us_smallest_msg": float(t[0] * 1e6),
            "beta_GBps_ge4MB": float(np.mean(s[big] / t[big]) / 1e9),
            "fit": "one-way t = alpha + bytes/beta, least squares with relative (1/t) weighting over 1 KB..16 MB",
            "max_rel_residual": float(np.max(np.abs((alpha + s * inv_beta) - t) / t))}


def bench_copy(order):
    a = {sz: torch.empty(sz, dtype=torch.uint8, device="cuda:0") for sz in SIZES}
    b = {sz: torch.empty(sz, dtype=torch.uint8, device="cuda:1") for sz in SIZES}
    sync = lambda: (torch.cuda.synchronize(0), torch.cuda.synchronize(1))
    big = SIZES[-1]
    rtt, gens = {}, {}
    for sz in order:
        timed(lambda: (b[big].copy_(a[big]), a[big].copy_(b[big])), sync, WARM_S)
        rtt[sz] = timed(lambda: (b[sz].copy_(a[sz]), a[sz].copy_(b[sz])), sync)
        gens[sz] = link_gen()                      # queried after timing so it adds no idle gap before it
        print(f"copy {sz:>9d} B  RTT {rtt[sz]*1e6:9.1f} us  one-way eff {sz/(rtt[sz]/2)/1e9:7.2f} GB/s  link {gens[sz]}", flush=True)
    return [rtt[sz] for sz in SIZES], gens


def _nccl_worker(rank, port, q, order, host="127.0.0.1", world_size=2, device=None):
    import torch.distributed as dist
    device = rank if device is None else device
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", init_method=f"tcp://{host}:{port}", rank=rank, world_size=world_size)
    peer = 1 - rank
    rtt = {}
    bufs = {sz: torch.empty(sz, dtype=torch.uint8, device=f"cuda:{device}") for sz in SIZES}
    def rt(buf):
        if rank == 0:
            dist.send(buf, peer); dist.recv(buf, peer)
        else:
            dist.recv(buf, peer); dist.send(buf, peer)
    def run(buf, window):
        # fixed iteration count agreed by both ranks: rank 0 calibrates, broadcasts n
        n = torch.tensor([0], device=f"cuda:{device}")
        if rank == 0:
            torch.cuda.synchronize(); t0 = time.perf_counter(); k = 0
            while time.perf_counter() - t0 < 0.02:
                dist.send(n, peer); rt(buf); k += 1
            n[0] = -1; dist.send(n, peer)
            torch.cuda.synchronize()
            n[0] = max(16, int(k * window / 0.02))
            dist.send(n, peer)
        else:
            while True:
                dist.recv(n, peer)
                if n.item() == -1:
                    break
                rt(buf)
            dist.recv(n, peer)
        iters = int(n.item())
        dist.barrier(); torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(iters):
            rt(buf)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters
    for sz in order:
        run(bufs[SIZES[-1]], WARM_S)
        rtt[sz] = run(bufs[sz], MIN_WINDOW_S)
        if rank == 0:
            print(f"nccl {sz:>9d} B  RTT {rtt[sz]*1e6:9.1f} us  one-way eff {sz/(rtt[sz]/2)/1e9:7.2f} GB/s", flush=True)
    rtt = [rtt[sz] for sz in SIZES]
    if rank == 0 and q is not None:
        q.put(rtt)
    dist.barrier()
    dist.destroy_process_group()
    return rtt


def bench_nccl(order):
    """Single-node: spawn both ranks as local processes on cuda:0/cuda:1."""
    import torch.multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = 29500 + os.getpid() % 1000
    ps = [ctx.Process(target=_nccl_worker, args=(r, port, q, order)) for r in range(2)]
    for p in ps:
        p.start()
    rtt = q.get()
    for p in ps:
        p.join()
    return rtt


def bench_nccl_cross_node(order, rank, world_size, host, port, device):
    """Cross-node: this process IS one rank; no local spawn, no queue.

    Every rank runs the same timing loop and returns its own rtt list (the
    values are symmetric round-trip times, so rank 0's list is what gets
    reported). Rank 0 still needs its NCCL peer's process running on the
    other node for send/recv to complete, but no data is exchanged out of
    band -- only rank 0's return value is used by main().
    """
    return _nccl_worker(rank, port, None, order, host=host, world_size=world_size, device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/codec_2026-09/13_runF_decode_regime/transfer_bench.json")
    ap.add_argument("--transports", default="copy,nccl")
    ap.add_argument("--cross-node", action="store_true",
                     help="Run the nccl transport across two nodes (one GPU per process) instead of "
                          "spawning both ranks locally. Disables the copy transport and the local "
                          "P2P/NVLink-only diagnostics, which are meaningless across nodes.")
    ap.add_argument("--rank", type=int, default=int(os.environ.get("RANK", "-1")))
    ap.add_argument("--world-size", type=int, default=int(os.environ.get("WORLD_SIZE", "2")))
    ap.add_argument("--master-addr", default=os.environ.get("MASTER_ADDR", ""))
    ap.add_argument("--master-port", type=int, default=int(os.environ.get("MASTER_PORT", "29500")))
    ap.add_argument("--device", type=int, default=int(os.environ.get("LOCAL_RANK", "0")),
                     help="Local CUDA device index for this process (cross-node mode).")
    args = ap.parse_args()

    if args.cross_node:
        assert args.rank in (0, 1), "--cross-node needs --rank/RANK in {0,1}"
        assert args.master_addr, "--cross-node needs --master-addr/MASTER_ADDR"
        assert torch.cuda.device_count() >= 1, "needs at least one visible GPU"
        topo = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True).stdout
        env = {"pcie_link_idle": link_gen(), "host": socket.gethostname(), "rank": args.rank,
               "gpu": torch.cuda.get_device_name(args.device), "nvidia_smi_topo": topo,
               "torch": torch.__version__, "nccl": ".".join(map(str, torch.cuda.nccl.version())),
               "master_addr": args.master_addr, "note": "cross-node run: no local P2P/NVLink, copy transport skipped"}
        if args.rank == 0:
            print(topo)
        res = {"env": env, "sizes_bytes": SIZES, "codec_compute": "EXCLUDED (not measured)", "transports": {}}
        for oname, order in (("ascending", SIZES), ("descending", SIZES[::-1])):
            rtt = bench_nccl_cross_node(order, args.rank, args.world_size, args.master_addr,
                                        args.master_port + (oname == "descending"), args.device)   # own port for the 2nd sweep (re-init race)
            if args.rank != 0:
                continue
            one = [r / 2 for r in rtt]
            res["transports"][f"nccl_{oname}"] = {"rtt_us": [r * 1e6 for r in rtt], "one_way_us": [o * 1e6 for o in one],
                                                   "fit": fit(SIZES, one), "pcie_link_during": None}
            print("nccl", oname, json.dumps(res["transports"][f"nccl_{oname}"]["fit"], indent=1), flush=True)
        if args.rank == 0:
            one = [min(a, b) for a, b in zip(res["transports"]["nccl_ascending"]["one_way_us"],
                                              res["transports"]["nccl_descending"]["one_way_us"])]
            res["transports"]["nccl"] = {"one_way_us": one, "fit": fit(SIZES, [o * 1e-6 for o in one]),
                                         "note": "per-size min over ascending/descending sweeps, link pre-warmed before each size"}
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            json.dump(res, open(args.out, "w"), indent=2)
            print("wrote", args.out)
        return

    assert torch.cuda.device_count() >= 2, "needs two GPUs"
    topo = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True).stdout
    link = subprocess.run(["nvidia-smi", "nvlink", "-s"], capture_output=True, text=True).stdout
    env = {"pcie_link_idle": link_gen(), "host": socket.gethostname(), "gpus": [torch.cuda.get_device_name(i) for i in range(2)],
           "p2p_access_0_to_1": torch.cuda.can_device_access_peer(0, 1),
           "p2p_access_1_to_0": torch.cuda.can_device_access_peer(1, 0),
           "nvidia_smi_topo": topo, "nvlink_status": link.strip() or "(no NVLink reported)",
           "torch": torch.__version__, "nccl": ".".join(map(str, torch.cuda.nccl.version()))}
    print(topo); print("P2P:", env["p2p_access_0_to_1"], env["p2p_access_1_to_0"])
    res = {"env": env, "sizes_bytes": SIZES, "codec_compute": "EXCLUDED (not measured)", "transports": {}}
    for tr in args.transports.split(","):
        for oname, order in (("ascending", SIZES), ("descending", SIZES[::-1])):
            gens = None
            if tr == "copy":
                rtt, gens = bench_copy(order)
            else:
                rtt = bench_nccl(order)
            one = [r / 2 for r in rtt]
            res["transports"][f"{tr}_{oname}"] = {"rtt_us": [r * 1e6 for r in rtt], "one_way_us": [o * 1e6 for o in one],
                                                  "fit": fit(SIZES, one), "pcie_link_during": gens}
            print(tr, oname, json.dumps(res["transports"][f"{tr}_{oname}"]["fit"], indent=1), flush=True)
        # combined estimate: per-size minimum over the two orders
        one = [min(a, b) for a, b in zip(res["transports"][f"{tr}_ascending"]["one_way_us"],
                                          res["transports"][f"{tr}_descending"]["one_way_us"])]
        res["transports"][tr] = {"one_way_us": one, "fit": fit(SIZES, [o * 1e-6 for o in one]),
                                 "note": "per-size min over ascending/descending sweeps, link pre-warmed before each size"}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
