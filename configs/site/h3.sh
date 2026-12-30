# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
# Site profile h3: the H3 platform (H100 nodes, InfiniBand). PLATFORM-SPECIFIC, not a general H100 requirement.
# Sourced by lib_afd_common.sh when TANGRA_SITE_PROFILE=h3. Same settings as the evaluated H3 runs.
#
# NCCL_NET_GDR_LEVEL=LOC: GPU Direct RDMA off for the inter-node AFD transfer.
#   On these nodes the single IB HCA (mlx5_0) shares a PCIe switch (PIX) with one GPU. NCCL enables GPU Direct RDMA only for
#   that GPU, and communication through it fails on H3: a plain NCCL test (no vLLM) gives "ncclRemoteError ... network error"
#   at communicator init for the PIX GPU only, OK with GDR off, and without this setting every AFD pair with a GDRDMA end
#   hangs in its first transfer. Why GDR fails here (driver, ACS / IOMMU) was not determined. Other H100 systems with working GPU Direct RDMA
#   do not need this. Measured cost (64 MiB send/recv): 5.7 GB/s with GDR (GPU0) vs 4.2-4.4 GB/s without.
NCCL_TRANSPORT_EXPORTS="$NCCL_TRANSPORT_EXPORTS NCCL_NET_GDR_LEVEL=LOC"
echo "site profile h3: NCCL_NET_GDR_LEVEL=LOC (GPU Direct RDMA off; H3-specific)"
#
# fuse_allreduce_rms off (vLLM compilation pass_config): vLLM turns this fusion on by default for TP > 1 on SM90 / SM100 with
#   flashinfer (vllm/config/vllm.py:131-151), so it is active on H100 and never on A100 (SM80). On H3 the attention
#   server (TP2, BF16) failed at start-up with "trtllm_mnnvl_allreduce_fusion failed with error code an illegal memory access";
#   with the pass off the same smoke test passed, and every evaluated H3 run had it off. The cause inside the
#   fused all-reduce was not determined; observed on H3 only.
GRAPH_FLAGS_FULL='--max-cudagraph-capture-size 256 --compilation-config "{\"cudagraph_mode\": \"FULL_DECODE_ONLY\", \"cudagraph_capture_sizes\":[1,2,4,8,16,32,64,128,256], \"pass_config\": {\"fuse_allreduce_rms\": false}}"'
GRAPH_FLAGS_64ONLY='--max-cudagraph-capture-size 64 --compilation-config "{\"cudagraph_mode\": \"FULL_DECODE_ONLY\", \"cudagraph_capture_sizes\":[64], \"pass_config\": {\"fuse_allreduce_rms\": false}}"'
echo "site profile h3: fuse_allreduce_rms off"
