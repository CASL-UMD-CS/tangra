# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
# Site profile h1: the H1 platform (A6000 nodes, RoCE: no InfiniBand and no ib0 interface).
# Sourced by lib_afd_common.sh when TANGRA_SITE_PROFILE=h1. Same network settings as the evaluated H1 runs.
#
# The launcher takes the node addresses and the IB device from ib0. A RoCE cluster has no ib0, so this profile takes them
# from the Ethernet interface that carries RoCE instead. Set these for your cluster (`ip -4 addr`, `ls /sys/class/infiniband`):
#   TANGRA_ROCE_IFACE   Ethernet interface with the node's IPv4 address   (default bond0)
#   TANGRA_ROCE_HCA     RDMA device of that interface                     (default mlx5_bond_0)
#   TANGRA_ROCE_GID     RoCE v2 / IPv4 GID index of the device            (default: read from the nodes; must be equal on both)
: "${TANGRA_ROCE_IFACE:=bond0}" "${TANGRA_ROCE_HCA:=mlx5_bond_0}"
_roce_ip() { srun --nodes=1 --ntasks=1 -w "$1" bash -c "ip -4 -o addr show $TANGRA_ROCE_IFACE | awk '{print \$4}' | cut -d/ -f1 | head -1"; }
_roce_gid() { srun --nodes=1 --ntasks=1 -w "$1" bash -c "
    d=/sys/class/infiniband/$TANGRA_ROCE_HCA/ports/1
    for g in \$d/gids/*; do i=\$(basename \$g); [ \"\$(cat \$d/gid_attrs/types/\$i 2>/dev/null)\" = 'RoCE v2' ] || continue
        case \$(cat \$g) in 0000:0000:0000:0000:0000:ffff:*) echo \$i; break ;; esac; done"; }
NODE0_IB=$(_roce_ip "$NODE0"); NODE1_IB=$(_roce_ip "$NODE1")
[ -n "$NODE0_IB" ] && [ -n "$NODE1_IB" ] || { echo "site profile h1: no IPv4 address on $TANGRA_ROCE_IFACE (set TANGRA_ROCE_IFACE)"; return 1; }
if [ -z "${TANGRA_ROCE_GID:-}" ]; then
    TANGRA_ROCE_GID=$(_roce_gid "$NODE0"); _gid1=$(_roce_gid "$NODE1")
    [ -n "$TANGRA_ROCE_GID" ] && [ "$TANGRA_ROCE_GID" = "$_gid1" ] || {
        echo "site profile h1: RoCE v2 GID index of $TANGRA_ROCE_HCA missing or different on the two nodes ('$TANGRA_ROCE_GID' / '$_gid1')"; return 1; }
fi
# Later assignments override the ib0 ones of the launcher. ulimit -l: NCCL registers its buffers with the RDMA device and fails
# with ENOMEM under a small locked-memory limit (seen with a soft limit of 8 MB in Slurm steps).
NCCL_TRANSPORT_EXPORTS="ulimit -l unlimited; $NCCL_TRANSPORT_EXPORTS NCCL_IB_HCA=$TANGRA_ROCE_HCA NCCL_IB_GID_INDEX=$TANGRA_ROCE_GID NCCL_SOCKET_IFNAME=$TANGRA_ROCE_IFACE"
echo "site profile h1: addresses $NODE0_IB / $NODE1_IB on $TANGRA_ROCE_IFACE, RoCE device $TANGRA_ROCE_HCA, GID index $TANGRA_ROCE_GID"
