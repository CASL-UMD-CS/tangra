# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
# Shared helpers for AFD 2-node IB job scripts. Source this after setting
# SLURM_JOB_ID (i.e. from inside an sbatch script). Not executable on its own.

# Release configuration (the paper's runs used fixed cluster paths here; the release reads them from the environment):
#   TANGRA_ROOT     this repository (default: two levels above this file's directory, tangra/launcher/)
#   TANGRA_SITE_ENV optional site file to source first (sets PROJ, HF_HOME, caches, account ...)
#   PROJ           directory holding containers/<SIF>, venv-afd-026/ (afd-plugin venv) and hf_cache/
#   TANGRA_APPTAINER_MODULE  module to load for apptainer (empty = none)
TANGRA_ROOT="${TANGRA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
[ -n "${TANGRA_SITE_ENV:-}" ] && source "$TANGRA_SITE_ENV"
: "${PROJ:?set PROJ (directory with containers/, venv-afd-026/, hf_cache/) or TANGRA_SITE_ENV}"
: "${HF_HOME:=$PROJ/hf_cache}"
export HF_HOME
[ -n "${TANGRA_APPTAINER_MODULE-apptainer/1.3.6}" ] && module load "${TANGRA_APPTAINER_MODULE-apptainer/1.3.6}"

SIF="${TANGRA_SIF:-$PROJ/containers/vllm-openai_v0.26.0.sif}"
VENV="${TANGRA_VENV:-$PROJ/venv-afd-026}"
PYSPY="$VENV/bin/py-spy"
BIND="${TANGRA_BIND:-$TANGRA_ROOT:$TANGRA_ROOT,$PROJ:$PROJ}"
RUN="apptainer exec --nv --bind $BIND $SIF"
MODEL_PATH=${AFD_MODEL_PATH:-$(ls -d "$HF_HOME"/hub/models--deepseek-ai--DeepSeek-V2-Lite/snapshots/*/)}   # AFD_MODEL_PATH overrides (new models)
# model key for the rate controller's per-model quality costs (configs/controller/rc_quality_l0_v1.env, set in lib_presets.sh); set AFD_MODEL_KEY
# for other models, the default model here is DeepSeek-V2-Lite
[ -z "${AFD_MODEL_PATH:-}" ] && export AFD_MODEL_KEY=${AFD_MODEL_KEY:-ds_v2_lite}
CODEC_PATH="${TANGRA_CODEC_PATH:-$TANGRA_ROOT/tangra/codec/profiling}"   # served kernels: tangra/codec/profiling/g_kernels.py (574aff78 without its license header)
# Triton's compiled-kernel cache: node-local. The default (~/.triton/cache) is often on a file system shared by the nodes; the two
# servers then compile the same kernels at the same time on their first start, and one can fail with "OSError: [Errno 116] Stale file handle".
TRITON_CACHE="${TRITON_CACHE_DIR:-/tmp/tangra_triton_cache_$(id -u)}"
DBO_ON="--enable-dbo --dbo-decode-token-threshold 2 --dbo-prefill-token-threshold 12"
# Capture sizes must be at most 2x apart when DBO is on: a decode batch of n tokens is padded to the
# next size P and split at P/2; if n <= P/2 the 2nd ubatch is empty, the split is cancelled, and vLLM
# runs that batch WITHOUT a graph because size P only has a split graph
# (vllm/v1/worker/gpu_ubatch_wrapper.py:447-461). With the old [4,8,32,...] list, batches of 2 and
# 9-16 tokens never replayed under DBO (c=16 with DBO on: 0 replays, TPOT 59.5 ms vs 23.6 ms).
GRAPH_FLAGS_FULL='--max-cudagraph-capture-size 256 --compilation-config "{\"cudagraph_mode\": \"FULL_DECODE_ONLY\", \"cudagraph_capture_sizes\":[1,2,4,8,16,32,64,128,256]}"'
GRAPH_FLAGS_64ONLY='--max-cudagraph-capture-size 64 --compilation-config "{\"cudagraph_mode\": \"FULL_DECODE_ONLY\", \"cudagraph_capture_sizes\":[64]}"'

NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
NODE0="${NODES[0]}"
NODE1="${NODES[1]}"
echo "NODE0=$NODE0 NODE1=$NODE1"

_ib0_ip() { srun --nodes=1 --ntasks=1 -w "$1" bash -c "ip -4 addr show ib0 | grep -oP 'inet \K[0-9.]+'"; }
NODE0_IB=$(_ib0_ip "$NODE0")
NODE1_IB=$(_ib0_ip "$NODE1")
echo "NODE0_IB=$NODE0_IB NODE1_IB=$NODE1_IB"

# AFD_TRANSPORT=ib (default): NCCL over InfiniBand verbs (mlx5_2, bootstrap on ib0).
# AFD_TRANSPORT=eth: NCCL_IB_DISABLE=1, NCCL sockets over the node's Ethernet interface
# (auto-detected on NODE0 as the first non-ib global IPv4 interface, as in stage 2a,
# where it was eno12399np0). The AFD TCPStore still binds to the ib0 IPs.
if [ "${AFD_TRANSPORT:-ib}" = "eth" ]; then
    ETH_IFACE=$(srun --nodes=1 --ntasks=1 -w "$NODE0" bash -c "ip -4 -o addr show scope global | grep -v ' ib[0-9]' | head -1 | cut -d' ' -f2")
    [ -n "$ETH_IFACE" ] || { echo "FATAL: no Ethernet interface found on $NODE0"; exit 1; }
    NCCL_TRANSPORT_EXPORTS="export NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=$ETH_IFACE"
else
    # IB HCA = the adapter behind ib0 on EACH node, evaluated on that node when the server starts (A100 nodes: mlx5_2;
    # H100 nodes: not assumed). The literal $(...) is expanded by the node's shell, not here.
    NCCL_TRANSPORT_EXPORTS='export NCCL_IB_HCA=$(ls /sys/class/net/ib0/device/infiniband 2>/dev/null | head -1) NCCL_SOCKET_IFNAME=ib0'
    for _n in "$NODE0" "$NODE1"; do
        echo "IB HCA behind ib0 on $_n: $(srun --nodes=1 --ntasks=1 -w "$_n" bash -c 'ls /sys/class/net/ib0/device/infiniband 2>/dev/null | head -1')"
    done
fi
# (The DBO transfer-order deadlock is handled by attention-side side-stream sends, tangra/afd/afd_side_stream.py, so
# NCCL_P2P_NET_CHUNKSIZE is not changed here.)
# AFD_NCCL_DEBUG=1: NCCL INIT/NET info, so a log shows which transport NCCL actually picked.
[ "${AFD_NCCL_DEBUG:-0}" = "1" ] && NCCL_TRANSPORT_EXPORTS="$NCCL_TRANSPORT_EXPORTS NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET"
# Platform-specific launch settings: TANGRA_SITE_PROFILE=<name> sources configs/site/<name>.sh (unset or "none" = no profile;
# h3 = the settings of the H3 platform, H100 with InfiniBand). Never selected automatically.
if [ -n "${TANGRA_SITE_PROFILE:-}" ] && [ "$TANGRA_SITE_PROFILE" != none ]; then
    source "$TANGRA_ROOT/configs/site/${TANGRA_SITE_PROFILE}.sh" || { echo "FATAL: site profile $TANGRA_SITE_PROFILE"; exit 1; }
fi
echo "AFD_TRANSPORT=${AFD_TRANSPORT:-ib}: $NCCL_TRANSPORT_EXPORTS"

# afd_launch_pair codec_bits codec_direction graph_flag dbo_flag label http_port afd_port trace(0/1)
# Sets READY, HOST, ATTN_SRUN_PID, FFN_SRUN_PID.
# Optional AFD_EXTRA_ATTN_ARGS: extra vllm serve flags for the attention role only (default none).
# Optional AFD_EXTRA_ARGS: extra vllm serve flags for BOTH roles (e.g. --language-model-only for Qwen3.5/3.6).
afd_launch_pair() {
    local codec_bits="$1" codec_dir="$2" graph_flag="$3" dbo_flag="$4" label="$5" http_port="$6" afd_port="$7" trace="$8"
    local attn_log="$OUTDIR/${label}_attn.log" ffn_log="$OUTDIR/${label}_ffn.log"
    local trace_env=""
    if [ "$trace" == "1" ]; then
        trace_env="export AFD_CODEC_TRACE=1 AFD_CODEC_LOG_DIR=\"$OUTDIR/trace_${label}\";"
    fi

    srun --nodes=1 --ntasks=1 -w "$NODE1" bash -c "
        $RUN bash -c '
            export PATH=\"$VENV/bin:\$PATH\"
            export PYTHONPATH=\"$TANGRA_ROOT/tangra/afd:$TANGRA_ROOT/tangra/controller\"
            export AFD_CODEC_BITS=$codec_bits AFD_CODEC_DIRECTION=$codec_dir AFD_CODEC_PATH=\"$CODEC_PATH\"
            export AFD_RENDEZVOUS_TIMEOUT_S=${AFD_RENDEZVOUS_TIMEOUT_S:-600}
            export AFD_GRAPH_REPLAY_LOG=1
            export AFD_CODEC_SLOT=${AFD_CODEC_SLOT:-dbo}
            export TRITON_CACHE_DIR=\"$TRITON_CACHE\"
            $trace_env
            export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
            $NCCL_TRANSPORT_EXPORTS
            CUDA_VISIBLE_DEVICES=0,1 vllm serve \"$MODEL_PATH\" \
                --data-parallel-size 1 --tensor-parallel-size 2 --enable-expert-parallel \
                --additional-config \"{\\\"afd\\\": {\\\"role\\\": \\\"ffn\\\", \\\"connector\\\": \\\"P2pNcclAFDConnector\\\", \\\"host\\\": \\\"$NODE1_IB\\\", \\\"port\\\": $afd_port, \\\"num_attention_ranks\\\": 2, \\\"num_ffn_ranks\\\": 2}}\" \
                $dbo_flag --max-num-seqs 256 $graph_flag ${AFD_EXTRA_ARGS:-} \
                --host $NODE1_IB --port $http_port --trust-remote-code
        '
    " > "$ffn_log" 2>&1 &
    FFN_SRUN_PID=$!

    for i in $(seq 1 90); do
        srun --nodes=1 --ntasks=1 -w "$NODE0" bash -c "$RUN bash -c 'python3 -c \"
import socket
s=socket.socket(); s.settimeout(3); s.connect((\\\"$NODE1_IB\\\", $afd_port))\"'" >/dev/null 2>&1 && break
        kill -0 "$FFN_SRUN_PID" 2>/dev/null || { echo "$label: FFN server exited before its rendezvous port opened"; break; }
        sleep 10
    done

    srun --nodes=1 --ntasks=1 -w "$NODE0" bash -c "
        $RUN bash -c '
            export PATH=\"$VENV/bin:\$PATH\"
            export PYTHONPATH=\"$TANGRA_ROOT/tangra/afd:$TANGRA_ROOT/tangra/controller\"
            export AFD_CODEC_BITS=$codec_bits AFD_CODEC_DIRECTION=$codec_dir AFD_CODEC_PATH=\"$CODEC_PATH\"
            export AFD_RENDEZVOUS_TIMEOUT_S=${AFD_RENDEZVOUS_TIMEOUT_S:-600}
            export AFD_GRAPH_REPLAY_LOG=1
            export AFD_CODEC_SLOT=${AFD_CODEC_SLOT:-dbo}
            export TRITON_CACHE_DIR=\"$TRITON_CACHE\"
            $trace_env
            export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
            $NCCL_TRANSPORT_EXPORTS
            CUDA_VISIBLE_DEVICES=0,1 vllm serve \"$MODEL_PATH\" \
                --data-parallel-size 1 --tensor-parallel-size 2 --enable-expert-parallel \
                --additional-config \"{\\\"afd\\\": {\\\"role\\\": \\\"attention\\\", \\\"connector\\\": \\\"P2pNcclAFDConnector\\\", \\\"host\\\": \\\"$NODE1_IB\\\", \\\"port\\\": $afd_port, \\\"num_attention_ranks\\\": 2, \\\"num_ffn_ranks\\\": 2}}\" \
                $dbo_flag --max-num-seqs 256 $graph_flag ${AFD_EXTRA_ARGS:-} ${AFD_EXTRA_ATTN_ARGS:-} \
                --host $NODE0_IB --port $http_port --trust-remote-code
        '
    " > "$attn_log" 2>&1 &
    ATTN_SRUN_PID=$!

    # AFD_READY_MIN (default 15; start-up can take 5-10 min, so a shorter limit can stop healthy servers): give up
    # after this many minutes (one stack dump then).
    # AFD_PYSPY_EVERY_S (default off): also dump both nodes' stacks every N s while waiting (pyspy_<label>_t<secs>/).
    READY=0
    local limit_s=$(( ${AFD_READY_MIN:-15} * 60 )) every=${AFD_PYSPY_EVERY_S:-0} t0=$SECONDS
    local next=${AFD_PYSPY_EVERY_S:-0}
    while true; do
        curl -sf "http://$NODE0_IB:$http_port/health" >/dev/null 2>&1 && { READY=1; break; }
        # fail fast: a server that exited will never become healthy
        if ! kill -0 "$FFN_SRUN_PID" 2>/dev/null || ! kill -0 "$ATTN_SRUN_PID" 2>/dev/null; then
            echo "$label: a server exited before becoming healthy (ffn alive=$(kill -0 "$FFN_SRUN_PID" 2>/dev/null && echo 1 || echo 0)," \
                 "attn alive=$(kill -0 "$ATTN_SRUN_PID" 2>/dev/null && echo 1 || echo 0)) after $(( SECONDS - t0 ))s -- see ${label}_{ffn,attn}.log"
            break
        fi
        local el=$(( SECONDS - t0 ))
        if [ "$every" -gt 0 ] && [ "$el" -ge "$next" ] && [ "$el" -lt "$limit_s" ]; then
            echo "$label: not healthy after ${el}s -- periodic stack dump"
            afd_pyspy_dump_all "${label}_t${el}"
            next=$(( next + every ))
        fi
        if [ "$(( SECONDS - t0 ))" -ge "$limit_s" ]; then
            echo "$label: not healthy after ${AFD_READY_MIN:-15} min -- dumping py-spy stacks on both nodes, then giving up"
            afd_pyspy_dump_all "$label"
            break
        fi
        sleep 10
    done
    HOST=$NODE0_IB
}

# afd_pyspy_dump_all label -- py-spy `dump` on every process of THIS job on
# BOTH nodes, saved to $OUTDIR/pyspy_<label>/<node>_<pid>.stack. Scoped to
# the job (scontrol listpids, falling back to /proc/<pid>/cgroup containing
# job_<id>; proctrack/cgroup puts every step's processes there), not to the
# user: with two jobs of the same user on one node, an unscoped dump mixes
# their processes. Not filtered
# by name either: vLLM retitles EngineCore/Worker processes ("VLLM::..."),
# which a `pgrep -f python3` misses. py-spy errors harmlessly on non-python.
afd_pyspy_dump_all() {
    local label="$1" dpids=""
    mkdir -p "$OUTDIR/pyspy_${label}"
    for node in "$NODE0" "$NODE1"; do
        timeout 90 srun --overlap --mem=0 --nodes=1 --ntasks=1 -w "$node" bash -c "
            pids=\$(scontrol listpids $SLURM_JOB_ID 2>/dev/null | awk 'NR>1 && \$1 ~ /^[0-9]+\$/ {print \$1}')
            method=listpids
            [ -n \"\$pids\" ] || { method=cgroup; pids=\$(grep -l 'job_$SLURM_JOB_ID/' /proc/[0-9]*/cgroup 2>/dev/null | cut -d/ -f3); }
            echo \"method=\$method n=\$(echo \$pids | wc -w)\" > '$OUTDIR/pyspy_${label}'/_method_${node}.txt
            # GPU state at dump time (AFD_PYSPY_NATIVE=1 also adds native C/C++ frames to every stack)
            nvidia-smi --query-gpu=index,pci.bus_id,utilization.gpu,memory.used --format=csv > '$OUTDIR/pyspy_${label}'/_nvsmi_${node}.txt 2>&1
            nvidia-smi --query-compute-apps=pid,gpu_bus_id,used_memory --format=csv >> '$OUTDIR/pyspy_${label}'/_nvsmi_${node}.txt 2>&1
            for pid in \$(echo \$pids | tr ' ' '\n' | sort -un); do
                timeout 40 '$PYSPY' dump ${AFD_PYSPY_NATIVE:+--native} --pid \"\$pid\" > '$OUTDIR/pyspy_${label}'/${node}_\${pid}.stack 2>&1
            done
        " &
        dpids="$dpids $!"
    done
    # wait only for the two dump steps: a bare `wait` also waits for the server sruns started with & by
    # afd_launch_pair, so a dump taken while the servers run never returned (it
    # returned only at the job's time-limit kill, and the readiness loop was blocked meanwhile)
    wait $dpids
    echo "$label: py-spy stacks written to $OUTDIR/pyspy_${label}/"
}

# afd_pyspy_selftest delay_s -- run in the background at job start:
# dumps once after delay_s, then checks every dumped VLLM:: process PID
# appears in THIS job's own role logs ($OUTDIR/*.log "pid=N"), i.e. the dump
# holds no other job's processes.
afd_pyspy_selftest() {
    sleep "$1"
    afd_pyspy_dump_all selftest > /dev/null
    local d="$OUTDIR/pyspy_selftest" foreign=0 vllm=0 pid
    for f in "$d"/*.stack; do
        grep -q "^Process [0-9]*: VLLM::" "$f" || continue
        vllm=$((vllm + 1))
        pid=$(head -1 "$f" | sed -E 's/^Process ([0-9]+):.*/\1/')
        grep -q "pid=$pid)" "$OUTDIR"/*.log || { foreign=$((foreign + 1)); echo "selftest: FOREIGN $(head -1 "$f")"; }
    done
    echo "selftest: $(cat "$d"/_method_*.txt 2>/dev/null | tr '\n' ' ')| stacks=$(ls "$d"/*.stack 2>/dev/null | wc -l) vllm_procs=$vllm foreign=$foreign"
    grep -h "^Process" "$d"/*.stack 2>/dev/null | cut -c1-90 | sed 's/^/selftest:   /'
}

# Bounded: a genuinely deadlocked vLLM process can ignore SIGTERM
# indefinitely, and a plain `wait` after `kill` then blocks until Slurm's own
# time-limit cleanup, burning the rest of the job's budget (the job then ends
# in TIMEOUT instead of exiting cleanly). Grace period
# then SIGKILL, and don't wait past that.
afd_kill_pair() {
    # het jobs: afd_kill_pair_het (above); non-het jobs: unchanged
    if [ -n "${SLURM_JOB_NODELIST_HET_GROUP_1:-}" ]; then afd_kill_pair_het; return; fi
    kill "${ATTN_SRUN_PID:-}" "${FFN_SRUN_PID:-}" 2>/dev/null || true
    for i in $(seq 1 6); do
        kill -0 "${ATTN_SRUN_PID:-}" 2>/dev/null || kill -0 "${FFN_SRUN_PID:-}" 2>/dev/null || break
        sleep 5
    done
    kill -9 "${ATTN_SRUN_PID:-}" "${FFN_SRUN_PID:-}" 2>/dev/null || true
    wait "${ATTN_SRUN_PID:-}" "${FFN_SRUN_PID:-}" 2>/dev/null || true
    ATTN_SRUN_PID=""; FFN_SRUN_PID=""
    afd_wait_steps_gone
}

# afd_wait_steps_gone -- wait (max 60 s) until Slurm lists no job steps of this job other than batch/extern. The server
# sruns reserve the node's job memory, so a new server step started while slurmctld still holds the previous one fails
# with "Unable to create step ... Memory required by task is not available" (seen when the new FFN srun
# started 4 s before the previous steps ended). Waiting for GPU processes to exit (gpu_clear) is not enough.
afd_wait_steps_gone() {
    [ -n "${SLURM_JOB_ID:-}" ] || return 0
    local t0=$SECONDS left=""
    while [ $((SECONDS - t0)) -lt 60 ]; do
        if [ -n "${SLURM_JOB_NODELIST_HET_GROUP_1:-}" ]; then   # het: steps of every component id
            left=$(for j in $(afd_het_job_ids); do squeue -h -s -j "$j" -o %i 2>/dev/null; done | grep -vE '\.(batch|extern|interactive)$' | tr '\n' ' ')
        else
            left=$(squeue -h -s -j "$SLURM_JOB_ID" -o %i 2>/dev/null | grep -vE '\.(batch|extern|interactive)$' | tr '\n' ' ')
        fi
        [ -z "$left" ] && { echo "steps released after $((SECONDS - t0)) s"; return 0; }
        sleep 2
    done
    echo "WARNING: steps still listed after 60 s: $left"
}

# afd_het_job_ids -- job ids of every het component (component 0 = SLURM_JOB_ID). Used by
# the step-creation wait check in lib_afd_topo.sh lists leftover steps of all components with it.
afd_het_job_ids() {
    # every JobId= field of `scontrol show job` (a het job lists each component; "HetJobId=" is not matched); env fallback
    local ids i=0 v
    ids=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | grep -oE '(^|[[:space:]])JobId=[0-9]+' | cut -d= -f2 | sort -un | tr '\n' ' ')
    if [ -z "$(echo $ids)" ]; then
        while v="SLURM_JOB_ID_HET_GROUP_$i" && [ -n "${!v:-}" ]; do ids="$ids ${!v}"; i=$((i + 1)); done
    fi
    ids=$(echo $ids); echo "${ids:-$SLURM_JOB_ID}"
}

# ---- het-job server stop -----------------------------------------------------------------
# In a het job any stop through Slurm (signalling srun, or scancel of a step) cancels the WHOLE job.
# Instead a helper runs on each node via `srun --overlap --mem=0` and, for the slurmstepd processes of this
# job's steps (all het component ids; numeric step ids only, so never batch / extern; never the helper's own step, found by
# walking up its own process tree), sends SIGTERM, SIGTERM again, then SIGKILL to their DESCENDANT processes owned by this
# user -- never to slurmstepd, never to srun, never scancel. The steps then end normally and their sruns exit by themselves.
# afd_het_stop_steps others        -> every step of this job except the helpers' own
# afd_het_stop_steps "<j.s> ..."   -> only these steps (the step-creation wait check's cleanup)
_AFD_HET_STOP_HELPER='
ids="$1"; targets="$2"; uid=$(id -u); host=$(hostname -s)
me=""; p=$$
while [ -n "$p" ] && [ "$p" != 1 ]; do
    c=$(ps -o args= -p "$p" 2>/dev/null)
    case "$c" in "slurmstepd: ["*) me=$(echo "$c" | sed -n "s/^slurmstepd: \[\([0-9]*\.[0-9]*\)\].*/\1/p"); break ;; esac
    p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d " ")
done
sd=""
while read -r pid args; do
    s=$(echo "$args" | sed -n "s/^slurmstepd: \[\([0-9]*\.[0-9]*\)\].*/\1/p")
    [ -z "$s" ] && continue
    case " $ids " in *" ${s%%.*} "*) ;; *) continue ;; esac
    [ "$s" = "$me" ] && continue
    if [ "$targets" != others ]; then case " $targets " in *" $s "*) ;; *) continue ;; esac; fi
    sd="$sd $pid"; echo "$host: stopping step $s (slurmstepd $pid); helper step $me"
done < <(ps -eo pid=,args=)
desc() { local q c; for q in "$@"; do for c in $(pgrep -P "$q"); do echo "$c"; desc "$c"; done; done; }
mine() { local q; for q in "$@"; do [ "$(ps -o uid= -p "$q" 2>/dev/null | tr -d " ")" = "$uid" ] && echo "$q"; done; }
[ -z "$sd" ] && { echo "$host: no step to stop"; exit 0; }
for sig in TERM TERM KILL; do
    k=$(mine $(desc $sd)); [ -z "$k" ] && break
    echo "$host: SIG$sig -> $(echo $k | wc -w) processes"; kill -s "$sig" $k 2>/dev/null; sleep 10
done
left=$(mine $(desc $sd)); echo "$host: descendants left: $(echo $left | wc -w)"
'
afd_het_stop_steps() {  # $1 "others" or a list of step ids
    local n hp=""
    for n in $(echo "$NODE0 $NODE1" | tr ' ' '\n' | sort -u); do
        timeout 120 srun --overlap --mem=0 --nodes=1 --ntasks=1 -w "$n" bash -c "$_AFD_HET_STOP_HELPER" _ "$(afd_het_job_ids)" "$1" &
        hp="$hp $!"
    done
    wait $hp 2>/dev/null
}
afd_kill_pair_het() {
    local i
    echo "teardown (het): stopping server processes inside the steps (no srun signal, no scancel)"
    afd_het_stop_steps others
    for i in $(seq 1 12); do   # the sruns exit by themselves once their steps end
        kill -0 "${ATTN_SRUN_PID:-}" 2>/dev/null || kill -0 "${FFN_SRUN_PID:-}" 2>/dev/null || break
        sleep 5
    done
    kill -0 "${ATTN_SRUN_PID:-}" 2>/dev/null || kill -0 "${FFN_SRUN_PID:-}" 2>/dev/null \
        && echo "WARNING: launch srun(s) still running 60 s after the stop: ${ATTN_SRUN_PID:-} ${FFN_SRUN_PID:-}" \
        || wait "${ATTN_SRUN_PID:-}" "${FFN_SRUN_PID:-}" 2>/dev/null
    ATTN_SRUN_PID=""; FFN_SRUN_PID=""
    afd_wait_steps_gone
}

# afd_last_trace_line label role(attn|ffn) -- prints the last call-trace line
# logged for that role, for hang diagnostics.
afd_last_trace_line() {
    local label="$1" role="$2"
    local f
    if [ "$role" == "attn" ]; then
        f=$(ls "$OUTDIR/trace_${label}"/codectrace_*.log 2>/dev/null | head -1)
    fi
    for f in "$OUTDIR/trace_${label}"/codectrace_*.log; do
        [ -f "$f" ] || continue
        echo "$f: $(tail -1 "$f")"
    done
}
