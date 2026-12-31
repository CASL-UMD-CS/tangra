# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
# AFD topology variant of afd_launch_pair (lib_afd_common.sh) for other DP / TP layouts. Source AFTER lib_afd_common.sh. Same arguments and outputs as
# afd_launch_pair; the topology comes from the environment (defaults = the 2A2F layout of afd_launch_pair):
#   AFD_ATTN_DP, AFD_ATTN_TP (attention node, NODE0), AFD_FFN_DP, AFD_FFN_TP (FFN node, NODE1).
# num_attention_ranks = DP*TP of the attention server, num_ffn_ranks = DP*TP of the FFN server (plugin guide:
# worker totals). Rank mapping: attention rank a -> FFN rank a*F//A (afd_plugin/connectors/gpu/p2p.py:10-24).
AFD_ATTN_DP=${AFD_ATTN_DP:-1}; AFD_ATTN_TP=${AFD_ATTN_TP:-2}; AFD_FFN_DP=${AFD_FFN_DP:-1}; AFD_FFN_TP=${AFD_FFN_TP:-2}
NUM_A=$((AFD_ATTN_DP * AFD_ATTN_TP)); NUM_F=$((AFD_FFN_DP * AFD_FFN_TP))
ATTN_GPUS=$(seq -s, 0 $((NUM_A - 1))); FFN_GPUS=$(seq -s, 0 $((NUM_F - 1)))
[ "$NUM_A" -ge "$NUM_F" ] || { echo "FATAL: num_attention_ranks $NUM_A < num_ffn_ranks $NUM_F"; exit 2; }
# vLLM 0.26 turns on sequence-parallel MoE whenever EP, TP>1 and DP>1 (config/parallel.py:654-668; the default
# all2all backend allgather_reducescatter is in its list, pplx/naive are rewritten to it), and the plugin rejects
# sequence-parallel MoE ("AFD DeepSeek does not support sequence-parallel MoE"). Use DP1xTPn or DPnxTP1.
for _dt in "$AFD_ATTN_DP $AFD_ATTN_TP attention" "$AFD_FFN_DP $AFD_FFN_TP ffn"; do
    read -r _dp _tp _role <<< "$_dt"     # not `set --`: this file is sourced, positional args belong to the job script
    [ "$_dp" -gt 1 ] && [ "$_tp" -gt 1 ] && { echo "FATAL: $_role DP${_dp}xTP${_tp}: DP>1 with TP>1 enables sequence-parallel MoE"; exit 2; }
done
echo "topology: ${NUM_A}A${NUM_F}F attention DP${AFD_ATTN_DP}xTP${AFD_ATTN_TP} (GPUs $ATTN_GPUS) ffn DP${AFD_FFN_DP}xTP${AFD_FFN_TP} (GPUs $FFN_GPUS)"

# Step-creation wait check (a server step can otherwise wait indefinitely in "Requested nodes are busy").
# Only for the wait BEFORE a server's srun step is created; AFD_READY_MIN, the probe loop and the watchdog are unchanged.
# A server srun is waiting when the last srun status line of its log is a step-creation retry ("step creation
# temporarily / still disabled", "Requested nodes are busy") with no output of the started process after it. After
# AFD_STEPWAIT_CLEAN_S (300 s) of continuous waiting: stop this job's LEFTOVER steps with afd_het_stop_steps (lib_afd_common.sh:
# their processes are signalled inside the steps; never scancel, which cancels a het job) (steps that existed
# before this launch began, in every het component; never another job), wait for them to go, confirm no GPU process of
# this job remains on the waiting server's node; the pending srun keeps retrying step creation by itself (the retry).
# If still waiting AFD_STEPWAIT_FATAL_S (600 s) after that cleanup: save step lists, launch logs and py-spy stacks to
# $OUTDIR/stepwait_<label>/, stop this job's servers (afd_kill_pair), "FATAL: ... step creation" and exit 10.
# Runs inside afd_launch_topo's probe and readiness loops (uses its label / ffn_log / attn_log / _sw_* variables).
afd_job_steps() {  # this job's non-batch/extern step ids, all het components
    local j
    for j in $(afd_het_job_ids 2>/dev/null || echo "$SLURM_JOB_ID"); do
        squeue -h -s -j "$j" -o %i 2>/dev/null | grep -vE '\.(batch|extern|interactive)$'
    done | tr '\n' ' '
}
_afd_srun_waiting() {  # $1 srun log -> 0 if that srun is still waiting for step creation
    [ -f "$1" ] && awk '/step creation (temporarily|still) disabled|Requested nodes are busy/ {w = 1; next}
                       /[Ss]tep created/ {w = 0; next}
                       /^srun: / {next}
                       NF {w = 0}
                       END {exit !w}' "$1"
}
afd_step_wait_check() {
    local w="" nodes="" s left gone n c busy d i
    _afd_srun_waiting "$ffn_log" && { w="$w ffn"; nodes="$nodes $NODE1"; }
    _afd_srun_waiting "$attn_log" && { w="$w attn"; nodes="$nodes $NODE0"; }
    if [ -z "$w" ]; then _sw_t0=""; return 0; fi
    if [ -z "$_sw_t0" ]; then
        _sw_t0=$SECONDS
        echo "$label: server srun(s)$w waiting for step creation (Requested nodes are busy); leftover steps at launch: '${_sw_left0}'"
    fi
    if [ -z "$_sw_clean" ] && [ $((SECONDS - _sw_t0)) -ge "${AFD_STEPWAIT_CLEAN_S:-300}" ]; then
        left=""
        for s in $(afd_job_steps); do [[ " $_sw_left0 " == *" $s "* ]] && left="$left $s"; done
        echo "$label: step creation blocked for $((SECONDS - _sw_t0)) s ->$([ -n "$left" ] && echo " stopping leftover steps$left (afd_het_stop_steps: processes inside the steps, no scancel)" || echo " no leftover step of this job to stop")"
        [ -n "$left" ] && afd_het_stop_steps "$(echo $left)"   # scancel of a step cancels a het job
        for i in $(seq 1 30); do
            gone=1; for s in $left; do [[ " $(afd_job_steps) " == *" $s "* ]] && gone=0; done
            [ "$gone" = 1 ] && break; sleep 2
        done
        busy=""
        for n in $nodes; do
            c=$(srun --overlap --mem=0 --nodes=1 --ntasks=1 -w "$n" nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
            [ "${c:-0}" -gt 0 ] && busy="$busy $n:$c"
        done
        echo "$label: after cleanup: leftover steps gone=$gone, GPU processes on the waiting server node(s):${busy:- none}; the launch srun keeps retrying step creation"
        _sw_clean=$SECONDS
    elif [ -n "$_sw_clean" ] && [ $((SECONDS - _sw_clean)) -ge "${AFD_STEPWAIT_FATAL_S:-600}" ]; then
        d="$OUTDIR/stepwait_${label}"; mkdir -p "$d"
        for s in $(afd_het_job_ids 2>/dev/null || echo "$SLURM_JOB_ID"); do squeue -s -j "$s" > "$d/steps_$s.txt" 2>&1; done
        cp "$ffn_log" "$attn_log" "$d/" 2>/dev/null
        ( OUTDIR="$d"; afd_pyspy_dump_all "stepwait" ) > "$d/pyspy.log" 2>&1
        echo "$label: still waiting for step creation $((SECONDS - _sw_clean)) s after the cleanup; logs and stacks in $d"
        ( afd_kill_pair ) 2>&1 | tail -3
        echo "FATAL: $label: server srun step could not be created (Requested nodes are busy) for $((SECONDS - _sw_t0)) s, ${AFD_STEPWAIT_FATAL_S:-600} s after cleanup -> this job stops (exit 10)"
        exit 10
    fi
}

afd_launch_topo() {
    local codec_bits="$1" codec_dir="$2" graph_flag="$3" dbo_flag="$4" label="$5" http_port="$6" afd_port="$7" trace="$8"
    local attn_log="$OUTDIR/${label}_attn.log" ffn_log="$OUTDIR/${label}_ffn.log"
    local trace_env=""
    local _sw_left0; _sw_left0=$(afd_job_steps); _sw_t0=""; _sw_clean=""   # step-creation wait check (above)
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
            CUDA_VISIBLE_DEVICES=$FFN_GPUS vllm serve \"$MODEL_PATH\" \
                --data-parallel-size $AFD_FFN_DP --tensor-parallel-size $AFD_FFN_TP --enable-expert-parallel \
                --additional-config \"{\\\"afd\\\": {\\\"role\\\": \\\"ffn\\\", \\\"connector\\\": \\\"P2pNcclAFDConnector\\\", \\\"host\\\": \\\"$NODE1_IB\\\", \\\"port\\\": $afd_port, \\\"num_attention_ranks\\\": $NUM_A, \\\"num_ffn_ranks\\\": $NUM_F}}\" \
                $dbo_flag --max-num-seqs 256 $graph_flag ${AFD_EXTRA_ARGS:-} \
                --host $NODE1_IB --port $http_port --trust-remote-code
        '
    " > "$ffn_log" 2>&1 &
    FFN_SRUN_PID=$!

    for i in $(seq 1 90); do
        afd_step_wait_check
        # --overlap --mem=0: the probe must not itself wait for step creation, or nothing can run the check
        srun --overlap --mem=0 --nodes=1 --ntasks=1 -w "$NODE0" bash -c "$RUN bash -c 'python3 -c \"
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
            CUDA_VISIBLE_DEVICES=$ATTN_GPUS vllm serve \"$MODEL_PATH\" \
                --data-parallel-size $AFD_ATTN_DP --tensor-parallel-size $AFD_ATTN_TP --enable-expert-parallel \
                --additional-config \"{\\\"afd\\\": {\\\"role\\\": \\\"attention\\\", \\\"connector\\\": \\\"P2pNcclAFDConnector\\\", \\\"host\\\": \\\"$NODE1_IB\\\", \\\"port\\\": $afd_port, \\\"num_attention_ranks\\\": $NUM_A, \\\"num_ffn_ranks\\\": $NUM_F}}\" \
                $dbo_flag --max-num-seqs 256 $graph_flag ${AFD_EXTRA_ARGS:-} ${AFD_EXTRA_ATTN_ARGS:-} \
                --host $NODE0_IB --port $http_port --trust-remote-code
        '
    " > "$attn_log" 2>&1 &
    ATTN_SRUN_PID=$!

    # AFD_READY_MIN (default 15, as in afd_launch_pair): give up after this many minutes (one stack dump then).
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
        afd_step_wait_check
        if [ "$(( SECONDS - t0 ))" -ge "$limit_s" ]; then
            echo "$label: not healthy after ${AFD_READY_MIN:-15} min -- dumping py-spy stacks on both nodes, then giving up"
            afd_pyspy_dump_all "$label"
            break
        fi
        sleep 10
    done
    HOST=$NODE0_IB
}
