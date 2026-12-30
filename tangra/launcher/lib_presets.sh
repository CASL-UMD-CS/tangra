# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
# Server configuration presets (preset_apply) and controller-experiment helpers. Source after tangra/launcher/lib_afd_common.sh
# and lib_afd_topo.sh.
# Preset names (all on the Riptide path, with folding, the fused attention-side kernel and the tile table, unless noted):
#   bf16                uncompressed BF16 (no codec); also the drift reference between other presets
#   rip88 / rip68 / rip66  Riptide at a fixed precision: 8/8, 6/8 (forward 6, return 8), 6/6
#   rip0                Riptide path at BITS=16 (rotated BF16, no quantization)
#   fwd8                Fwd-8: Riptide's forward codec at 8 bits, BF16 return
#   tangra              the rate controller, budget policy, AFD_RC_BUDGET=0.11
#   rc_b<B>             the controller with budget <B> (e.g. rc_b0.05)
#   rc_m0..rc_m3        the controller forced to mode 0..3 (never compress = rc_m0, always compress = rc_m1)
#   heur                heuristic: mode 1 when batch >= PRESET_HEUR_CROSSOVER, else 0
#   oracle              per-bucket table (PRESET_ORACLE_TABLE, built by preset_oracle_table from forced rc_m* runs)
#   rc_alt<N>           modes 1 and 2 alternating every N steps (controller-overhead experiment)
#   rotq / rotqfold     codec-comparison variants RotQ and RotQ+Fold, 8/8: separate encode / decode kernels (no fusion, default
#                       tile), receiver-side inverse rotation (rotq) or the forward inverse rotation folded into the router and
#                       expert input weights (rotqfold, AFD_CODEC_FOLD=1)
#   dfp8f / dfp8b       DeepEP-8 (DeepEP's FP8 cast forward, BF16 return) / DeepEP-8/8 (FP8 both directions); no rotation,
#                       folding or fusion; AFD_DEEPEP_MODE=compiled; needs FP8-capable GPUs (H3)
# Every controller preset gets AFD_RC_TIE_BUDGET=1 (budget-aware tie-break) and AFD_RC_QUALITY_FILE=configs/controller/rc_quality_l0_v1.env
# (DS-MoE-16B cost including dense layer 0). tangra/controller/afd_rate_ctl.py has the same two values as its defaults, so
# running the controller without this launcher gives the same settings. Non-controller presets unset both; the controller is
# off there, so they are inert.
# Every controller preset logs AFD_RC_LOG=<run>/rc_decisions.csv; AFD_RC_LOG_TIMING=1 adds decide/observe microseconds.
PRESET_QUALITY_FILE="$TANGRA_ROOT/configs/controller/rc_quality_l0_v1.env"
TABLE="1:e1,d1,n1;2:e1,d1,n1;4:e1,d1,n1;8:e1,d1,n1;16:e1,d1,n1;32:e1,d1,n1;64:e1,d1,n1;128:e1,d2,n1;256:e1,d1,n1;2048:e2s,d2,n1"

preset_apply() {  # $1 config, $2 run dir -> sets BITS and exports the env of that config
    unset AFD_CODEC_FOLD AFD_CODEC_SCRUB AFD_CODEC_BM_TABLE AFD_CODEC_FUSE_ATTN AFD_RATE_CONTROLLER AFD_RC_LEVEL \
          AFD_RC_FIXED_MODE AFD_RC_LOG AFD_RC_POLICY AFD_RC_BUDGET AFD_RC_ALTERNATE AFD_RC_TABLE AFD_RC_SLO_MS \
          AFD_RC_TIE_BUDGET AFD_RC_QUALITY_FILE AFD_CODEC_BASELINE AFD_DEEPEP_MODE AFD_CODEC_ROTATE
    local g2c="AFD_CODEC_FOLD=1 AFD_CODEC_SCRUB=0 AFD_CODEC_BM_TABLE=$TABLE AFD_CODEC_FUSE_ATTN=1"
    local rc="AFD_RATE_CONTROLLER=1 AFD_RC_TIE_BUDGET=1 AFD_RC_QUALITY_FILE=$PRESET_QUALITY_FILE AFD_RC_LOG=$2/rc_decisions.csv"
    # variables only some presets set: cleared only if a previous preset_apply call set them, so every other preset
    # gets exactly its own environment
    [ -n "${_PRESET_EXTRA:-}" ] && unset $_PRESET_EXTRA
    _PRESET_EXTRA=""
    case "$1" in
        fwd8)    BITS=8;  export $g2c AFD_CODEC_BITS_FWD=8 AFD_CODEC_BITS_RET=0; _PRESET_EXTRA="AFD_CODEC_BITS_FWD AFD_CODEC_BITS_RET" ;;
        rip68)   BITS=8;  export $g2c AFD_CODEC_BITS_FWD=6 AFD_CODEC_BITS_RET=8; _PRESET_EXTRA="AFD_CODEC_BITS_FWD AFD_CODEC_BITS_RET" ;;
        rip66)   BITS=6;  export $g2c ;;
        bf16)    BITS=0 ;;
        rip88)   BITS=8;  export $g2c ;;
        rip0)    BITS=16; export $g2c ;;
        rotq)    BITS=8 ;;
        rotqfold) BITS=8; export AFD_CODEC_FOLD=1 ;;
        dfp8f)   BITS=8;  export AFD_CODEC_BASELINE=deepep_fp8 AFD_CODEC_ROTATE=0 AFD_CODEC_BITS_FWD=8 AFD_CODEC_BITS_RET=0 AFD_DEEPEP_MODE=compiled
                 _PRESET_EXTRA="AFD_CODEC_BITS_FWD AFD_CODEC_BITS_RET" ;;
        dfp8b)   BITS=8;  export AFD_CODEC_BASELINE=deepep_fp8 AFD_CODEC_ROTATE=0 AFD_DEEPEP_MODE=compiled ;;
        rc_m[0-3]) BITS=8; export $g2c $rc AFD_RC_POLICY=budget AFD_RC_FIXED_MODE=${1#rc_m} ;;
        tangra)  BITS=8; export $g2c $rc AFD_RC_POLICY=budget AFD_RC_BUDGET=0.11 ;;
        rc_b*)   BITS=8;  export $g2c $rc AFD_RC_POLICY=budget AFD_RC_BUDGET=${1#rc_b} ;;
        heur)    BITS=8;  export $g2c $rc AFD_RC_POLICY=heuristic AFD_RC_CROSSOVER=${PRESET_HEUR_CROSSOVER:?set PRESET_HEUR_CROSSOVER} ;;
        oracle)  BITS=8;  export $g2c $rc AFD_RC_POLICY=table AFD_RC_TABLE=${PRESET_ORACLE_TABLE:?oracle table not built} ;;
        rc_alt*) BITS=8;  export $g2c $rc AFD_RC_ALTERNATE=1,2:${1#rc_alt} ;;
        *) echo "unknown preset $1"; return 2 ;;
    esac
}

preset_order() {  # presets... -> BF16 at start, middle and end: bf16, first half, bf16, second half, bf16
    local n=$# h=$(( ($# + 1) / 2 )) i=0 out="bf16"
    for c in "$@"; do i=$((i + 1)); out="$out $c"; [ $i = $h ] && out="$out bf16"; done
    echo "$out bf16"
}

preset_oracle_table() {  # $1 run root, $2 budget -> AFD_RC_TABLE built from the forced runs rc_m0..rc_m3 under it
    # per decode bucket: median step time per forced mode (rc_decisions.csv, why=fixed); the fastest mode whose quality
    # cost relative to mode 0 (configs/controller/rc_quality_l0_v1.env, AFD_MODEL_KEY) is <= the budget
    # (a per-step budget, stricter than the controller's average); prefill / mixed steps: "m" = mode 0
    python3 - "$1" "$2" "${AFD_MODEL_KEY}" <<'PY'
import csv, glob, os, statistics as st, sys
root, budget, key = sys.argv[1], float(sys.argv[2]), sys.argv[3]
q = None
for l in open(__import__("os").environ.get("AFD_RC_QUALITY_FILE") or __import__("os").path.join(__import__("os").environ["TANGRA_ROOT"], "configs", "controller", "rc_quality_l0_v1.env")):
    if l.startswith(f"AFD_RC_QUALITY_{key}="):
        q = [float(x) for x in l.split("=")[1].strip().strip('"').split(",")]
rel = [max(0.0, x - q[0]) for x in q]
t = {}
for f in glob.glob(f"{root}/*_rc_m[0-3]/rc_decisions.csv"):
    m = int(os.path.basename(os.path.dirname(f))[-1])
    for r in csv.reader(open(f)):
        if len(r) >= 7 and r[1] == "d" and r[4] == "fixed":
            t.setdefault(int(r[2]), {}).setdefault(m, []).append(float(r[5]))
ent = []
for b, per in sorted(t.items()):
    ok = {m: st.median(v) for m, v in per.items() if rel[m] <= budget and len(v) >= 20}
    if ok:
        ent.append(f"d{b}:{min(ok, key=ok.get)}")
print(",".join(ent + ["m:0"]))
PY
}
