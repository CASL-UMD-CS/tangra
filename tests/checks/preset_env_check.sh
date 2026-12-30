#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
#
# CPU-only check of the server presets (tangra/launcher/lib_presets.sh, preset_apply): no GPU, no container, no Slurm.
# For every preset of the methods in README.md, applies preset_apply in one shell, one preset after the other (so a setting
# left over from the previous preset would show up), and compares BITS and every exported AFD_CODEC_* / AFD_DEEPEP_* /
# AFD_RATE_CONTROLLER / AFD_RC_POLICY / AFD_RC_BUDGET / AFD_RC_FIXED_MODE / AFD_RC_TIE_BUDGET variable with the expected list.
# Usage: tests/checks/preset_env_check.sh   (exit 0 = PASS)
set -u
TANGRA_ROOT=$(cd "$(dirname "$0")/../.." && pwd); export TANGRA_ROOT
source "$TANGRA_ROOT/tangra/launcher/lib_presets.sh"
T="AFD_CODEC_BM_TABLE=<table> AFD_CODEC_FOLD=1 AFD_CODEC_FUSE_ATTN=1 AFD_CODEC_SCRUB=0"   # the Riptide (G2c) settings
RC="AFD_RATE_CONTROLLER=1 AFD_RC_POLICY=budget AFD_RC_TIE_BUDGET=1"
expect() {
    case "$1" in
        bf16)     echo "BITS=0" ;;
        fwd8)     echo "BITS=8 $T AFD_CODEC_BITS_FWD=8 AFD_CODEC_BITS_RET=0" ;;
        dfp8f)    echo "BITS=8 AFD_CODEC_BASELINE=deepep_fp8 AFD_CODEC_BITS_FWD=8 AFD_CODEC_BITS_RET=0 AFD_CODEC_ROTATE=0 AFD_DEEPEP_MODE=compiled" ;;
        dfp8b)    echo "BITS=8 AFD_CODEC_BASELINE=deepep_fp8 AFD_CODEC_ROTATE=0 AFD_DEEPEP_MODE=compiled" ;;
        rotq)     echo "BITS=8" ;;
        rotqfold) echo "BITS=8 AFD_CODEC_FOLD=1" ;;
        rip88)    echo "BITS=8 $T" ;;
        rip68)    echo "BITS=8 $T AFD_CODEC_BITS_FWD=6 AFD_CODEC_BITS_RET=8" ;;
        rip66)    echo "BITS=6 $T" ;;
        tangra)   echo "BITS=8 $T $RC AFD_RC_BUDGET=0.11" ;;
        rc_m2)    echo "BITS=8 $T $RC AFD_RC_FIXED_MODE=2" ;;
    esac
}
norm() { tr ' ' '\n' | grep . | sort | tr '\n' ' '; }
fails=0
for c in bf16 fwd8 dfp8f rip88 dfp8b rotq rotqfold rip68 rip66 tangra dfp8f rc_m2 rotqfold bf16; do
    preset_apply "$c" "${TMPDIR:-/tmp}/preset_env_check" || { echo "FAIL $c: preset_apply returned $?"; fails=$((fails + 1)); continue; }
    got="BITS=$BITS $(env | grep -E '^AFD_(CODEC_|DEEPEP_|RATE_CONTROLLER=|RC_POLICY=|RC_BUDGET=|RC_FIXED_MODE=|RC_TIE_BUDGET=)' \
          | sed 's/^AFD_CODEC_BM_TABLE=.*/AFD_CODEC_BM_TABLE=<table>/' | tr '\n' ' ')"
    if [ "$(echo "$got" | norm)" = "$(expect "$c" | norm)" ]; then echo "PASS $c: $(echo "$got" | norm)"
    else echo "FAIL $c: got [$(echo "$got" | norm)] expected [$(expect "$c" | norm)]"; fails=$((fails + 1)); fi
done
[ "$fails" = 0 ] && echo PASS || echo "FAIL ($fails)"
[ "$fails" = 0 ]
