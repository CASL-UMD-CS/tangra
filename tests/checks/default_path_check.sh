#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
# CPU-only check of the release default path (no GPU, no torch / vLLM import, no server start, no Slurm calls).
# Sources tangra/launcher/lib_afd_common.sh and tangra/launcher/lib_presets.sh exactly as examples/afd_serve_2node.sbatch does, applies
# preset_apply for each config, and inside the container resolves (python3 -S, so tangra/afd/sitecustomize.py is NOT executed):
#   - the file every default-path module would be imported from (PYTHONPATH = tangra/afd/ + tangra/controller/, AFD_CODEC_PATH = tangra/codec/profiling,
#     afd-plugin through the venv's editable finder);
#   - what the rate controller would load: enabled flag, policy, budget, fixed mode, tie-break, cost source, costs, allowed modes.
# Flags any module resolved outside the repository (except the afd-plugin source and the container's own packages).
# Usage: PROJ=<dir with containers/, venv-afd-026/> tests/checks/default_path_check.sh
set -uo pipefail
TANGRA_ROOT=$(cd "$(dirname "$0")/../.." && pwd); export TANGRA_ROOT
: "${PROJ:?set PROJ}"
export SLURM_JOB_NODELIST=""   # no allocation: the library only lists nodes
export TANGRA_SITE_PROFILE=none   # site profiles only set network options and may need real nodes (h1)
unset AFD_RC_QUALITY_FILE AFD_RC_QUALITY AFD_RC_TIE_BUDGET
set +u   # the libraries are written for a non-nounset shell, as in the example sbatch (no node list here)
# lib_afd_common.sh runs srun / scontrol at top level (node IB addresses and HCAs), meant for inside an allocation.
# Outside one each srun would submit a job. Stub them out.
srun() { :; }; scontrol() { :; }; sbatch() { echo "default_path_check: refusing sbatch" >&2; return 1; }
export -f srun scontrol sbatch
source "$TANGRA_ROOT/tangra/launcher/lib_afd_common.sh" >/dev/null 2>&1
source "$TANGRA_ROOT/tangra/launcher/lib_presets.sh"
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
VARS="AFD_CODEC_BITS AFD_CODEC_DIRECTION AFD_CODEC_PATH AFD_CODEC_FOLD AFD_CODEC_SCRUB AFD_CODEC_BM_TABLE AFD_CODEC_FUSE_ATTN AFD_RATE_CONTROLLER AFD_RC_POLICY AFD_RC_BUDGET AFD_RC_FIXED_MODE AFD_RC_TIE_BUDGET AFD_MODEL_KEY AFD_RC_QUALITY_FILE PYTHONPATH"
n=0
for model in ds_v2_lite ds16b qwen3_30b qwen36_35b mixtral; do
  for cfg in bf16 rip0 rip88 rc_m1 rc_m2 rc_m3 tangra; do
    case "$model:$cfg" in ds_v2_lite:*|*:tangra) ;; *) continue ;; esac   # all presets for one model, tangra for all
    (
      export AFD_MODEL_KEY=$model
      preset_apply "$cfg" "$work/run" || exit 2   # sets AFD_RC_TIE_BUDGET / AFD_RC_QUALITY_FILE for controller configs
      # what afd_launch_pair exports inside the srun step (lib_afd_common.sh, lines with PYTHONPATH / AFD_CODEC_*)
      export PYTHONPATH="$TANGRA_ROOT/tangra/afd:$TANGRA_ROOT/tangra/controller" AFD_CODEC_BITS=$BITS AFD_CODEC_DIRECTION=both AFD_CODEC_PATH="$CODEC_PATH"
      { echo "CASE=$model:$cfg"; for v in $VARS; do [ -n "${!v+x}" ] && echo "$v=${!v}"; done; } > "$work/case_$(printf %02d $n).env"
    )
    n=$((n + 1))
  done
done
cat > "$work/resolve.py" <<'PY'
import glob, importlib.util, json, os, subprocess, sys
root, venv = sys.argv[1], sys.argv[2]
site = glob.glob(f"{venv}/lib/python3*/site-packages")[0]
probe = r'''
import importlib.util, json, os, site, sys
site.addsitedir(sys.argv[1])                        # the venv (editable afd-plugin finder), as the launcher's PATH venv does
out = {}
for m in ("sitecustomize", "codec_wrapper", "afd_rate_ctl", "afd_side_stream", "afd_ffn_ws_lock", "afd_mixtral", "afd_step_log",
          "afd_prof", "afd_xfer_timing", "afd_fanin_tp"):
    s = importlib.util.find_spec(m); out[m] = s.origin if s else None
cp = os.environ.get("AFD_CODEC_PATH")
if cp: sys.path.insert(0, cp)                       # what codec_wrapper does before "from g_kernels import ..."
s = importlib.util.find_spec("g_kernels"); out["g_kernels"] = s.origin if s else None
s = importlib.util.find_spec("afd_plugin"); out["afd_plugin"] = (list(s.submodule_search_locations)[0] if s and s.submodule_search_locations else None)
import afd_rate_ctl as rc                           # pure Python (os, sys only)
out["rc"] = dict(enabled=rc.ENABLED, policy=rc._POLICY, budget=rc._BUDGET, fixed=rc._FIXED, qsrc=rc._QSRC, tie_budget=rc._TIE_BUDGET,
                 q=[round(x, 4) for x in rc._Q], allowed=list(rc.ALLOWED))
print(json.dumps(out))
'''
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "case_*.env"))):
    env = {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", "/tmp")}
    for l in open(f):
        k, _, v = l.rstrip("\n").partition("="); env[k] = v
    case = env.pop("CASE")
    r = subprocess.run([sys.executable, "-S", "-c", probe, site], env=env, capture_output=True, text=True)
    if r.returncode:
        print(json.dumps(dict(case=case, error=r.stderr.strip().splitlines()[-1]))); continue
    o = json.loads(r.stdout); o["case"] = case; o["bits"] = env.get("AFD_CODEC_BITS")
    o["outside_repo"] = sorted(m for m, p in o.items() if m not in ("rc", "case", "bits", "afd_plugin") and isinstance(p, str)
                               and not p.startswith(root + "/"))
    print(json.dumps(o))
PY
apptainer exec --bind "$TANGRA_ROOT:$TANGRA_ROOT,$PROJ:$PROJ,$work:$work" "$SIF" python3 -I "$work/resolve.py" "$TANGRA_ROOT" "$VENV"
