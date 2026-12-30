# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
"""CPU check of the rate controller's release defaults when it is run directly, without the launcher.

The controller module is pure Python at import time (os, sys), so this needs no GPU, torch or vLLM.
For every model key it imports tangra/controller/afd_rate_ctl.py in a fresh interpreter with a clean
environment and checks:
  - no AFD_RC_* variables set: the quality costs come from configs/controller/rc_quality_l0_v1.env and the
    budget-aware tie-break is on (the settings of the paper's controller runs);
  - AFD_RC_TIE_BUDGET=0 turns the tie-break off, and AFD_RC_QUALITY_FILE=<file> is used when given.
Usage: python3 tests/checks/controller_defaults_check.py   (exit 0 = PASS)
"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir))
CTL = os.path.join(ROOT, "tangra", "controller")
COSTS = os.path.join(ROOT, "configs", "controller", "rc_quality_l0_v1.env")
PROBE = ("import json, afd_rate_ctl as rc; print(json.dumps(dict(qsrc=rc._QSRC, qfile=rc._QFILE, "
         "tie_budget=rc._TIE_BUDGET, q=rc._Q, allowed=list(rc.ALLOWED))))")


def probe(extra):
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONPATH": CTL, "AFD_RATE_CONTROLLER": "1"}
    env.update(extra)
    r = subprocess.run([sys.executable, "-c", PROBE], env=env, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"FAIL: import with {extra}: {r.stderr.strip().splitlines()[-1]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def expected(key):
    for line in open(COSTS):
        k, _, v = line.strip().partition("=")
        if k == f"AFD_RC_QUALITY_{key}":
            q = [float(x) for x in v.strip('"').split(",")]
            return [max(0.0, x - q[0]) for x in q]
    raise SystemExit(f"FAIL: no entry for {key} in {COSTS}")


fails = 0
for key in ("ds_v2_lite", "ds16b", "qwen3_30b", "qwen36_35b", "mixtral"):
    o = probe({"AFD_MODEL_KEY": key})
    ok = (os.path.realpath(o["qfile"]) == os.path.realpath(COSTS) and o["tie_budget"] is True
          and o["q"] == expected(key) and o["qsrc"].endswith(f"rc_quality_l0_v1.env ({key})"))
    print(f"{'PASS' if ok else 'FAIL'} default {key}: costs {[round(x, 4) for x in o['q']]} from {os.path.basename(o['qfile'])}, "
          f"tie_budget={o['tie_budget']}")
    fails += not ok
o = probe({"AFD_MODEL_KEY": "ds16b", "AFD_RC_TIE_BUDGET": "0"})
ok = o["tie_budget"] is False
print(f"{'PASS' if ok else 'FAIL'} override AFD_RC_TIE_BUDGET=0 -> tie_budget={o['tie_budget']}")
fails += not ok
with tempfile.NamedTemporaryFile("w", suffix=".env", delete=False) as f:
    f.write('AFD_RC_QUALITY_ds16b="0.0,0.1,0.2,0.3"\n')
o = probe({"AFD_MODEL_KEY": "ds16b", "AFD_RC_QUALITY_FILE": f.name})
os.unlink(f.name)
ok = o["qfile"] == f.name and [round(x, 6) for x in o["q"]] == [0.0, 0.1, 0.2, 0.3]
print(f"{'PASS' if ok else 'FAIL'} override AFD_RC_QUALITY_FILE -> costs {o['q']} from the given file")
fails += not ok
print("PASS" if not fails else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
