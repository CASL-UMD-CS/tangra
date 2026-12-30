# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
#
# The replacement of vllm.v1.worker.dp_utils._run_ar below is derived from vLLM v0.26.0 vllm/v1/worker/dp_utils.py
# (Apache License 2.0, docs/licenses/), whose header reads:
#   | SPDX-License-Identifier: Apache-2.0
#   | SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Tangra authors (2026): adds a fifth row (step kind) to the DP all-reduce and, on the attention role,
# the controller's per-step mode decision and its broadcast from DP rank 0.

"""Rate controller, mechanism layer (design: the paper's rate-controller section). Enabled with AFD_RATE_CONTROLLER=1.

A step's boundary format ("mode") is per-process state, read by the codec ops when they execute (not traced: under
torch.compile a Python constant would be baked into the compiled code; during CUDA-graph replay no Python runs, so
every mode has its own captured graphs).

    mode 0: rotated BF16 both directions (BITS=16: Hadamard, no quantization; required by FFN weight folding)
    mode 1: b8 / b8        mode 2: b6 forward / b8 return        mode 3: b6 / b6

Pieces in this file:
- mode state: set_step_mode(), bits_fwd(), bits_ret(); allowed modes from AFD_RC_LEVEL (lossless | near | relaxed)
  or AFD_RC_MODES (comma list);
- signalling: the plugin's JSON control payload (connectors/metadata.py encode_control_payload /
  decode_control_payload) gains "afd_mode"; the attention side writes the current step mode, the FFN sets its step
  mode from it before running the step;
- per-mode CUDA graphs: the graph tables become ModeKeyedDict (key -> (key, mode)): vLLM UBatchWrapper.cudagraphs
  (DBO on), vLLM CUDAGraphWrapper.concrete_cudagraph_entries (DBO off), plugin GPUFFNModelRunner._cuda_graphs;
  vLLM GPUModelRunner._capture_cudagraphs runs once per allowed mode inside the single capture_model() call;
- per-step decision in the attention engine's scheduler process:
  Scheduler.schedule() attaches `afd_mode` to the SchedulerOutput it broadcasts (pickled) to every attention worker;
  Scheduler.update_from_output() measures the step's completion time. Workers only read the attribute.
  Decision (class Controller): per load bucket an anchor mode with an EWMA step time, and every other mode as an
  EWMA gap to the anchor measured against the anchor's neighbouring steps; bounded exploration until every allowed
  mode has AFD_RC_EXPLORE gap samples in a bucket; then argmin of estimate + lambda * quality cost (ties within the
  noise go to the lowest quality cost), with lambda updated online (primal-dual) so the average quality cost stays
  within the budget; epsilon re-exploration; CUSUM change detection on the gaps.
  AFD_RC_FIXED_MODE / AFD_RC_PATTERN=cycle override it (mechanism tests).
- attention DP > 1: ONE decision per step for all attention DP ranks, on
  the padded batch every rank runs. With attention DP the executor is "mp" (vllm/config/parallel.py:883-923,
  world_size_across_dp > 1), so the worker, where vLLM's per-step DP all-reduce runs (vllm.v1.worker.dp_utils._run_ar,
  from coordinate_batch_across_dp before the forward context is built), is a different process from the scheduler.
  Hence: the Controller lives in DP rank 0's WORKER. Per step, _run_ar gains a 5th row (each rank's pure-decode flag of
  its own SchedulerOutput; 1 for a DP dummy batch); after the all-reduce every attention worker computes the same bucket
  from it -- decode: ("d", next power of two >= max padded tokens over ranks), else ("m", bit length of the max
  unpadded tokens over ranks) -- rank 0 decides (Controller.decide_bucket = the v2 decide() body) on the first _run_ar
  of each executed step, and a second one-element all-reduce carries rank 0's mode to every rank. Step timing stays
  where v2 measures it: rank 0's scheduler stamps each SchedulerOutput with a step id (_afd_k), measures the step in
  update_from_output exactly as v2 (start = max(schedule time, previous completion)), and sends (id, seconds) to the
  worker on the next SchedulerOutput (_afd_obs); the worker observes it against the decision it made for that id. All
  schedulers attach afd_mode = FOLLOW. The plugin's per-step control payload (attention_metadata.py:218, sent from the
  forward-context hook, i.e. after the all-reduce) carries the agreed mode to every FFN rank, so the FFN side is
  unchanged (payload senders: attention rank a < F sends to FFN a, distributed/topology.py:161-168). Only processes
  that construct the attention runner take the agreed mode. DP = 1: the v2 path (decision in the scheduler) unchanged.
  Optional AFD_RC_MODESEQ_DIR: attention workers write the agreed mode and bucket of each all-reduce, FFN workers the
  mode of each control payload (modeseq_<role>_<pid>.txt, bucket_attn_<pid>.txt), so the two sides can be compared.
Nothing in vLLM or the plugin is edited. The v2 decision algorithm is unchanged.

v3 decision rule (decision rules resampled on logged per-bucket mode cycles; BF16 vs 8/8 budget-bound case: picks > 1 % slower than the fastest 5.5 % -> 0.6 %, total
cost per exploration episode 154 -> 48 ms): every estimate commits only after AFD_RC_EXPLORE = 10 samples per mode
(was 3; robust seed = median and median absolute deviation of those 10), and every gap sample is compared with the
ADJACENT anchor step only (AFD_RC_REF_ADJ = 1: the anchor's most recent step of the bucket within AFD_RC_REF_WIN;
was the median of its last <= 3 steps). Exploration still alternates anchor and the least-sampled mode, so each gap
sample is the step right after an anchor step of the same bucket. AFD_RC_EXPLORE=3 AFD_RC_REF_ADJ=0 = the v2 rule.

v4 (in an offline replay, v3 at budget 0.11 picked rotated BF16 in 23 % of mixed steps, where it is 5-28 % slower than 8/8 by the calibration): among the modes tied on speed (inside the tie band)
that have the same quality cost as the pick, the mode that sends the fewest bytes (forward + return bits) wins; applied
after the cheapest-tied and the budget-aware tie-break alike. With the ds16b costs this prefers 8/8 over rotated BF16
when the two tie. AFD_RC_TIE_BYTES = 1 (default); 0 = the v3 rule.
"""

import os
import sys

ENABLED = os.environ.get("AFD_RATE_CONTROLLER") == "1"
MODES = {0: (16, 16), 1: (8, 8), 2: (6, 8), 3: (6, 6)}
_LEVELS = {"lossless": (0, 1), "near": (0, 1, 2), "relaxed": (0, 1, 2, 3)}


# Policy:
#   AFD_RC_POLICY=budget (default): all four modes allowed; the dual variable lambda alone keeps the average quality
#     cost over recent steps within one budget (dPPL %). AFD_RC_LEVEL lossless / near / relaxed are presets for that
#     budget: 0.05 / 0.25 / 1.0 (AFD_RC_BUDGET overrides).
#   AFD_RC_POLICY=lists (ablation baseline): the earlier fixed allowed-mode list per level (_LEVELS), same budgets.
#   AFD_RC_MODES="m,m,..." overrides the allowed set under either policy.
_POLICY = os.environ.get("AFD_RC_POLICY", "budget")
_LEVEL = os.environ.get("AFD_RC_LEVEL", "lossless")
# lossless = detection limit of the perplexity test: median 95 % CI half-width of dPPL % over the rot-BF16 and b8 cases
# of all five models (30 cells) = 0.112 -> 0.11 (was 0.15 / 0.149 before
# the DS-MoE-16B harness fix). near / relaxed: code-only presets.
_PRESETS = {"lossless": 0.11, "near": 0.25, "relaxed": 1.0}
# Controller baselines, selected with AFD_RC_POLICY:
#   heuristic: mode 1 when the step's batch >= AFD_RC_CROSSOVER (decode steps: batch = padded decode batch; prefill /
#              mixed steps: batch = total scheduled tokens, lower edge of the log2 bin), else mode 0; allowed (0, 1)
#   table:     oracle replay, AFD_RC_TABLE="d8:0,d64:1,d256:2,m:0": mode per decode bucket (d<padded batch>); decode
#              buckets not listed take the nearest listed one (log2 distance); "m" = mode for every prefill / mixed step
#              (default: the first allowed mode); allowed = the modes named in the table
# AFD_RC_ALTERNATE="a,b:N" (overhead experiment): modes a and b alternate every N steps, regardless of load
_POLICY_OK = ("budget", "lists", "heuristic", "table")
if _POLICY not in _POLICY_OK:
    raise RuntimeError(f"afd_rate_ctl: AFD_RC_POLICY={_POLICY} ({' | '.join(_POLICY_OK)})")
_CROSS = int(os.environ.get("AFD_RC_CROSSOVER", "64"))
_TABLE = {}
for _e in filter(None, os.environ.get("AFD_RC_TABLE", "").split(",")):
    _k, _v = _e.split(":")
    _TABLE["m" if _k == "m" else ("d", int(_k[1:]))] = int(_v)
if _POLICY == "table" and not _TABLE:
    raise RuntimeError("afd_rate_ctl: AFD_RC_POLICY=table needs AFD_RC_TABLE")
_ALT = None
if os.environ.get("AFD_RC_ALTERNATE"):
    _ab, _n = os.environ["AFD_RC_ALTERNATE"].split(":")
    _ALT = (int(_ab.split(",")[0]), int(_ab.split(",")[1]), int(_n))
_TIMING = os.environ.get("AFD_RC_LOG_TIMING") == "1"   # decide / observe microseconds appended to the AFD_RC_LOG rows


def _allowed():
    if os.environ.get("AFD_RC_MODES"):
        return tuple(int(m) for m in os.environ["AFD_RC_MODES"].split(","))
    if _ALT is not None:
        return tuple(sorted({_ALT[0], _ALT[1]}))
    if _POLICY == "heuristic":
        return (0, 1)
    if _POLICY == "table":
        return tuple(sorted(set(_TABLE.values())))
    return _LEVELS[_LEVEL] if _POLICY == "lists" else (0, 1, 2, 3)


# Quality cost per mode, dPPL % vs plain BF16 (calibration: the paper's quality-cost table). Source, in order:
#  1. AFD_RC_QUALITY="q0,q1,q2,q3" (explicit override);
#  2. the per-model table configs/controller/rc_quality_l0_v1.env (computed from the offline
#     perplexity runs; path AFD_RC_QUALITY_FILE), entry AFD_RC_QUALITY_<AFD_MODEL_KEY>;
#  3. unknown model (no entry): only rot-BF16 and b8 are allowed (b8 was at most +0.4 % dPPL on all five measured
#     models), with placeholder costs 0 / 0.05, and a warning. Every process (scheduler, attention and FFN workers)
#     resolves this from the same environment and file, so the allowed modes and the captured graphs agree.
_QFILE = os.environ.get("AFD_RC_QUALITY_FILE",   # release default: <repo>/configs/controller/rc_quality_l0_v1.env, the costs the paper's controller runs loaded
                        os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, "configs", "controller", "rc_quality_l0_v1.env"))


def _quality():
    if os.environ.get("AFD_RC_QUALITY"):
        return [float(x) for x in os.environ["AFD_RC_QUALITY"].split(",")], "AFD_RC_QUALITY"
    key = os.environ.get("AFD_MODEL_KEY", "")
    try:
        for line in open(_QFILE):
            k, _, v = line.strip().partition("=")
            if key and k == f"AFD_RC_QUALITY_{key}":
                return [float(x) for x in v.strip('"').split(",")], f"{_QFILE} ({key})"
    except OSError:
        pass
    return None, f"no entry for model '{key}' in {_QFILE}"


_Q, _QSRC = _quality()
ALLOWED = _allowed()
if _Q is not None:
    # count only the error compression adds on top of mode 0: relative to the model's mode-0 cost,
    # floored at 0 (the budget covers the extra error, not rot-BF16's own rounding)
    _QABS = list(_Q)
    _Q = [max(0.0, q - _QABS[0]) for q in _QABS]
if _Q is None:
    _Q = [0.0, 0.05, 0.25, 0.6]
    _unknown = [m for m in ALLOWED if m not in (0, 1)]
    ALLOWED = tuple(m for m in ALLOWED if m in (0, 1)) or (0,)
    if ENABLED:
        print(f"[afd-rc] WARNING: unknown model ({_QSRC}): quality costs not measured, allowed modes limited to "
              f"rot-BF16 and b8 {ALLOWED}" + (f", dropped {tuple(_unknown)}" if _unknown else ""), file=sys.stderr, flush=True)
elif ENABLED:
    print(f"[afd-rc] policy={_POLICY} level={_LEVEL}; quality costs vs mode 0 {[round(q, 4) for q in _Q]} (absolute "
          f"{_QABS}) from {_QSRC}; allowed modes {ALLOWED}", file=sys.stderr, flush=True)
# ---- controller version 2 ----
# Defaults changed from version 1; each has an env switch back for A/B:
# AFD_RC_FREE_FLOOR=anchor (default; "" = v1): a new bucket's anchor is the highest mode that costs no more quality than
#   mode 0 (mode 1 when Q1 = Q0) instead of mode 0; mode 0 stays allowed and explored.  =drop: those cheaper-or-equal
#   lower modes are removed from the allowed set (not used: mode 0 beats mode 1 on IB at low batch).
# AFD_RC_EPS_CONV=N (off by default, as v1): eps probes only during the first N exploit steps of a bucket after its
#   (re)exploration. Proposed for v2 but NOT the default: with it, sims S2 / S6 (switch to mode 1 under congestion) never
#   switch and S3 stops using mode 3, because without probes the gap estimates of the other modes are never refreshed,
#   so their change detection cannot fire (isolated by testing each change alone).
# AFD_RC_ETA default 0.005 (v1: 0.0005): dual step size (set below).
# AFD_RC_GUARD=1 (off by default): when the running average quality exceeds the budget, exploit / eps picks are
#   restricted to modes with cost <= budget.
_FREE_FLOOR = os.environ.get("AFD_RC_FREE_FLOOR", "anchor")
_free = [m for m in ALLOWED if _Q[m] <= _Q[ALLOWED[0]]]
if _FREE_FLOOR == "drop" and len(_free) > 1:
    ALLOWED = tuple(m for m in ALLOWED if m not in _free or m == max(_free))
_FIRST = max(_free) if _FREE_FLOOR in ("anchor", "drop") else ALLOWED[0]
_EPS_CONV = int(os.environ.get("AFD_RC_EPS_CONV", "0"))
# AFD_RC_TIE_BUDGET=1 (release default: on, as in the paper's controller runs; AFD_RC_TIE_BUDGET=0 turns it off): budget-aware tie-break. While the average per-step
#   quality cost over the last AFD_RC_TIE_BUDGET_WIN executed steps (default 500) is below AFD_RC_TIE_BUDGET_FRAC (0.5)
#   x budget, the tied mode with the fastest point estimate wins (quality cost breaks exact ties); otherwise the default
#   rule (cheapest tied mode). The dual variable lambda still caps the average cost at the budget.
_TIE_BUDGET = os.environ.get("AFD_RC_TIE_BUDGET", "1") == "1"
_TB_WIN = int(os.environ.get("AFD_RC_TIE_BUDGET_WIN", "500"))
_TB_FRAC = float(os.environ.get("AFD_RC_TIE_BUDGET_FRAC", "0.5"))
_GUARD = os.environ.get("AFD_RC_GUARD") == "1"
# AFD_RC_ROBUST_SEED (default 1): the first AFD_RC_EXPLORE samples of every
#   estimate (each bucket's anchor time and each gap) set it to their MEDIAN, with the spread from their median
#   absolute deviation, unclipped; the robust EWMA takes over after them. Before (=0): the first sample seeded the
#   EWMA and the next ones were winsorized at +-4 x a floor-sized spread (+-8 % on a gap), so the estimate was in
#   effect the first sample. Example (bucket d128): rotated-BF16 gap samples -8.0 / +40.6 / +12.9 % vs 8/8 gave an estimate
#   of -6.3 % (median +12.9 %), so mode 0 won the tie for 848 steps while 6/8 and 8/8 were 10-20 % faster.
_ROBUST_SEED = os.environ.get("AFD_RC_ROBUST_SEED", "1") == "1"
_REF_ADJ = os.environ.get("AFD_RC_REF_ADJ", "1") == "1"   # v3: gap samples vs the adjacent anchor step only
_TIE_BYTES = os.environ.get("AFD_RC_TIE_BYTES", "1") == "1"   # v4: equal-cost tied modes -> fewest bytes
if ENABLED:
    print(f"[afd-rc] controller v2: rule=v4 explore_n={os.environ.get('AFD_RC_EXPLORE', '10')} ref_adj={int(_REF_ADJ)} tie_bytes={int(_TIE_BYTES)} free_floor={_FREE_FLOOR or 'off'} (first anchor m{_FIRST}) eps_conv={_EPS_CONV} "
          f"eta={os.environ.get('AFD_RC_ETA', '0.005')} guard={_GUARD} robust_seed={int(_ROBUST_SEED)} tie_budget={int(_TIE_BUDGET)} "
          f"(win={_TB_WIN} frac={_TB_FRAC}) allowed={ALLOWED}", file=sys.stderr, flush=True)
_FIXED = os.environ.get("AFD_RC_FIXED_MODE")
if ENABLED and _FIXED is not None and int(_FIXED) not in ALLOWED:
    raise RuntimeError(f"afd_rate_ctl: AFD_RC_FIXED_MODE={_FIXED} is not an allowed mode {ALLOWED} (no graphs captured)")
_PATTERN = os.environ.get("AFD_RC_PATTERN", "")
_STEP_MODE = [int(_FIXED) if _FIXED is not None else ALLOWED[0]]
_ROLE = [None]
FOLLOW = -1                 # afd_mode of a non-zero attention DP rank's SchedulerOutput: the mode comes from DP rank 0
_IS_ATTN = [False]          # set when the attention model runner is constructed (enables the DP-agreed mode)
_SEQ = {}
_CUR = [None]               # the attention worker's current step: [step id, decided?] or None
_PENDING = {}               # (DP rank 0 worker) step id -> (bucket, mode, why, decide microseconds)
_WCTL = [None]              # (DP rank 0 worker) the Controller


def _seq(role, m):
    """AFD_RC_MODESEQ_DIR: append one mode digit per event (newline every 100) to modeseq_<role>_<pid>.txt"""
    d = os.environ.get("AFD_RC_MODESEQ_DIR")
    if not d:
        return
    f = _SEQ.get(role)
    if f is None:
        os.makedirs(d, exist_ok=True)
        f = _SEQ[role] = [open(os.path.join(d, f"modeseq_{role}_{os.getpid()}.txt"), "a", buffering=1), 0]
    f[0].write(str(m) + ("\n" if f[1] % 100 == 99 or len(str(m)) > 1 else ""))
    f[1] += 1


def step_mode():
    return _STEP_MODE[0]


def set_step_mode(m):
    if m not in MODES:
        raise ValueError(f"afd_rate_ctl: unknown mode {m}")
    _STEP_MODE[0] = int(m)


def bits_fwd():
    return MODES[_STEP_MODE[0]][0]


def bits_ret():
    return MODES[_STEP_MODE[0]][1]


def all_bits():
    return sorted({b for m in ALLOWED for b in MODES[m]})


# budget per level (AFD_RC_BUDGET overrides); quality costs: _quality() above
_BUDGET = float(os.environ.get("AFD_RC_BUDGET", _PRESETS[_LEVEL]))


class Controller:
    """One per scheduler process. decide() per step; observe() with the step's measured time.

    Relative estimation: at constant load the step time itself swings slowly
    (e.g. bucket d64: 50-step block medians alternate 36 <-> 39.5 ms, lag-1 autocorrelation 0.54), and such a swing moves
    every mode together. So per load bucket one mode is the anchor (the current choice), and every other mode is
    estimated as a gap to it: log(t_mode / t_anchor), with t_anchor = median of the anchor's last <= 3 steps of the same
    bucket within the last AFD_RC_REF_WIN steps (fallback when there are none: the anchor's EWMA). In logged runs
    this gap has a spread of 2.5 % against 6.8 % for the raw step time. Change detection runs on the gap, so it fires
    only when the ranking may change, not when the load swings. Tie-break: modes whose score is within the noise of the
    best (max(AFD_RC_TIE, AFD_RC_TIE_K standard errors)) count as tied, and the tied mode with the lowest quality cost
    wins (no quality is spent for a speed gain that is not measurable).
    """

    def __init__(self):
        import collections
        import random
        self._deque = collections.deque
        self.rng = random.Random(0)
        self.explore_n = int(os.environ.get("AFD_RC_EXPLORE", "10"))   # v3 (v2: 3)
        self.eps = float(os.environ.get("AFD_RC_EPS", "0.02"))
        self.alpha = float(os.environ.get("AFD_RC_ALPHA", "0.1"))
        self.ref_win = int(os.environ.get("AFD_RC_REF_WIN", "20"))
        self.tie = float(os.environ.get("AFD_RC_TIE", "0.01"))       # minimum tie band (relative)
        # 3 standard errors: the tie test is repeated at every decision, and at 2 SE the gap estimate of an equal-speed
        # mode crossed the band by chance (sim S5, first version: -1.34 % gap at SE 0.63 % -> switched to b8 for 834
        # steps with no speed gain)
        self.tie_k = float(os.environ.get("AFD_RC_TIE_K", "3"))
        self.anchor = {}    # bucket -> anchor mode
        self.base = {}      # bucket -> [count, ewma_seconds, ewma_abs_dev] of the anchor's step time
        self.gap = {}       # (bucket, mode) -> [count, ewma_log_gap, ewma_abs_dev, cusum_up, cusum_down]
        self.recent = {}    # bucket -> deque of (step, mode, seconds)
        self.lam = 0.0      # seconds per % of quality cost
        self.eta = float(os.environ.get("AFD_RC_ETA", "0.005"))      # v2 default (v1: 0.0005)
        # budget: projected dual ascent lambda <- max(0, lambda + eta (q - B)) (default, AFD_RC_WINDOW=0). The max(0, .)
        # already keeps under-budget steps from building up credit. The earlier leaky form lambda <- (1 - 1/W) lambda +
        # eta (q - B) (AFD_RC_WINDOW=W > 0, kept as an option) has a steady-state overshoot of lambda* / (W eta): sim S9
        # (ds16b, budget 0.05, b8 4 ms faster at cost 0.156 -> lambda* >= 0.0256 s/%) realized 0.074 % = 0.05 + 0.026.
        self.window = float(os.environ.get("AFD_RC_WINDOW", "0"))
        # change detection (two-sided CUSUM on the standardized residual of each gap estimate):
        # g+ = max(0, g+ + z - delta), g- = max(0, g- - z - delta), z = (x - gap) / dev; alarm when g > h.
        self.cusum_delta = float(os.environ.get("AFD_RC_CUSUM_DELTA", "0.5"))
        self.cusum_h = float(os.environ.get("AFD_RC_CUSUM_H", "8"))
        self.exn = {}       # (v2) exploit steps per bucket since its last (re)exploration
        self.alarms = 0
        self.n = 0
        self.hist = {}
        self.qsum = 0.0
        self.qwin = collections.deque(maxlen=_TB_WIN)   # AFD_RC_TIE_BUDGET: per-step costs of the last _TB_WIN steps
        self.qwin_sum = 0.0
        self.tb_fast = 0    # exploit decisions where the budget-aware tie-break picked a faster, costlier mode
        self.seeds = {}     # AFD_RC_ROBUST_SEED: estimate key -> its first samples
        self.log_path = os.environ.get("AFD_RC_LOG")
        self._log = open(self.log_path, "a", buffering=1) if self.log_path else None

    @staticmethod
    def bucket(so):
        tot = int(so.total_num_scheduled_tokens)
        nreq = len(so.num_scheduled_tokens)
        if tot == 0:
            return None
        if tot == nreq:                                   # pure decode: padded capture sizes (powers of two)
            b = 1
            while b < tot:
                b *= 2
            return ("d", b)
        return ("m", tot.bit_length())                    # prefill / mixed: log2 bin of total tokens

    def _ref(self, bkt):
        """Anchor reference time for a gap sample: median of the anchor's last <= 3 steps of this bucket within the
        last ref_win steps; else the anchor's EWMA (rare buckets); None before the anchor has any sample."""
        a = self.anchor[bkt]
        ts = [t for (s, m, t) in self.recent.get(bkt, ()) if m == a and self.n - s <= self.ref_win][-3:]
        if ts and _REF_ADJ:          # v3: the adjacent (most recent) anchor step only
            return ts[-1]
        if ts:
            return sorted(ts)[len(ts) // 2]
        c = self.base.get(bkt)
        return c[1] if c and c[0] else None

    def decide(self, so):
        return self.decide_bucket(self.bucket(so))

    def decide_bucket(self, bkt):
        if _FIXED is not None:
            return int(_FIXED), bkt, "fixed"
        if _PATTERN == "cycle":
            return ALLOWED[self.n % len(ALLOWED)], bkt, "cycle"
        if _ALT is not None:
            return (_ALT[0] if (self.n // _ALT[2]) % 2 == 0 else _ALT[1]), bkt, "alternate"
        if _POLICY == "heuristic":
            if bkt is None:
                return 0, bkt, "heuristic"
            batch = bkt[1] if bkt[0] == "d" else 2 ** (bkt[1] - 1)
            return (1 if batch >= _CROSS else 0), bkt, "heuristic"
        if _POLICY == "table":
            if bkt is None or bkt[0] == "m":
                return _TABLE.get("m", ALLOWED[0]), bkt, "table"
            if bkt in _TABLE:
                return _TABLE[bkt], bkt, "table"
            ds = [k for k in _TABLE if k != "m"]
            if not ds:
                return ALLOWED[0], bkt, "table"
            near = min(ds, key=lambda k: abs(_log(k[1]) - _log(bkt[1])))
            return _TABLE[near], bkt, "table"
        if bkt is None:
            return ALLOWED[0], bkt, "empty"
        a = self.anchor.setdefault(bkt, _FIRST)
        others = [m for m in ALLOWED if m != a]
        counts = {m: self.gap.get((bkt, m), [0])[0] for m in others}
        under = [m for m in others if counts[m] < self.explore_n]
        if under or self.base.get(bkt, [0])[0] == 0:
            # exploration alternates anchor and the least-sampled other mode, so every gap sample has a fresh reference
            rec = self.recent.get(bkt)
            fresh = rec and rec[-1][1] == a and self.n - rec[-1][0] <= self.ref_win
            if not under or not fresh:
                return a, bkt, "explore"
            return min(under, key=lambda m: (counts[m], m)), bkt, "explore"
        A = self.base[bkt][1]
        score, band = {a: A + self.lam * _Q[a]}, {a: 0.0}
        for m in others:
            g = self.gap[(bkt, m)]
            score[m] = A * _exp(g[1]) + self.lam * _Q[m]
            # standard error of the gap estimate: sd * sqrt(max(1/n, alpha / (2 - alpha))) (few samples right after
            # exploration, the EWMA's steady state later), sd ~ 1.25 * mean absolute deviation
            band[m] = 1.25 * g[2] * max(1.0 / g[0], self.alpha / (2 - self.alpha)) ** 0.5
        cand = list(ALLOWED)
        if _GUARD and self.n and self.qsum / self.n > _BUDGET:
            cand = [m for m in ALLOWED if _Q[m] <= _BUDGET] or cand
        best = min(cand, key=score.get)
        tied = [m for m in cand if score[m] <= score[best] + A * max(self.tie, self.tie_k * max(band[m], band[best]))]
        pick = min(tied, key=lambda m: (_Q[m], score[m]))
        if _TIE_BUDGET and len(tied) > 1 and self.qwin and self.qwin_sum / len(self.qwin) < _TB_FRAC * _BUDGET:
            fast = min(tied, key=lambda m: (score[m], _Q[m]))   # budget headroom: fastest point estimate among tied
            if fast != pick:
                self.tb_fast += 1
                pick = fast
        if _TIE_BYTES:                # v4: equal quality cost and tied speed -> the mode sending the fewest bytes
            pick = min([m for m in tied if _Q[m] == _Q[pick]], key=lambda m: (sum(MODES[m]), m != pick))
        if pick != a:
            self._rebase(bkt, pick)
            a = pick
        en = self.exn.get(bkt, 0)
        self.exn[bkt] = en + 1
        if (not _EPS_CONV or en < _EPS_CONV) and self.rng.random() < self.eps:
            rest = [m for m in cand if m != a]
            if rest:
                return self.rng.choice(rest), bkt, "eps"
        return a, bkt, "exploit"

    def _rebase(self, bkt, new):
        """Make `new` the bucket's anchor: gaps become relative to it (log gaps subtract), base time scales."""
        old = self.anchor[bkt]
        gn = self.gap.pop((bkt, new))
        for m in ALLOWED:
            if m in (old, new):
                continue
            c = self.gap.get((bkt, m))
            if c:
                c[1] -= gn[1]
                c[3] = c[4] = 0.0
        self.gap[(bkt, old)] = [gn[0], -gn[1], gn[2], 0.0, 0.0]
        self.base[bkt][1] *= _exp(gn[1])
        self.anchor[bkt] = new

    def _ewma(self, c, x, floor):
        """Robust EWMA update of c = [count, mean, abs_dev, ...]: the sample enters winsorized at mean +- 4 dev, so
        isolated outlier steps (GC pauses, a slow transfer) cannot flip the ranking. Returns the clipped z."""
        if c[0] == 0:
            c[1], c[2] = x, 2 * floor
            c[0] = 1
            return 0.0
        dev = max(c[2], floor)
        z = max(-4.0, min(4.0, (x - c[1]) / dev))
        xs = c[1] + z * dev
        c[1] = (1 - self.alpha) * c[1] + self.alpha * xs
        c[2] = (1 - self.alpha) * c[2] + self.alpha * abs(xs - c[1])
        c[0] += 1
        return z

    def _seed(self, key, c, x, floor):
        """AFD_RC_ROBUST_SEED: one of the first explore_n samples of estimate c = [count, mean, abs_dev, ...] -> mean =
        median of the samples so far, abs_dev = their median absolute deviation (>= floor). Returns z = 0 (no CUSUM)."""
        s = self.seeds.setdefault(key, [])
        if c[0] == 0:
            s.clear()
        s.append(x)
        o = sorted(s)
        med = (o[(len(o) - 1) // 2] + o[len(o) // 2]) / 2
        d = sorted(abs(v - med) for v in o)
        c[0], c[1], c[2] = len(s), med, max(2 * floor if len(s) == 1 else floor, (d[(len(d) - 1) // 2] + d[len(d) // 2]) / 2)
        return 0.0

    def _update(self, bkt, mode, seconds):
        a = self.anchor.setdefault(bkt, _FIRST)
        if mode == a:
            c = self.base.setdefault(bkt, [0, 0.0, 0.0])
            if _ROBUST_SEED and c[0] < self.explore_n:
                self._seed((bkt, "base"), c, seconds, 0.02 * (c[1] or seconds))
            else:
                self._ewma(c, seconds, 0.02 * (c[1] or seconds))      # floor: 2 % of the mean
        else:
            ref = self._ref(bkt)
            if ref:
                c = self.gap.setdefault((bkt, mode), [0, 0.0, 0.0, 0.0, 0.0])
                first = c[0] == 0
                seeding = _ROBUST_SEED and c[0] < self.explore_n
                if seeding:
                    z = self._seed((bkt, mode), c, _log(seconds / ref), 0.01)
                else:
                    z = self._ewma(c, _log(seconds / ref), 0.01)      # floor: 1 % gap
                if not first and not seeding:
                    c[3] = max(0.0, c[3] + z - self.cusum_delta)
                    c[4] = max(0.0, c[4] - z - self.cusum_delta)
                    if c[3] > self.cusum_h or c[4] > self.cusum_h:
                        self._alarm(bkt, mode, seconds / ref, "up" if c[3] > self.cusum_h else "down")
        self.recent.setdefault(bkt, self._deque(maxlen=16)).append((self.n, mode, seconds))

    def _alarm(self, bkt, mode, ratio, direction):
        """The gap between `mode` and the anchor shifted (e.g. the link became congested or recovered): the bucket's
        gaps are re-measured (exploration), the anchor and its base time are kept."""
        self.alarms += 1
        self.exn[bkt] = 0
        for m in ALLOWED:
            if (bkt, m) in self.gap:
                self.gap[(bkt, m)] = [0, 0.0, 0.0, 0.0, 0.0]
        print(f"[afd-rc] pid={os.getpid()} step={self.n} change detected ({direction}) bucket={bkt} mode={mode} "
              f"gap_sample={100 * (ratio - 1):+.1f}% vs anchor m{self.anchor[bkt]} -> re-exploring the bucket "
              f"(alarms={self.alarms})", flush=True)

    def observe(self, bkt, mode, seconds, why, decide_us=None):
        import time as _t
        t_obs = _t.perf_counter()
        self.n += 1
        self.hist[mode] = self.hist.get(mode, 0) + 1
        self.qsum += _Q[mode]
        if len(self.qwin) == self.qwin.maxlen:
            self.qwin_sum -= self.qwin[0]
        self.qwin.append(_Q[mode])
        self.qwin_sum += _Q[mode]
        if bkt is not None and why in ("explore", "exploit", "eps"):
            self._update(bkt, mode, seconds)
        leak = (1 - 1 / self.window) if self.window > 0 else 1.0
        self.lam = max(0.0, leak * self.lam + self.eta * (_Q[mode] - _BUDGET))
        if self._log:
            extra = ""
            if _TIMING:   # decide() time (scheduler side) and observe() time up to here, microseconds
                extra = f",{decide_us if decide_us is not None else -1:.1f},{1e6 * (_t.perf_counter() - t_obs):.1f}"
            self._log.write(f"{self.n},{bkt[0] if bkt else ''},{bkt[1] if bkt else ''},{mode},{why},{seconds:.6f},{self.lam:.6g}{extra}\n")
        if self.n in (1, 100, 1000) or self.n % 5000 == 0:
            tbl = {}
            for b in sorted(self.anchor):
                c = self.base.get(b, [0, 0.0])
                tbl[f"{b[0]}{b[1]}"] = f"anchor m{self.anchor[b]} {c[1] * 1e3:.2f}ms/{c[0]} " + " ".join(
                    f"m{m}:{100 * (_exp(g[1]) - 1):+.1f}%/{g[0]}" for (bb, m), g in sorted(self.gap.items()) if bb == b)
            print(f"[afd-rc] pid={os.getpid()} steps={self.n} modes={dict(sorted(self.hist.items()))} "
                  f"avg_q={self.qsum / self.n:.3f}% budget={_BUDGET}% lambda={self.lam:.4g} alarms={self.alarms} "
                  f"robust_seed={int(_ROBUST_SEED)} tie_budget={int(_TIE_BUDGET)} win_q={self.qwin_sum / max(1, len(self.qwin)):.3f}% tb_fast={self.tb_fast} "
                  f"table={tbl}", flush=True)


def _exp(x):
    import math
    return math.exp(x)


def _log(x):
    import math
    return math.log(x)


_CTL = [None]


def _patch_scheduler(mod):
    """vllm.v1.core.sched.scheduler.Scheduler (attention engine process only; the FFN runs no scheduler)."""
    import time
    S = mod.Scheduler
    orig_s, orig_u = S.schedule, S.update_from_output
    if getattr(orig_s, "_afd_rc", False):
        return
    last_done = [None]
    dp_k, dp_t, dp_obs = [0], {}, []        # (DP > 1, rank 0) step ids, schedule times, observations for the worker

    def schedule(self, *a, **kw):
        so = orig_s(self, *a, **kw)
        pc = self.vllm_config.parallel_config
        if int(pc.data_parallel_size) > 1:
            so.afd_mode = FOLLOW        # DP rank 0's worker decides for every rank (dp_utils._run_ar patch)
            if int(pc.data_parallel_rank) == 0:
                dp_k[0] += 1
                so._afd_k = dp_k[0]
                dp_t[dp_k[0]] = time.perf_counter()
                so._afd_obs = list(dp_obs)
                dp_obs.clear()
            return so
        if _CTL[0] is None:
            _CTL[0] = Controller()
            print(f"[afd-rc] pid={os.getpid()} controller in the scheduler of attention DP rank "
                  f"{int(pc.data_parallel_rank)} of {int(pc.data_parallel_size)}", flush=True)
        td = time.perf_counter()
        m, bkt, why = _CTL[0].decide(so)
        so.afd_mode = m
        so._afd_rc = (bkt, why, time.perf_counter(), 1e6 * (time.perf_counter() - td))
        return so

    def update_from_output(self, scheduler_output, *a, **kw):
        t = time.perf_counter()
        k = getattr(scheduler_output, "_afd_k", None)
        if k is not None:                     # DP > 1, rank 0: v2's step-time measurement, observed by the worker
            t_sched = dp_t.pop(k, t)
            start = t_sched if last_done[0] is None else max(t_sched, last_done[0])
            dp_obs.append((k, t - start))
            for old in [x for x in dp_t if x < k - 1000]:
                dp_t.pop(old)
        info = getattr(scheduler_output, "_afd_rc", None)
        if info is not None and _CTL[0] is not None:
            bkt, why, t_sched, dec_us = info
            start = t_sched if last_done[0] is None else max(t_sched, last_done[0])
            _CTL[0].observe(bkt, scheduler_output.afd_mode, t - start, why, dec_us)
        last_done[0] = t
        return orig_u(self, scheduler_output, *a, **kw)

    schedule._afd_rc = update_from_output._afd_rc = True
    S.schedule, S.update_from_output = schedule, update_from_output


# ---------------------------------------------------------------------------------------------------------------
class ModeKeyedDict(dict):
    """dict whose keys are silently extended with the current step mode: callers keep using their own keys."""

    def _k(self, k):
        return (k, _STEP_MODE[0])

    def __getitem__(self, k):
        return dict.__getitem__(self, self._k(k))

    def __setitem__(self, k, v):
        dict.__setitem__(self, self._k(k), v)

    def __contains__(self, k):
        return dict.__contains__(self, self._k(k))

    def get(self, k, default=None):
        return dict.get(self, self._k(k), default)

    def pop(self, k, *default):
        return dict.pop(self, self._k(k), *default)

    def setdefault(self, k, default=None):
        return dict.setdefault(self, self._k(k), default)


def _wrap_init(cls, attr):
    orig = cls.__init__
    if getattr(orig, "_afd_rc", False):
        return

    def __init__(self, *a, **kw):
        orig(self, *a, **kw)
        cur = getattr(self, attr, None)
        if isinstance(cur, dict) and not isinstance(cur, ModeKeyedDict):
            new = ModeKeyedDict()
            for k, v in cur.items():
                dict.__setitem__(new, (k, _STEP_MODE[0]), v)
            setattr(self, attr, new)

    __init__._afd_rc = True
    cls.__init__ = __init__


# ---------------------------------------------------------------------------------------------------------------
def _patch_metadata(mod):
    enc, dec = mod.encode_control_payload, mod.decode_control_payload
    if getattr(enc, "_afd_rc", False):
        return
    import json

    def encode_control_payload(payload):
        d = json.loads(enc(payload).decode("utf-8"))
        d["afd_mode"] = _STEP_MODE[0]
        return json.dumps(d, separators=(",", ":"), sort_keys=True).encode("utf-8")

    def decode_control_payload(payload_bytes):
        d = json.loads(payload_bytes.decode("utf-8"))
        if "afd_mode" in d:
            set_step_mode(int(d["afd_mode"]))      # FFN side: the step it is about to run uses this mode
            if not _IS_ATTN[0]:
                _seq("ffn", int(d["afd_mode"]))
        return dec(payload_bytes)

    encode_control_payload._afd_rc = decode_control_payload._afd_rc = True
    mod.encode_control_payload, mod.decode_control_payload = encode_control_payload, decode_control_payload


def _patch_gpu_model_runner(mod):
    C = mod.GPUModelRunner
    orig_cap = C._capture_cudagraphs
    if getattr(orig_cap, "_afd_rc", False):
        return

    def _capture_cudagraphs(self, *a, **kw):
        # one capture pass per allowed mode, inside the single capture_model() call (graph pool shared)
        prev = _STEP_MODE[0]
        try:
            for m in ALLOWED:
                set_step_mode(m)
                print(f"[afd-rc] pid={os.getpid()} capturing CUDA graphs for mode {m} {MODES[m]}", flush=True)
                orig_cap(self, *a, **kw)
        finally:
            set_step_mode(prev)

    _capture_cudagraphs._afd_rc = True
    C._capture_cudagraphs = _capture_cudagraphs


def _patch_attention_runner(mod):
    C = mod.AFDAttentionModelRunner
    orig = C.execute_model
    if getattr(orig, "_afd_rc", False):
        return
    counts = {}

    def execute_model(self, scheduler_output, *a, **kw):
        m = getattr(scheduler_output, "afd_mode", None)
        if m is None:
            raise RuntimeError("afd_rate_ctl: SchedulerOutput carries no afd_mode (scheduler patch not active)")
        if m != FOLLOW:
            set_step_mode(m)        # DP = 1: the scheduler's decision
        else:                       # DP > 1: decided in _run_ar (rank 0's worker), see the module header
            k = getattr(scheduler_output, "_afd_k", None)
            if k is not None:       # rank 0
                if _WCTL[0] is None:
                    _WCTL[0] = Controller()
                    print(f"[afd-rc] pid={os.getpid()} controller in the worker of attention DP rank 0 "
                          f"(DP {int(self.parallel_config.data_parallel_size)})", flush=True)
                for kk, secs in getattr(scheduler_output, "_afd_obs", ()):
                    p = _PENDING.pop(kk, None)
                    if p is not None:
                        bkt, mm, why, dec_us = p
                        _WCTL[0].observe(bkt, mm, secs, why, dec_us)
                for old in [x for x in _PENDING if x < k - 1000]:
                    _PENDING.pop(old)
            tot_ = int(scheduler_output.total_num_scheduled_tokens)
            _CUR[0] = [k, False, 1 if tot_ > 0 and tot_ == len(scheduler_output.num_scheduled_tokens) else 0]
        try:
            res = orig(self, scheduler_output, *a, **kw)
        finally:
            _CUR[0] = None
        mm = _STEP_MODE[0]
        counts[mm] = counts.get(mm, 0) + 1
        tot = sum(counts.values())
        if tot in (1, 10, 100) or tot % 1000 == 0:
            print(f"[afd-rc] pid={os.getpid()} worker steps={tot} mode_counts={dict(sorted(counts.items()))}", flush=True)
        return res

    execute_model._afd_rc = True
    C.execute_model = execute_model
    orig_init = C.__init__

    def __init__(self, *a, **kw):
        # attention process from construction on, so that DP dummy batches (idle ranks, capture) also take the agreed mode
        _IS_ATTN[0] = True
        orig_init(self, *a, **kw)

    C.__init__ = __init__


def _bucket_from_ar(tensor):
    """the step's bucket from the all-reduced _run_ar tensor (identical on every rank): rows 0 / 1 = unpadded / padded
    tokens per rank, row 4 = each rank's pure-decode flag"""
    dec = int(tensor[4].min().item()) == 1
    if dec:
        n = int(tensor[1].max().item())
        if n <= 0:
            return None
        b = 1
        while b < n:
            b *= 2
        return ("d", b)
    n = int(tensor[0].max().item())
    return ("m", n.bit_length()) if n > 0 else None


def _patch_dp_utils(mod):
    """vllm.v1.worker.dp_utils._run_ar (vLLM 0.26.0 body + a 5th row, the pure-decode flag) + a second one-element
    all-reduce with DP rank 0's mode (module header). The .item() reads are on the same pre-forward path where vLLM's
    _post_process_* already read this tensor on the host (main thread, not inside the forward)."""
    orig = mod._run_ar
    if getattr(orig, "_afd_rc", False):
        return
    import time
    import torch
    import torch.distributed as dist

    def _run_ar(should_ubatch, orig_num_tokens_per_ubatch, padded_num_tokens_per_ubatch, cudagraph_mode,
                parallel_config):
        dp_size = parallel_config.data_parallel_size
        dp_rank = parallel_config.data_parallel_rank
        device, group = mod._get_device_and_group(parallel_config)
        cur = _CUR[0]
        tensor_cpu = torch.zeros(5, dp_size, dtype=torch.int32)
        tensor_cpu[0][dp_rank] = orig_num_tokens_per_ubatch
        tensor_cpu[1][dp_rank] = padded_num_tokens_per_ubatch
        tensor_cpu[2][dp_rank] = 1 if should_ubatch else 0
        tensor_cpu[3][dp_rank] = cudagraph_mode
        tensor_cpu[4][dp_rank] = cur[2] if cur is not None else 1      # DP dummy batch / capture: counts as decode
        tensor = tensor_cpu.to(device, non_blocking=True)
        dist.all_reduce(tensor, group=group)
        if _IS_ATTN[0]:
            bkt = _bucket_from_ar(tensor)
            if dp_rank == 0 and cur is not None and cur[0] is not None and not cur[1] and _WCTL[0] is not None:
                td = time.perf_counter()
                m, bkt_, why = _WCTL[0].decide_bucket(bkt)
                _PENDING[cur[0]] = (bkt_, m, why, 1e6 * (time.perf_counter() - td))
                cur[1] = True
                set_step_mode(m)
            mt = torch.zeros(1, dtype=torch.int32)
            if dp_rank == 0:
                mt[0] = _STEP_MODE[0] + 1
            mt = mt.to(device, non_blocking=True)
            dist.all_reduce(mt, group=group)
            m = int(mt.item()) - 1
            if m in MODES:
                set_step_mode(m)
            _seq("attn", _STEP_MODE[0])
            _seq("bucket_attn", f"{bkt[0]}{bkt[1]}" if bkt else "none")
        return tensor

    _run_ar._afd_rc = True
    mod._run_ar = _run_ar


_TARGETS = {
    "vllm.v1.worker.dp_utils": _patch_dp_utils,
    "afd_plugin.connectors.metadata": _patch_metadata,
    "vllm.v1.worker.gpu_model_runner": _patch_gpu_model_runner,
    "vllm.v1.worker.gpu_ubatch_wrapper": lambda m: _wrap_init(m.UBatchWrapper, "cudagraphs"),
    "vllm.compilation.cuda_graph": lambda m: _wrap_init(m.CUDAGraphWrapper, "concrete_cudagraph_entries"),
    "afd_plugin.v1.worker.ffn_model_runner": lambda m: _wrap_init(m.GPUFFNModelRunner, "_cuda_graphs"),
    "afd_plugin.v1.worker.attention_model_runner": _patch_attention_runner,
    "vllm.v1.core.sched.scheduler": _patch_scheduler,
}


def install():
    import importlib.abc
    import importlib.util

    pending = set()
    for name, fn in _TARGETS.items():
        if name in sys.modules:
            fn(sys.modules[name])
        else:
            pending.add(name)
    if not pending:
        return

    class _RCOnImport(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname not in pending:
                return None
            pending.discard(fullname)
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(fullname)
            finally:
                if pending:
                    sys.meta_path.insert(0, self)
            if spec is None or spec.loader is None:
                return spec
            orig_exec = spec.loader.exec_module

            def exec_module(module, _fn=_TARGETS[fullname]):
                orig_exec(module)
                _fn(module)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _RCOnImport())
    print(f"[afd-rc] pid={os.getpid()} rate controller mechanism installed: allowed modes "
          f"{[(m, MODES[m]) for m in ALLOWED]} fixed={_FIXED} pattern={_PATTERN or None}", flush=True)
