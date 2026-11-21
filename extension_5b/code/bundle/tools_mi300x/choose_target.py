"""Pre-specified token-target rule for stage 2 (plan_mi300x_exploratory.md, section 4).

  python choose_target.py --throughput stage0_throughput.json [--data-record DATA.record.json] [--budget-h 35]
                          --out stage2_decision.json

Targets T in {5B, 3B, 2B}. Steps scale the authors' 5B schedule: steps(T) = 19,080 x T / 5B (7,632 / 11,448 /
19,080), warm-up = round(0.08 x steps) (611 / 916 / 1,526; the authors' 8 % rule), cosine to 1e-5 ending at steps(T).
Measured inputs (stage 0, steady state, median sec_per_step after the first 5 logged steps): s_M and s_N alone at
their fastest valid batch shape; s_M,c and s_N,c with both jobs on the GPU at once.
  W_seq(T) = steps(T) x (s_M + s_N) x 1.05 + 0.5 h
  W_con(T) = [t1 + (steps(T) - t1 / s_slow,c) x s_slow] x 1.05 + 0.5 h, t1 = steps(T) x s_fast,c
  mode = concurrent if W_con < 0.95 x W_seq, else sequential (both evaluated at 5B; the ratio does not depend on T)
  target = the largest T with W_mode(T) <= budget (35 h) and steps(T) x 64 <= available 4,096-token windows.
If no T qualifies, the record says target "none" and stage 2 is not run.
"""
from __future__ import annotations

import argparse
import json
import time

STEPS = {"5B": 19080, "3B": 11448, "2B": 7632}
WARMUP = {"5B": 1526, "3B": 916, "2B": 611}  # round(0.08 x steps), the authors' rule
OVERHEAD = 1.05
FIXED_H = 0.5


def best(runs: dict, model: str) -> tuple[str | None, dict | None]:
    ok = {k: v for k, v in runs.items() if v.get("model") == model and not v.get("concurrent")
          and v.get("sec_per_step_median") and not v.get("oom") and not v.get("traceback") and v.get("n_timed", 0) >= 10}
    if not ok:
        return None, None
    k = min(ok, key=lambda x: ok[x]["sec_per_step_median"])
    return k, ok[k]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--throughput", required=True)
    ap.add_argument("--data-record", default=None)
    ap.add_argument("--budget-h", type=float, default=35.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tp = json.load(open(a.throughput))
    runs = tp["runs"]
    km, rm = best(runs, "moe")
    kn, rn = best(runs, "nestor")
    out = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "budget_h": a.budget_h, "rule": __doc__}
    if not rm or not rn:
        out.update(target="none", reason="no valid alone-throughput measurement for both models")
        json.dump(out, open(a.out, "w"), indent=1)
        print("[target] none:", out["reason"])
        return 2
    sM, sN = rm["sec_per_step_median"], rn["sec_per_step_median"]
    con = {k: v for k, v in runs.items() if v.get("concurrent")}
    cm = [v for v in con.values() if v.get("model") == "moe" and v.get("sec_per_step_median") and not v.get("oom")]
    cn = [v for v in con.values() if v.get("model") == "nestor" and v.get("sec_per_step_median") and not v.get("oom")]
    sMc = cm[0]["sec_per_step_median"] if cm else None
    sNc = cn[0]["sec_per_step_median"] if cn else None
    windows = None
    if a.data_record:
        try:
            windows = json.load(open(a.data_record))["windows_4096"]
        except Exception:  # noqa: BLE001
            windows = None

    def w_seq(steps: int) -> float:
        return steps * (sM + sN) * OVERHEAD / 3600 + FIXED_H

    def w_con(steps: int) -> float | None:
        if not sMc or not sNc:
            return None
        (s_fast_c, s_slow_c, s_slow) = (sMc, sNc, sN) if sMc <= sNc else (sNc, sMc, sM)
        t1 = steps * s_fast_c
        rest = max(0.0, steps - t1 / s_slow_c)
        return (t1 + rest * s_slow) * OVERHEAD / 3600 + FIXED_H

    proj = {T: {"steps": n, "warmup": WARMUP[T], "W_seq_h": round(w_seq(n), 2),
                "W_con_h": (round(w_con(n), 2) if w_con(n) is not None else None),
                "windows_needed": n * 64, "data_ok": (windows is None or n * 64 <= windows)} for T, n in STEPS.items()}
    mode = "concurrent" if (proj["5B"]["W_con_h"] is not None and proj["5B"]["W_con_h"] < 0.95 * proj["5B"]["W_seq_h"]) else "sequential"
    target = "none"
    for T in ("5B", "3B", "2B"):
        W = proj[T]["W_con_h"] if mode == "concurrent" else proj[T]["W_seq_h"]
        if W <= a.budget_h and proj[T]["data_ok"]:
            target = T
            break
    out.update(target=target, mode=mode, steps=STEPS.get(target), warmup=WARMUP.get(target),
               moe_run=km, nestor_run=kn, s_moe=sM, s_nestor=sN, s_moe_concurrent=sMc, s_nestor_concurrent=sNc,
               micro_moe=rm.get("micro"), micro_nestor=rn.get("micro"), nestor_varlen=rn.get("varlen"),
               windows_available=windows, projections=proj,
               projected_hours=(proj[target]["W_con_h"] if mode == "concurrent" else proj[target]["W_seq_h"]) if target != "none" else None)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"[target] {target} ({mode}); s_moe {sM:.3f} s_nestor {sN:.3f} concurrent {sMc} / {sNc}; "
          f"projections {json.dumps({k: (v['W_seq_h'], v['W_con_h']) for k, v in proj.items()})}")
    return 0 if target != "none" else 2


if __name__ == "__main__":
    raise SystemExit(main())
