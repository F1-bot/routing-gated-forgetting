"""Stage-0 equivalence verdict (pre-specified tolerances; see plan_mi300x_exploratory.md, section 3).

  python compare_equiv.py --ref REF.json --evals EVALS.jsonl --train TRAIN_DIR --out stage0_equivalence.json

Held-out cross-entropy of the same checkpoint (fp32, same windows), MI300X minus the recorded value:
  PASS |d| <= 1e-4 nats; FLAG 1e-4 < |d| <= 1e-3; STOP |d| > 1e-3.
Training-path check (same seed, data order, batch shape and schedule as the recorded local run), train loss at the
logged steps: MoE steps 10 and 20, NESTOR steps 2 to 4: PASS |d| <= 0.01, FLAG <= 0.05, STOP > 0.05;
NESTOR steps 5 to 12 (after warm-up, divergence grows): FLAG > 0.05, STOP > 0.2.
Overall: STOP if any STOP, else FLAG if any FLAG, else PASS. Missing items are listed and make the verdict at
least FLAG (NESTOR and MoE base 2 evaluations are required; their absence is STOP).
"""
from __future__ import annotations

import argparse
import json
import os


def tier(d: float, pass_tol: float, flag_tol: float) -> str:
    return "PASS" if d <= pass_tol else ("FLAG" if d <= flag_tol else "STOP")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--evals", required=True, help="jsonl: one object per eval with keys model, set, config, ce, tokens")
    ap.add_argument("--train", default=None, help="dir with run_short JSON files moe_trainpath.json / nestor_trainpath.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ref = json.load(open(a.ref, encoding="utf-8"))
    ev = ref["eval_4k_fp32"]
    rows, missing = [], []
    evals = [json.loads(l) for l in open(a.evals, encoding="utf-8") if l.strip()] if os.path.exists(a.evals) else []
    targets = [("nestor", "local", "local_flags"), ("nestor", "h100", "h100_flags"), ("moe_b2", "h100", "local_flags"),
               ("moe_b1", "local", "local_flags"), ("dense", "local", "local_flags"), ("moe_b3", "h100", "local_flags")]
    required = {("nestor", "local"), ("moe_b2", "h100")}
    for model, plat, cfg in targets:
        for s in ("val09", "val10"):
            refv = ev.get(model, {}).get(plat, {}).get(s)
            got = [e for e in evals if e["model"] == model and e["set"] == s and e["config"] == cfg]
            if refv is None:
                continue
            if not got:
                missing.append(f"{model}/{s}/{cfg}")
                continue
            g = got[-1]
            tok_ok = g.get("tokens") == ev["tokens"][s]
            d = abs(g["ce"] - refv)
            rows.append({"kind": "eval", "model": model, "set": s, "config": cfg, "reference": plat, "ref": refv,
                         "mi300x": g["ce"], "abs_diff": d, "tokens": g.get("tokens"), "tokens_ok": tok_ok,
                         "tier": tier(d, 1e-4, 1e-3) if tok_ok else "STOP"})
    tr = ref["train_loss_reference"]
    for name, key, steps_tight, steps_loose in (("moe_trainpath.json", "moe_b1_steps", ["10", "20"], []),
                                                ("nestor_trainpath.json", "nestor_e2e_steps", ["2", "3", "4"],
                                                 [str(i) for i in range(5, 13)])):
        p = os.path.join(a.train or "", name)
        if not a.train or not os.path.exists(p):
            missing.append(name)
            continue
        got = json.load(open(p))["loss"]
        for s in steps_tight + steps_loose:
            if s not in tr[key]:
                continue
            if s not in got:
                missing.append(f"{name}:step{s}")
                continue
            d = abs(got[s] - tr[key][s])
            t = tier(d, 0.01, 0.05) if s in steps_tight else tier(d, 0.05, 0.2)
            rows.append({"kind": "train", "run": name, "step": int(s), "ref": tr[key][s], "mi300x": got[s],
                         "abs_diff": d, "tier": t})
    tiers = [r["tier"] for r in rows]
    verdict = "STOP" if "STOP" in tiers else ("FLAG" if "FLAG" in tiers or missing else "PASS")
    have = {(r["model"], r["reference"]) for r in rows if r["kind"] == "eval"}
    if not required <= have:
        verdict = "STOP"
    out = {"verdict": verdict, "rows": rows, "missing": missing,
           "rule": "eval |d|: PASS<=1e-4, FLAG<=1e-3, STOP>1e-3; train: MoE 10/20 and NESTOR 2-4 PASS<=0.01, FLAG<=0.05; NESTOR 5-12 FLAG>0.05, STOP>0.2",
           "max_eval_abs_diff": max((r["abs_diff"] for r in rows if r["kind"] == "eval"), default=None)}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"[equiv] verdict {verdict}; max eval |d| {out['max_eval_abs_diff']}; missing {missing}")
    for r in rows:
        print(f"[equiv] {r['tier']:4s} {r.get('model', r.get('run'))} {r.get('set', r.get('step'))} "
              f"{r.get('config', '')} ref {r['ref']:.9f} mi300x {r['mi300x']:.9f} |d| {r['abs_diff']:.3g}")
    return {"PASS": 0, "FLAG": 10, "STOP": 20}[verdict]


if __name__ == "__main__":
    raise SystemExit(main())
