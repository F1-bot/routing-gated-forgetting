"""Summarise the exploratory MI300X results into one JSON and one Markdown table (no inference beyond description).

  python summarize_mi300x.py --res RESULTS_DIR --ref REF.json

Reads (whichever exist): RESULTS_DIR/stage0_equivalence.json, stage0_throughput.json, stage2_decision.json,
stageC_mi300x_*.jsonl (+ *_chunked.jsonl), evals_stage2.jsonl, logs/stage2_*.log.
Writes RESULTS_DIR/summary_mi300x.json and summary_mi300x.md. Reported quantities (plan section 5):
held-out val09/val10 cross-entropy per stage-2 checkpoint and model, the NESTOR - MoE gap per checkpoint (same
step, same set), the training-loss gap in 500-step bins, and stage-C cross-entropy at S with the MoE anchor.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics

TOK = 262144
STEP = re.compile(r"Step (\d+) \| train/loss: ([\d.]+)")


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if os.path.exists(path) else []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--ref", required=True)
    a = ap.parse_args()
    ref = json.load(open(a.ref, encoding="utf-8"))
    out = {"label": "EXPLORATORY - outside the registered study", "sources": {}}
    for name in ("stage0_equivalence.json", "stage0_throughput.json", "stage2_decision.json"):
        p = os.path.join(a.res, name)
        if os.path.exists(p):
            out["sources"][name] = json.load(open(p))
    # stage C
    rows = []
    for p in sorted(glob.glob(os.path.join(a.res, "stageC_mi300x_*.jsonl"))):
        for r in jl(p):
            if r.get("stage") == "extension":
                rows.append({"key": r["key"], "model": r["model"], "S": r["S"], "setting": r["setting"],
                             "steps": r.get("steps"), "r_S": r.get("r_S"), "ce": r["ce"],
                             "chunked": "_chunked" in os.path.basename(p)})
            elif "variant" in r:
                rows.append({"key": r.get("key"), "model": r["experiment"], "S": r["block"], "setting": r.get("setting"),
                             "steps": r.get("steps"), "r_S": r.get("r_S"), "ce": r["ce"], "chunked": True})
    loc = ref["stageC_local"]["moe_b1"]
    sc = []
    for S in (8192, 16384):
        moe = [r["ce"] for r in rows if r["model"] == "moe_100m" and r["S"] == S and r["chunked"]]
        for r in rows:
            if r["S"] == S and r["chunked"]:
                sc.append({**r, "minus_moe_mi300x": (r["ce"] - moe[-1]) if moe else None,
                           "moe_local_chunked": loc[str(S)]["chunked"]})
    out["stageC"] = sc
    # stage 2
    ev = jl(os.path.join(a.res, "evals_stage2.jsonl"))
    tab = {}
    for e in ev:
        tab.setdefault((e["model"], int(e.get("step") or 0), e["set"]), e["ce"])
    steps = sorted({k[1] for k in tab})
    traj = []
    for s in steps:
        row = {"step": s, "tokens_B": round(s * TOK / 1e9, 4)}
        for st in ("val09", "val10"):
            m, n = tab.get(("moe", s, st)), tab.get(("nestor", s, st))
            row[f"moe_{st}"], row[f"nestor_{st}"] = m, n
            row[f"gap_{st}"] = (n - m) if (m is not None and n is not None) else None
        traj.append(row)
    out["stage2_heldout"] = traj
    base = ref["eval_4k_fp32"]
    out["base_0p5B_annealed"] = {"moe_b1_local": base["moe_b1"]["local"], "nestor_local": base["nestor"]["local"],
                                 "gap_val09": base["nestor"]["local"]["val09"] - base["moe_b1"]["local"]["val09"],
                                 "note": "0.5B bases are fully annealed (1,907-step schedule); intermediate stage-2 checkpoints are not"}
    bins = {}
    for model in ("moe", "nestor"):
        logs = sorted(glob.glob(os.path.join(a.res, "logs", f"stage2_{model}_*.log")))
        pts = {}
        for p in logs:
            for s, l in STEP.findall(open(p, encoding="utf-8", errors="replace").read()):
                pts[int(s)] = float(l)
        for s, l in pts.items():
            bins.setdefault(model, {}).setdefault((s - 1) // 500, []).append(l)
    tl = []
    for b in sorted(set(bins.get("moe", {})) & set(bins.get("nestor", {}))):
        m, n = statistics.mean(bins["moe"][b]), statistics.mean(bins["nestor"][b])
        tl.append({"steps": f"{b * 500 + 1}-{(b + 1) * 500}", "moe_train_loss": m, "nestor_train_loss": n, "gap": n - m,
                   "n_points": min(len(bins["moe"][b]), len(bins["nestor"][b]))})
    out["stage2_train_loss_bins"] = tl
    json.dump(out, open(os.path.join(a.res, "summary_mi300x.json"), "w"), indent=1)
    md = ["# MI300X exploratory extension: summary (EXPLORATORY, outside the registered study)", ""]
    if traj:
        md += ["## Stage 2: held-out cross-entropy (fp32, 4,096-token windows)", "",
               "| step | tokens (B) | MoE val09 | NESTOR val09 | gap val09 | MoE val10 | NESTOR val10 | gap val10 |",
               "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        f = lambda x: "" if x is None else f"{x:.4f}"  # noqa: E731
        for r in traj:
            md.append(f"| {r['step']} | {r['tokens_B']} | {f(r['moe_val09'])} | {f(r['nestor_val09'])} | {f(r['gap_val09'])} | "
                      f"{f(r['moe_val10'])} | {f(r['nestor_val10'])} | {f(r['gap_val10'])} |")
    if sc:
        md += ["", "## Stage 1: context extension (first S tokens of 200 held-out documents, chunked-head fp32)", "",
               "| model | S | setting | steps | CE | minus MoE (MI300X) | MoE local |", "|---|---:|---|---:|---:|---:|---:|"]
        for r in sc:
            md.append(f"| {r['model']} | {r['S']} | {r['setting']} | {r['steps']} | {r['ce']:.4f} | "
                      f"{'' if r['minus_moe_mi300x'] is None else format(r['minus_moe_mi300x'], '.4f')} | {r['moe_local_chunked']:.4f} |")
    open(os.path.join(a.res, "summary_mi300x.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
