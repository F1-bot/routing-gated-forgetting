"""Comparison table: stage B (domain adaptation) with the 0.5B-token bases (registered) vs the 5B-token MI300X bases.
Inputs: --ci5 (stageB5b_window_ci.json), --ci05 (registered stageB_window_ci.json), --res5 (5B results JSONL from
run_continual.py), --res05 (registered results/continual.jsonl). Outputs: --csv (long format) and --md (tables).
Window-based values (500 even windows of 4096 tokens; target = evaluation half of each test bin) carry window-bootstrap
95% CIs; full-evaluation values (run_continual.py: first 2,000,000 tokens of each test bin and of DCLM val09) are points."""
import argparse, csv, json, os, sys

COR = ["pg19", "owm", "algstack", "fw2de"]
NAMES = {"pg19": "Books (PG-19)", "owm": "Math (OpenWebMath)", "algstack": "Code (AlgebraicStack)", "fw2de": "German (FineWeb2)", "mean": "Mean (equal weight)"}
MOD = {"moe_100m": "MoE", "nestor_100m": "NESTOR"}

def jl(p):
    R = {}
    for l in open(p, encoding="utf-8"):
        if l.strip():
            r = json.loads(l); R[r["key"]] = r
    return R

def full_table(R, exp):
    out = {}
    for c in COR:
        bt, bd = R[f"B|{exp}|before|{c}"]["ce"], R[f"B|{exp}|before|dclm"]["ce"]
        at, ad = R[f"B|{exp}|after|{c}|target"]["ce"], R[f"B|{exp}|after|{c}|dclm"]["ce"]
        out[c] = {"target_before": bt, "target_after": at, "dclm_before": bd, "dclm_after": ad, "gain": bt - at, "forgetting": ad - bd}
    out["mean"] = {k: sum(out[c][k] for c in COR) / 4 for k in ("gain", "forgetting")}
    out["mean"]["dclm_before"] = R[f"B|{exp}|before|dclm"]["ce"]
    return out

def f(v, nd=4):
    return "" if v is None else f"{v:+.{nd}f}" if nd < 0 else f"{v:.{nd}f}"

def fci(x, nd=4, pct=False):
    if x is None: return "n/a"
    if pct: return f"{x[0]:+.1f}% [{x[1]:+.1f}, {x[2]:+.1f}]"
    return f"{x[0]:.{nd}f} [{x[1]:.{nd}f}, {x[2]:.{nd}f}]"

def fcis(x, nd=4):
    return f"{x[0]:+.{nd}f} [{x[1]:+.{nd}f}, {x[2]:+.{nd}f}]"

def main():
    ap = argparse.ArgumentParser()
    for k in ("ci5", "ci05", "res5", "res05", "csv", "md"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    for p in (a.csv, a.md):
        if os.path.exists(p): sys.exit(f"refusing to overwrite {p}")
    C5, C05 = json.load(open(a.ci5, encoding="utf-8")), json.load(open(a.ci05, encoding="utf-8"))
    X05 = C5["registered_0p5B_extras"]
    R5, R05 = jl(a.res5), jl(a.res05)
    rows = []
    def add(measure, quantity, model, corpus, budget, val, src, ci=None):
        rows.append({"measure": measure, "quantity": quantity, "model": model, "corpus": corpus, "base_tokens": budget,
                     "value": val, "ci95_lo": ci[0] if ci else "", "ci95_hi": ci[1] if ci else "", "source": src})
    src = {"5B": os.path.basename(a.ci5), "0.5B": os.path.basename(a.ci05)}
    for budget, Cx in (("0.5B", C05), ("5B", C5)):
        for exp in MOD:
            pm = Cx["per_model"][exp]
            for q in ("forgetting", "gain"):
                for c in COR:
                    v = pm[q][c]; add("window500", q, MOD[exp], c, budget, v[0], src[budget], v[1:])
                v = pm[f"mean_{q}"]; add("window500", q, MOD[exp], "mean", budget, v[0], src[budget], v[1:])
        dv = Cx["differences_vs_moe"]["nestor_100m"]
        for c in COR:
            v = dv["forgetting"][c]; add("window500", "forgetting_diff_nestor_minus_moe", "NESTOR-MoE", c, budget, v[0], src[budget], v[1:])
        v = dv["mean_forgetting"]; add("window500", "forgetting_diff_nestor_minus_moe", "NESTOR-MoE", "mean", budget, v[0], src[budget], v[1:])
        gd = (C5["gain_differences_vs_moe"] if budget == "5B" else X05["gain_differences_vs_moe"])["nestor_100m"]
        gsrc = src["5B"] if budget == "5B" else src["5B"] + " (registered_0p5B_extras, recomputed from registered windows)"
        for c in COR + ["mean"]:
            v = gd[c]; add("window500", "gain_diff_nestor_minus_moe", "NESTOR-MoE", c, budget, v[0], gsrc, v[1:])
        pc = C5["pct_of_moe"] if budget == "5B" else X05["pct_of_moe"]
        for q in ("forgetting", "gain"):
            for c in COR + ["mean"]:
                v = pc[q][c]; add("window500", f"{q}_diff_pct_of_moe", "NESTOR-MoE", c, budget, v[0], gsrc, v[1:])
    cb = C5["cross_budget_vs_0p5B"]
    for exp in MOD:
        for q in ("forgetting", "gain"):
            for c in COR:
                v = cb["per_model"][exp][q][c]; add("window500", f"{q}_change_5B_minus_0p5B", MOD[exp], c, "5B-0.5B", v[0], src["5B"], v[1:])
            v = cb["per_model"][exp][f"mean_{q}"]; add("window500", f"{q}_change_5B_minus_0p5B", MOD[exp], "mean", "5B-0.5B", v[0], src["5B"], v[1:])
    for c in COR:
        v = cb["nestor_minus_moe"]["forgetting"][c]; add("window500", "forgetting_diff_change_5B_minus_0p5B", "NESTOR-MoE", c, "5B-0.5B", v[0], src["5B"], v[1:])
    for k, q in (("mean_forgetting", "forgetting_diff_change_5B_minus_0p5B"), ("mean_gain", "gain_diff_change_5B_minus_0p5B"),
                 ("mean_forgetting_pct_points", "forgetting_diff_pct_change_5B_minus_0p5B_points")):
        v = cb["nestor_minus_moe"][k]; add("window500", q, "NESTOR-MoE", "mean", "5B-0.5B", v[0], src["5B"], v[1:])
    F = {}
    for budget, Rx, s_ in (("0.5B", R05, os.path.basename(a.res05)), ("5B", R5, os.path.basename(a.res5))):
        for exp in MOD:
            t = full_table(Rx, exp); F[(budget, exp)] = t
            for c in COR + ["mean"]:
                for q in ("forgetting", "gain"):
                    add("full2M", q, MOD[exp], c, budget, t[c][q], s_)
                if c != "mean":
                    for q in ("target_before", "target_after", "dclm_before", "dclm_after"):
                        add("full2M", "ce_" + q, MOD[exp], c, budget, t[c][q], s_)
        for c in COR + ["mean"]:
            for q in ("forgetting", "gain"):
                d = F[(budget, "nestor_100m")][c][q] - F[(budget, "moe_100m")][c][q]
                add("full2M", f"{q}_diff_nestor_minus_moe", "NESTOR-MoE", c, budget, d, s_)
                add("full2M", f"{q}_diff_pct_of_moe", "NESTOR-MoE", c, budget, 100 * d / F[(budget, "moe_100m")][c][q], s_)
    with open(a.csv, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # ---------------------------------------------------------------- markdown
    L = []
    L.append("# Stage B (domain adaptation) with 5B-token bases vs the registered 0.5B-token bases")
    L.append("")
    L.append("Exploratory, outside the registered study. Same recipe as the registered stage B (96 steps x 262,144 tokens, warm-up 10, Muon 0.0025 / AdamW 7.5e-5, routers frozen, MoE micro 2 without and NESTOR micro 4 with activation checkpointing, block 4096); only the base checkpoints differ (0.5B-token local/H100 bases vs MI300X 5B-token final exports). Single runs per cell. Window-based values: 500 even windows of 4096 tokens (DCLM val09; evaluation half of each target test bin), token-weighted CE, 95% percentile CIs from 4000 window-bootstrap resamples (seed 20261114), paired across models and across the two budgets (identical windows and resamples); the CIs cover window sampling only, not run-to-run variation.")
    L.append("")
    for q, title in (("forgetting", "Forgetting = DCLM CE after - before (lower = less forgetting)"), ("gain", "Gain = target CE before - after (higher = more adaptation)")):
        L.append(f"## {title}")
        L.append("")
        L.append("| Domain | MoE 0.5B | MoE 5B | NESTOR 0.5B | NESTOR 5B | NESTOR-MoE 0.5B | NESTOR-MoE 5B | NESTOR-MoE % of MoE 0.5B | NESTOR-MoE % of MoE 5B |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for c in COR + ["mean"]:
            cells = []
            for exp in MOD:
                for Cx in (C05, C5):
                    pm = Cx["per_model"][exp]
                    cells.append(fci(pm[f"mean_{q}"] if c == "mean" else pm[q][c]))
            cells = [cells[0], cells[1], cells[2], cells[3]]
            if q == "forgetting":
                d05 = C05["differences_vs_moe"]["nestor_100m"]["mean_forgetting" if c == "mean" else "forgetting"]
                d05 = d05 if c == "mean" else d05[c]
                d5 = C5["differences_vs_moe"]["nestor_100m"]["mean_forgetting" if c == "mean" else "forgetting"]
                d5 = d5 if c == "mean" else d5[c]
            else:
                d05 = X05["gain_differences_vs_moe"]["nestor_100m"][c]; d5 = C5["gain_differences_vs_moe"]["nestor_100m"][c]
            p05 = X05["pct_of_moe"][q][c]; p5 = C5["pct_of_moe"][q][c]
            L.append(f"| {NAMES[c]} | " + " | ".join(cells + [fcis(d05), fcis(d5), fci(p05, pct=True), fci(p5, pct=True)]) + " |")
        L.append("")
    L.append("## Change from the 0.5B to the 5B bases (5B minus 0.5B, same windows and resamples)")
    L.append("")
    L.append("| Quantity | MoE | NESTOR | NESTOR-MoE |")
    L.append("|---|---|---|---|")
    L.append(f"| Mean forgetting | {fcis(cb['per_model']['moe_100m']['mean_forgetting'])} | {fcis(cb['per_model']['nestor_100m']['mean_forgetting'])} | {fcis(cb['nestor_minus_moe']['mean_forgetting'])} |")
    L.append(f"| Mean gain | {fcis(cb['per_model']['moe_100m']['mean_gain'])} | {fcis(cb['per_model']['nestor_100m']['mean_gain'])} | {fcis(cb['nestor_minus_moe']['mean_gain'])} |")
    v = cb['nestor_minus_moe']['mean_forgetting_pct_points']
    L.append(f"| NESTOR-MoE forgetting, % of MoE (percentage points) | | | {v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}] |")
    for c in COR:
        L.append(f"| Forgetting, {NAMES[c]} | {fcis(cb['per_model']['moe_100m']['forgetting'][c])} | {fcis(cb['per_model']['nestor_100m']['forgetting'][c])} | {fcis(cb['nestor_minus_moe']['forgetting'][c])} |")
    L.append("")
    L.append("## Full evaluations of run_continual.py (first 2,000,000 tokens of each test bin and of DCLM val09; points, no CIs)")
    L.append("")
    L.append("| Model | Base | DCLM CE before | " + " | ".join(f"{NAMES[c].split(' ')[0]} forgetting / gain" for c in COR) + " | Mean forgetting | Mean gain |")
    L.append("|---|---|---|" + "---|" * (len(COR) + 2))
    for exp in MOD:
        for budget in ("0.5B", "5B"):
            t = F[(budget, exp)]
            L.append(f"| {MOD[exp]} | {budget} | {t['mean']['dclm_before']:.4f} | " + " | ".join(f"{t[c]['forgetting']:.4f} / {t[c]['gain']:.4f}" for c in COR) + f" | {t['mean']['forgetting']:.4f} | {t['mean']['gain']:.4f} |")
    for budget in ("0.5B", "5B"):
        dF = F[(budget, 'nestor_100m')]['mean']['forgetting'] - F[(budget, 'moe_100m')]['mean']['forgetting']
        dG = F[(budget, 'nestor_100m')]['mean']['gain'] - F[(budget, 'moe_100m')]['mean']['gain']
        L.append(f"| NESTOR-MoE | {budget} | | | | | | {dF:+.4f} ({100*dF/F[(budget,'moe_100m')]['mean']['forgetting']:+.1f}% of MoE) | {dG:+.4f} ({100*dG/F[(budget,'moe_100m')]['mean']['gain']:+.1f}% of MoE) |")
    L.append("")
    pt = C5["paper_table6_5B"]
    L.append(f"Preprint Table 6 (500M-scale NESTOR and MoE, 0.5B adaptation tokens at 32k context; points): mean forgetting NESTOR {pt['mean_forgetting']['nestor']}, MoE {pt['mean_forgetting']['moe']} ({100*(pt['mean_forgetting']['nestor']-pt['mean_forgetting']['moe'])/pt['mean_forgetting']['moe']:+.1f}% of MoE); mean gain NESTOR {pt['mean_gain']['nestor']}, MoE {pt['mean_gain']['moe']}. Scale, adaptation length and context differ from both rows above.")
    L.append("")
    L.append(f"Sources: {os.path.basename(a.ci05)} (registered, 0.5B bases), {os.path.basename(a.ci5)} (5B bases), {os.path.basename(a.res05)} (registered B| records), {os.path.basename(a.res5)} (5B B| records).")
    with open(a.md, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"written {a.csv} ({len(rows)} rows) and {a.md}")

if __name__ == "__main__":
    main()
