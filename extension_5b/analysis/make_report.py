
import json, os
def f4(x): return f"{x:.4f}"
def sd(x): return f"{x:+.4f}"
def ci(c): return f"{c[0]:+.4f} [{c[1]:+.4f}, {c[2]:+.4f}]" if c else "pending"
def pc(c): return f"{c[0]:+.1f}% [{c[1]:+.1f}, {c[2]:+.1f}]"
def pcp(c): return f"{c[0]:.1f}% [{c[1]:.1f}, {c[2]:.1f}]"
def blocks(D, sb5, reg, figs):
    S2 = D["stage2_heldout"]; L1 = D["stage1_longctx_from_0p5B"]; L5 = D["stageC5b_longctx_from_5B"]
    r0 = D["registered_0p5B_heldout"]; g1 = r0["nestor"]["val09"] - r0["moe_b1"]["val09"]; g2 = r0["nestor"]["val09"] - r0["moe_b2"]["val09"]
    p5 = sb5["pct_of_moe"]["forgetting"]; p05 = sb5["registered_0p5B_extras"]["pct_of_moe"]["forgetting"]
    c5 = L5["8192_equal_tokens"]["nestor_minus_moe"] is not None
    B = []
    B.append(("h1", "NESTOR versus MoE at the full 5B-token budget: exploratory extension on an AMD MI300X"))
    B.append(("p", "Status: exploratory work outside the pre-registered study, done after registration. One training run per model and condition. "
                   "All 95% intervals are paired window-bootstrap intervals (4,000 resamples, seed 20261114) and cover evaluation-window sampling only, not run-to-run variation."))
    B.append(("h2", "Summary"))
    B.append(("bullets", [
        f"With the authors' full 5B-token budget, NESTOR ends pretraining below MoE on held-out DCLM: val09 {ci(S2['val09_19080']['nestor_minus_moe'])} nats, val10 {ci(S2['val10_19080']['nestor_minus_moe'])}. "
        f"At 10% of the budget (the registered 0.5B runs) it was {g2:+.3f} to {g1:+.3f} above. On the 5B schedule the held-out gap changes sign between 0.5B and 1B tokens.",
        f"Context extension, which NESTOR could not run on the 16 GB GPU, ran on the MI300X. From the 0.5B bases NESTOR is {L1['8192_equal_tokens']['nestor_minus_moe_point']:+.3f} (8,192) and {L1['16384_equal_tokens']['nestor_minus_moe_point']:+.3f} (16,384) nats worse than MoE; "
        f"from the 5B bases it is {L5['8192_equal_tokens']['nestor_minus_moe_point']:+.3f} and {L5['16384_equal_tokens']['nestor_minus_moe_point']:+.3f} (better).",
        f"Forgetting does not follow the pretraining reversal: after the registered 96-step domain adaptations NESTOR forgets {pcp(p5['mean'])} more than MoE with 5B bases "
        f"({pcp(p05['mean'])} with 0.5B bases; the preprint reports 2.7% less), and more on every domain.",
        "Both architectures forget more and gain less when adapted from the longer-trained bases.",
        "Cost: 36.74 billed MI300X hours (about $73 at $1.99/h) plus 6.45 h on the local RTX 4080 SUPER."]))
    B.append(("h2", "1 Setup"))
    B.append(("bullets", [
        "Hardware: AMD Instinct MI300X VF (gfx942, 192 GB), PyTorch 2.15.0+rocm10.2.0; the project code bundle with platform flags from a probe (the varlen attention paths are not usable on this build, so NESTOR ran without them).",
        "Equivalence (stage 0): the registered 0.5B bases reproduce their recorded held-out CE (largest difference 7.7e-7 nats); short training-path checks agree within 0.0025 nats. All 19 measured rows passed; the formal verdict was FLAG only because six optional rows (dense, MoE base 3, NESTOR with H100 flags) were not run.",
        "Throughput (5B recipe, median s/step): MoE 1.802, NESTOR 3.167 (micro-batch 16). Sharing the GPU slows MoE x1.57 and NESTOR x2.22, so the pre-specified rule chose 5B tokens, run sequentially (projected 28.15 h).",
        "Pretraining: the authors' 100M recipe, 19,080 steps x 262,144 tokens (5.0B), warm-up 1,526, cosine schedule, Muon 0.01 / AdamW 3e-4, weight decay 0.1, seed 42, the same batch sequence for both models (DCLM global shard 01, 1,221,120 of 1,277,733 distinct 4,096-token windows). Weights were exported at 0.5, 1, 2, 3 and 5B tokens.",
        "Held-out evaluation: fp32 cross-entropy on 4,096-token windows, val09 first 10,004,085 tokens (2,443 windows) and val10 first 5,004,090 tokens (1,222 windows), as in the registered study.",
        "Context extension: the registered stage-C recipe (48 steps x 1,048,576 tokens at S = 8,192 and 16,384; NESTOR also at equal FLOPs, 52 and 54 steps), evaluated on the first S tokens of 200 held-out documents of length >= S; MoE as anchor; from the 0.5B and from the 5B bases.",
        "Forgetting: the registered stage-B recipe (96 steps x 262,144 tokens on books/PG-19, math/OpenWebMath, code/AlgebraicStack, German/FineWeb-2; Muon 0.0025 / AdamW 7.5e-5; routers frozen); forgetting = DCLM val09 CE after minus before, gain = target CE before minus after, 500 paired windows; run on the same RTX 4080 SUPER as the registered stage B."]))
    B.append(("h2", "2 Pretraining to 5B tokens"))
    rows = []
    for step in (1908, 3816, 7632, 11448, 19080):
        a, b = S2[f"val09_{step}"], S2[f"val10_{step}"]
        rows.append([f"{a['tokens_B']:.1f}", f4(a['moe']), f4(a['nestor']), ci(a['nestor_minus_moe']), ci(b['nestor_minus_moe'])])
    B.append(("table", ["tokens (B)", "MoE val09", "NESTOR val09", "NESTOR - MoE, val09", "NESTOR - MoE, val10"], rows))
    B.append(("p", f"Milestones before 5B are points on one 5B cosine schedule, not separately decayed runs. Final training loss: MoE {D['stage2_final_train_loss']['moe']:.4f}, NESTOR {D['stage2_final_train_loss']['nestor']:.4f}. "
                   f"Registered fully decayed 0.5B runs (val09): NESTOR {r0['nestor']['val09']:.4f}, MoE base 1 {r0['moe_b1']['val09']:.4f}, MoE base 2 {r0['moe_b2']['val09']:.4f}."))
    B.append(("fig", figs["trajectory"], "Figure 1. NESTOR minus MoE during 5B-token pretraining: (a) held-out cross-entropy at the exported milestones with 95% window-bootstrap intervals (smaller than the markers; n = 2,443 val09 and 1,222 val10 windows); (b) training loss, means over 1,000-step windows (100 logged steps each, identical batches for both models). One run per model."))
    B.append(("h2", "3 Context extension"))
    rows = []
    for S in (8192, 16384):
        for setting, lab in (("equal_tokens", "equal tokens"), ("equal_flops_new", "equal FLOPs")):
            a, b = L1[f"{S}_{setting}"], L5[f"{S}_{setting}"]
            rows.append([f"{S:,}", lab, f4(a['nestor']), ci(a['nestor_minus_moe']), f4(b['nestor']),
                         ci(b['nestor_minus_moe']) if b['nestor_minus_moe'] else sd(b['nestor_minus_moe_point']) + " (CI pending)"])
    B.append(("table", ["S", "NESTOR run", "NESTOR CE, 0.5B bases", "NESTOR - MoE, 0.5B bases", "NESTOR CE, 5B bases", "NESTOR - MoE, 5B bases"], rows))
    B.append(("p", f"MoE anchor (equal tokens): 0.5B bases {f4(L1['8192_equal_tokens']['moe'])} at 8,192 and {f4(L1['16384_equal_tokens']['moe'])} at 16,384 (the local RTX 4080 SUPER values 4.6348 and 4.6260 are reproduced within 2e-5); "
                   f"5B bases {f4(L5['8192_equal_tokens']['moe'])} and {f4(L5['16384_equal_tokens']['moe'])}. The 8,192 and 16,384 evaluation sets contain different documents, so compare models within one S, not across S."))
    B.append(("h2", "4 Forgetting after domain adaptation"))
    names = [("pg19", "books"), ("owm", "math"), ("algstack", "code"), ("fw2de", "German")]
    rows = []
    for k, lab in names:
        rows.append([lab, f4(reg['per_model']['moe_100m']['forgetting'][k][0]), f4(reg['per_model']['nestor_100m']['forgetting'][k][0]), pc(p05[k]),
                     f4(sb5['per_model']['moe_100m']['forgetting'][k][0]), f4(sb5['per_model']['nestor_100m']['forgetting'][k][0]), pc(p5[k])])
    rows.append(["mean", f4(reg['per_model']['moe_100m']['mean_forgetting'][0]), f4(reg['per_model']['nestor_100m']['mean_forgetting'][0]), pc(p05['mean']),
                 f4(sb5['per_model']['moe_100m']['mean_forgetting'][0]), f4(sb5['per_model']['nestor_100m']['mean_forgetting'][0]), pc(p5['mean'])])
    B.append(("table", ["domain", "MoE, 0.5B", "NESTOR, 0.5B", "NESTOR vs MoE, 0.5B", "MoE, 5B", "NESTOR, 5B", "NESTOR vs MoE, 5B"], rows))
    gd = sb5["gain_differences_vs_moe"]["nestor_100m"]
    B.append(("p", f"Forgetting is the rise of DCLM val09 cross-entropy (nats) after adaptation. Mean gain on the target domain: MoE {sb5['per_model']['moe_100m']['mean_gain'][0]:.3f}, NESTOR {sb5['per_model']['nestor_100m']['mean_gain'][0]:.3f} with 5B bases "
                   f"(0.5B: {reg['per_model']['moe_100m']['mean_gain'][0]:.3f} and {reg['per_model']['nestor_100m']['mean_gain'][0]:.3f}). The NESTOR-MoE gain difference at 5B is small and depends on the evaluation set (+1.2% on the window halves, -0.2% on the first-2M-token evaluations)."))
    B.append(("h2", "5 What the full budget changes"))
    B.append(("fig", figs["budget"], "Figure 2. NESTOR minus MoE with 0.5B-token bases (open) and 5B-token bases (filled): (a) held-out val09 cross-entropy at the end of pretraining (0.5B: two MoE seeds); (b) context extension at 8,192 and 16,384 tokens, equal tokens (circles) and equal FLOPs (diamonds); (c) extra forgetting of NESTOR as % of MoE. Bars: 95% window-bootstrap intervals; one run per cell."
                   + ("" if c5 else " 5B-base intervals in (b) pending.")))
    B.append(("h2", "6 Compute and cost"))
    B.append(("table", ["work", "hardware", "wall time"], [
        ["stage 0: setup checks, equivalence, throughput", "MI300X", "1.9 h (incl. 0.6 h idle from a script bug)"],
        ["context extension from 0.5B bases", "MI300X", "1.95 h"],
        ["pretraining MoE, 5B tokens", "MI300X", "9.75 h"],
        ["pretraining NESTOR, 5B tokens", "MI300X", "17.20 h"],
        ["final held-out evaluation", "MI300X", "0.73 h"],
        ["per-window evaluations, context extension from 5B bases", "MI300X", "2.82 h"],
        ["forgetting test from 5B bases", "RTX 4080 SUPER", "6.45 h"],
        ["billed MI300X time until the end of the GPU work", "", "36.74 h (about $73)"]]))
    B.append(("h2", "7 Caveats and deviations"))
    B.append(("bullets", [
        "One run per model and condition. The intervals cover evaluation windows only; for scale, two MoE seeds at 0.5B differ by 0.0065 nats on val09.",
        "Only the 5B end point is a fully decayed run; earlier milestones sit on the 5B schedule.",
        "100M-parameter models only; the preprint's Table 6 uses 500M-scale models adapted at 32k context.",
        "Operational deviations: a GPU-monitor deadlock idled the GPU for 36 min; the first concurrent-throughput measurement did not overlap and was replaced by a proper one before the decision; one local post-processing step was blocked by a safety check of the software that runs the analysis steps and not rerun (it concerns a copy of a per-window file and per-run log statistics); the initialisation line was checked directly for 2 of the 6 context-extension runs from 5B bases, and all six CE values (3.37-3.41 versus 4.6-4.8 from 0.5B bases) confirm the 5B start.",
        "The forgetting test ran with computation-neutral environment differences from the registered stage B (interpreter paths, fresh compile caches, compiler language); all recipe settings were identical and the registered files were left unchanged."]))
    return B
def to_markdown(B, marker):
    out = []
    for b in B:
        if b[0] == "h1": out.append(f"# {b[1]}\n")
        elif b[0] == "h2": out.append(f"## {b[1]}\n")
        elif b[0] == "p": out.append(b[1] + "\n")
        elif b[0] == "bullets": out.append("\n".join(f"- {x}" for x in b[1]) + "\n")
        elif b[0] == "table":
            out.append("| " + " | ".join(b[1]) + " |\n|" + "---|" * len(b[1]) + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in b[2]) + "\n")
        elif b[0] == "fig":
            out.append(f"![{b[2].split('.')[0]}]({marker(b[1]['vid'])})\n\n*{b[2]}*\n")
    return "\n".join(out)
def to_pdf(B, path):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, ListFlowable, ListItem
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9, leading=11.5)
    small = ParagraphStyle("s", parent=body, fontSize=7.5, leading=9.5)
    cap = ParagraphStyle("c", parent=body, fontSize=8, leading=10, textColor=colors.HexColor("#333333"))
    esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    story = []
    W = A4[0] - 30 * mm
    for b in B:
        if b[0] == "h1": story += [Paragraph(esc(b[1]), ss["Title"]), Spacer(1, 4)]
        elif b[0] == "h2": story += [Spacer(1, 6), Paragraph(esc(b[1]), ss["Heading2"])]
        elif b[0] == "p": story += [Paragraph(esc(b[1]), body), Spacer(1, 4)]
        elif b[0] == "bullets":
            story.append(ListFlowable([ListItem(Paragraph(esc(x), body), leftIndent=10) for x in b[1]], bulletType="bullet", start="•", leftIndent=10))
        elif b[0] == "table":
            data = [[Paragraph(f"<b>{esc(h)}</b>", small) for h in b[1]]] + [[Paragraph(esc(c), small) for c in r] for r in b[2]]
            t = Table(data, colWidths=[W / len(b[1])] * len(b[1]), repeatRows=1)
            t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.6, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.4, colors.black),
                                   ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.black), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            story += [t, Spacer(1, 6)]
        elif b[0] == "fig":
            im = Image(b[1]["png"]); r = im.imageHeight / im.imageWidth; im.drawWidth = W; im.drawHeight = W * r
            story += [im, Paragraph(esc(b[2]), cap), Spacer(1, 6)]
    SimpleDocTemplate(path, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=14 * mm, bottomMargin=14 * mm,
                      title="NESTOR vs MoE at the full 5B-token budget (exploratory)").build(story)


import re
def preprint_values(fulltext):
    t8 = re.search(r"100M Dense transformer ([\d.]+) ([\d.]+) ([\d.]+) [\d.]+ [\d.]+ MoE transformer ([\d.]+) ([\d.]+) ([\d.]+) [\d.]+ [\d.]+ NESTOR, equal tokens ([\d.]+) ([\d.]+) ([\d.]+)", fulltext.replace("\n", " "))
    return {"moe": [float(t8.group(i)) for i in (4, 5, 6)], "nestor": [float(t8.group(i)) for i in (7, 8, 9)]}
def pre_blocks(D, sb5, pp):
    S2, L5 = D["stage2_heldout"], D["stageC5b_longctx_from_5B"]
    g = [pp["nestor"][i] - pp["moe"][i] for i in range(3)]
    dm = abs(S2["val09_19080"]["moe"] - pp["moe"][0]); dn = abs(S2["val09_19080"]["nestor"] - pp["nestor"][0])
    rows = [["held-out loss at 4k, MoE", f"{pp['moe'][0]:.3f}", f4(S2['val09_19080']['moe'])],
            ["held-out loss at 4k, NESTOR", f"{pp['nestor'][0]:.3f}", f4(S2['val09_19080']['nestor'])],
            ["NESTOR - MoE at 4k", f"{g[0]:+.3f}", ci(S2['val09_19080']['nestor_minus_moe'])],
            ["NESTOR - MoE after extension to 8,192 (equal tokens)", f"{g[1]:+.3f}", ci(L5['8192_equal_tokens']['nestor_minus_moe'])],
            ["NESTOR - MoE after extension to 16,384 (equal tokens)", f"{g[2]:+.3f}", ci(L5['16384_equal_tokens']['nestor_minus_moe'])],
            ["NESTOR - MoE forgetting, % of MoE", "-2.7% (500M, 32k, 0.5B adaptation tokens)", pcp(sb5['pct_of_moe']['forgetting']['mean']) + " (100M, 4k, 25M adaptation tokens)"]]
    return [("h2", "6 Comparison with the preprint at the 100M scale"),
            ("table", ["quantity", "preprint (Table 8 / Table 6; differences of its rounded table values)", "this extension (5B-token bases)"], rows),
            ("p", "The preprint's 100M models were trained on 5B tokens; its Table 8 gives held-out losses before (4k) and after context extension. "
                  f"Our held-out set (val09) and long-context evaluation (first S tokens of 200 documents) differ from the preprint's, so the agreement of absolute losses (to within {max(dm, dn):.4f} nats of its three-decimal values) and of the 4k gap is agreement, not identity. "
                  "The preprint's text gives NESTOR minus MoE of -0.028 to -0.030 nats at equal tokens for its 100M models; the differences in the table come from its rounded values. "
                  "The forgetting comparison crosses scale, context length and adaptation length, so it bounds the preprint's claim at our scale rather than refuting its 500M result.")]
def assemble(D, sb5, reg, figs, fulltext, ss=None):
    pp = preprint_values(fulltext); S2 = D["stage2_heldout"]
    Bk = blocks(D, sb5, reg, figs)
    k = next(i for i, b in enumerate(Bk) if b[0] == "h2" and b[1].startswith("6 "))
    Bk = Bk[:k] + pre_blocks(D, sb5, pp) + Bk[k:]
    ren = {"6 Compute and cost": "7 Compute and cost", "7 Caveats and deviations": "8 Caveats and deviations"}
    Bk = [(b[0], ren.get(b[1], b[1])) + tuple(b[2:]) if b[0] == "h2" else b for b in Bk]
    s = next(i for i, b in enumerate(Bk) if b[0] == "bullets"); bl = list(Bk[s][1])
    dm = abs(S2["val09_19080"]["moe"] - pp["moe"][0]); dn = abs(S2["val09_19080"]["nestor"] - pp["nestor"][0])
    bl.insert(1, f"At 5B tokens the held-out losses differ from the preprint's three-decimal 100M values by {dm:.4f} nats (MoE {S2['val09_19080']['moe']:.4f} vs {pp['moe'][0]:.3f}) and {dn:.4f} nats (NESTOR {S2['val09_19080']['nestor']:.4f} vs {pp['nestor'][0]:.3f}), and the gap matches ({S2['val09_19080']['nestor_minus_moe'][0]:+.4f} vs {pp['nestor'][0] - pp['moe'][0]:+.3f}).")
    Bk[s] = ("bullets", bl)
    if ss:
        c = next(i for i, b in enumerate(Bk) if b[0] == "h2" and b[1].startswith("8 Caveats")) + 1
        cb = list(Bk[c][1]); assert cb[0].startswith("One run per model")
        cb[0] = cb[0] + (f" After the same full adaptation (data seed 101, registered runs from the 0.5B-token bases) the two MoE seeds differ by {abs(ss['mean_pct']):.1f}% in four-corpus mean forgetting "
                         f"and by {ss['min_pct']:+.1f}% to {ss['max_pct']:+.1f}% on single corpora, so single-corpus differences of several percent can arise between two seeds of one architecture.")
        Bk[c] = ("bullets", cb)
    return Bk


if __name__ == "__main__":
    # Standalone entry point for the published repository: the inputs of the original run, read from their published
    # copies (defaults: the extension_5b/ files and, for the registered stage B and the between-seed comparison, results/
    # at the repository root). The plain text of the preprint (arXiv:2610.31818) is not distributed; preprint_values()
    # reads the 100M rows of its Table 8 from it.
    import argparse
    ext = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    repo = os.path.dirname(ext)
    ap = argparse.ArgumentParser(description="Write the report of the exploratory 5B-token extension (Markdown, optionally PDF).")
    ap.add_argument("--data", default=os.path.join(ext, "results", "mi300x_extension_data.json"))
    ap.add_argument("--stageb5b", default=os.path.join(ext, "results", "stageB5b", "stageB5b_window_ci.json"))
    ap.add_argument("--stageb", default=os.path.join(repo, "results", "stageB_window_ci.json"), help="registered stage-B window record (0.5B-token bases)")
    ap.add_argument("--analysis", default=os.path.join(repo, "results", "analysis", "analysis_confirm.json"), help="full analysis; its C3 runs give the between-seed comparison")
    ap.add_argument("--fulltext", default=os.path.join(repo, "paper", "fulltext.txt"), help="plain text of the preprint (not distributed)")
    ap.add_argument("--figures", default=os.path.join(ext, "figures"))
    ap.add_argument("--out", default=os.path.join(ext, "report"))
    ap.add_argument("--pdf", action="store_true", help="also write the PDF (needs reportlab)")
    a = ap.parse_args()
    D = json.load(open(a.data, encoding="utf-8"))
    sb5 = json.load(open(a.stageb5b, encoding="utf-8"))
    reg = json.load(open(a.stageb, encoding="utf-8"))
    ft = open(a.fulltext, encoding="utf-8", errors="replace").read()
    # between-seed scale: the two MoE bases after the same registered adaptation (data seed 101), four corpora
    A = json.load(open(a.analysis, encoding="utf-8"))
    F = {(r["base"], r["domain"], r["seed"]): r["F"] for r in A["blocks"]["C3"]["per_run"]}
    doms = ["books", "code", "german", "math"]
    b1 = {d: F[("moe_b1", d, 101)] for d in doms}
    b2 = {d: F[("moe_b2", d, 101)] for d in doms}
    m1, m2 = sum(b1.values()) / 4, sum(b2.values()) / 4
    pcts = [100 * (b2[d] / b1[d] - 1) for d in doms]
    ss = {"mean_pct": 100 * (m2 / m1 - 1), "min_pct": min(pcts), "max_pct": max(pcts)}
    # to_markdown() links each figure as marker(fig["vid"]); here the link is the path of the PNG relative to --out
    figs = {}
    for key, name in (("trajectory", "fig_stage2_gap.png"), ("budget", "fig_budget_effects.png")):
        png = os.path.join(a.figures, name)
        figs[key] = {"png": png, "vid": os.path.relpath(png, a.out).replace(os.sep, "/")}
    Bk = assemble(D, sb5, reg, figs, ft, ss)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "MI300X_extension_report.md"), "w", encoding="utf-8") as f:
        f.write(to_markdown(Bk, lambda link: link))
    if a.pdf:
        to_pdf(Bk, os.path.join(a.out, "MI300X_extension_report.pdf"))
