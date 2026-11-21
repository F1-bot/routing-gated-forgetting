
"""Figures of the MI300X exploratory extension, rebuilt from results/mi300x_extension_data.json.
Usage: python make_figures.py [DATA_JSON] [OUT_DIR]   (needs matplotlib; palette NESTOR #E69F00, reference lines grey).
Defaults: results/mi300x_extension_data.json and figures/rebuilt/ in the extension_5b/ folder. The PNG files in figures/
were drawn from the same values with slightly different styling (panel letters, font sizes, legend placement)."""
import json, sys, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
NES, GREY = "#E69F00", "#808080"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 6, "ytick.labelsize": 6,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
def letter(ax, l): ax.text(-0.16, 1.06, l, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
def trajectory(D, out):
    S2, TG = D["stage2_heldout"], D["stage2_trainloss_gap"]
    toks = [1908, 3816, 7632, 11448, 19080]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7)); ax, ax2 = axes
    for st, ls, mk, mfc in (("val09", "-", "o", NES), ("val10", "--", "s", "white")):
        xs = [S2[f"{st}_{s}"]["tokens_B"] for s in toks]; d = [S2[f"{st}_{s}"]["nestor_minus_moe"] for s in toks]
        ax.errorbar(xs, [x[0] for x in d], yerr=[[x[0] - x[1] for x in d], [x[2] - x[0] for x in d]], color=NES, ls=ls, marker=mk, ms=3.5,
                    lw=1.2, capsize=2, label=st, mfc=mfc)
    ax2.plot([w["mid_tokens_B"] for w in TG], [w["mean_gap"] for w in TG], color=NES, marker="o", ms=3, lw=1.2)
    for a in axes:
        a.axhline(0, color=GREY, lw=0.8, zorder=0); a.set_xlim(-0.1, 5.25); a.set_xlabel("pretraining tokens (B)")
    ax.set_ylabel("held-out CE, NESTOR − MoE (nats)"); ax2.set_ylabel("training loss, NESTOR − MoE (nats)")
    ax.set_title("Held-out gap turns negative by 1B tokens", loc="left"); ax2.set_title("Training loss crosses at the same point", loc="left")
    ax.legend(frameon=False, loc="upper right")
    ax.text(0.38, 0.52, "↓ below 0: NESTOR better", transform=ax.transAxes, color=GREY, fontsize=6)
    letter(ax, "a"); letter(ax2, "b"); fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(out, "fig_stage2_gap.pdf")); fig.savefig(os.path.join(out, "fig_stage2_gap.png"), dpi=300); plt.close(fig)
def budget(D, out):
    fig = plt.figure(figsize=(7.0, 2.75)); gs = fig.add_gridspec(1, 3, width_ratios=[0.9, 1.35, 2.1])
    axa, axb, axc = (fig.add_subplot(gs[0, i]) for i in range(3))
    r0 = D["registered_0p5B_heldout"]; g1 = r0["nestor"]["val09"] - r0["moe_b1"]["val09"]; g2 = r0["nestor"]["val09"] - r0["moe_b2"]["val09"]
    e5 = D["stage2_heldout"]["val09_19080"]["nestor_minus_moe"]
    axa.plot([0, 0], [g1, g2], color=NES, lw=1.0); axa.scatter([0, 0], [g1, g2], s=16, facecolors="white", edgecolors=NES, lw=1.1, zorder=2)
    axa.errorbar([1], [e5[0]], yerr=[[e5[0] - e5[1]], [e5[2] - e5[0]]], fmt="o", ms=4.5, color=NES, capsize=2)
    axa.set_xticks([0, 1], ["0.5B", "5B"]); axa.set_xlim(-0.6, 1.6); axa.set_ylabel("NESTOR − MoE (nats)"); axa.set_title("Pretraining", loc="left")
    axa.text(0.12, g1, "two MoE\nseeds", fontsize=6, color=GREY, va="center")
    xs = {("0p5B", 8192): 0, ("5B", 8192): 1, ("0p5B", 16384): 2.6, ("5B", 16384): 3.6}
    for (bud, S), x in xs.items():
        blk = D["stage1_longctx_from_0p5B"] if bud == "0p5B" else D["stageC5b_longctx_from_5B"]
        for setting, dx, mk in (("equal_tokens", -0.14, "o"), ("equal_flops_new", 0.14, "D")):
            e = blk[f"{S}_{setting}"]; pt, ci = e["nestor_minus_moe_point"], e["nestor_minus_moe"]
            if ci: axb.errorbar([x + dx], [pt], yerr=[[pt - ci[1]], [ci[2] - pt]], fmt="none", ecolor=NES, capsize=1.5, lw=0.9)
            axb.scatter([x + dx], [pt], marker=mk, s=16, facecolors="white" if bud == "0p5B" else NES, edgecolors=NES, lw=1.0, zorder=2)
    axb.set_xticks([0, 1, 2.6, 3.6], ["0.5B", "5B", "0.5B", "5B"]); axb.set_xlim(-0.6, 4.2)
    for xm, lab in ((0.5, "8,192 tokens"), (3.1, "16,384 tokens")):
        axb.text(xm, -0.17, lab, transform=axb.get_xaxis_transform(), ha="center", va="top", fontsize=7)
    axb.set_ylabel("NESTOR − MoE (nats)"); axb.set_title("Context extension", loc="left")
    axb.scatter([], [], marker="o", s=16, facecolors="white", edgecolors=GREY, label="equal tokens")
    axb.scatter([], [], marker="D", s=16, facecolors="white", edgecolors=GREY, label="equal FLOPs")
    axb.legend(frameon=False, loc="center", bbox_to_anchor=(0.5, 0.55), handletextpad=0.2)
    sb = D["stageB_5B"]; p5 = sb["pct_of_moe"]["forgetting"]; p05 = sb["registered_0p5B_extras"]["pct_of_moe"]["forgetting"]
    cats = [("mean", "mean"), ("pg19", "books"), ("owm", "math"), ("algstack", "code"), ("fw2de", "German")]
    for i, (k, lab) in enumerate(cats):
        for bud, dx, src in (("0p5B", -0.16, p05), ("5B", 0.16, p5)):
            pt, lo, hi = src[k]
            axc.errorbar([i + dx], [pt], yerr=[[pt - lo], [hi - pt]], fmt="none", ecolor=NES, capsize=1.5, lw=0.9)
            axc.scatter([i + dx], [pt], s=18 if k == "mean" else 14, facecolors="white" if bud == "0p5B" else NES, edgecolors=NES, lw=1.0, zorder=2)
    axc.set_xticks(range(len(cats)), [c[1] for c in cats]); axc.set_xlim(-0.6, len(cats) - 0.4)
    axc.set_ylabel("NESTOR − MoE forgetting\n(% of MoE)"); axc.set_title("Forgetting after adaptation", loc="left")
    axc.scatter([], [], s=14, facecolors="white", edgecolors=NES, label="0.5B-token bases"); axc.scatter([], [], s=14, facecolors=NES, edgecolors=NES, label="5B-token bases")
    axc.legend(frameon=False, loc="lower right", handletextpad=0.2)
    for a in (axa, axb, axc): a.axhline(0, color=GREY, lw=0.8, zorder=0); a.margins(y=0.08)
    axa.text(0.04, 0.03, "↓ below 0:\nNESTOR better", transform=axa.transAxes, fontsize=6, color=GREY, va="bottom")
    for a, l in zip((axa, axb, axc), "abc"): letter(a, l)
    fig.subplots_adjust(left=0.105, right=0.99, bottom=0.2, top=0.88, wspace=0.6)
    fig.savefig(os.path.join(out, "fig_budget_effects.pdf")); fig.savefig(os.path.join(out, "fig_budget_effects.png"), dpi=300); plt.close(fig)
if __name__ == "__main__":
    import argparse
    ext = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description="Draw the two figures of the extension from its data file.")
    ap.add_argument("data", nargs="?", default=os.path.join(ext, "results", "mi300x_extension_data.json"))
    ap.add_argument("out", nargs="?", default=os.path.join(ext, "figures", "rebuilt"))
    a = ap.parse_args()
    D = json.load(open(a.data, encoding="utf-8")); os.makedirs(a.out, exist_ok=True)
    trajectory(D, a.out); budget(D, a.out)
