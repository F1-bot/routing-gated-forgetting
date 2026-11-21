"""Figures of the exploratory extension to the 5B-token budget (paper v1.7.0; outside the registered study).

fig_exp5b_traj   (a) held-out cross-entropy of NESTOR minus MoE at the checkpoints of the 5B-token schedule, on val09 (filled,
                 with 95% window-bootstrap intervals) and val10 (open), with the registered 0.5B-token runs against MoE bases 1
                 and 2 (diamonds) and the difference that the preprint reports at 5B tokens (triangle); (b) the training-loss
                 difference of the pair, means over windows of 1,000 steps.
fig_exp5b_budget NESTOR minus MoE from the registered 0.5B-token bases (open) and the 5B-token bases (filled): (a) held-out
                 cross-entropy at the end of pretraining, (b) after context extension at equal tokens (circles) and equal FLOPs
                 (diamonds), (c) forgetting after stage B in % of MoE, mean and per corpus. Intervals are drawn where the data
                 file holds them (data file v2: every row).
Inputs: data/mi300x_extension_data.json; data/reproduction_stageA.json and data/stageB_window_ci.json (registered values,
cross-checks only). Output: figures/fig_exp5b_traj.{pdf,png}, figures/fig_exp5b_budget.{pdf,png} (FIG_OUT overrides the folder)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # works with PYTHONSAFEPATH=1
from matplotlib.lines import Line2D  # noqa: E402

import figalign  # noqa: E402
import figcheck  # noqa: E402
import figstyle as fs  # noqa: E402

fs.apply()
C = fs.COLOR
NC = C["nestor"]
D = fs.load("mi300x_extension_data.json")
SA = fs.load("reproduction_stageA.json")
SBR = fs.load("stageB_window_ci.json")

# cross-checks against the registered files
R = D["registered_0p5B_heldout"]
REG = [R["nestor"]["val09"] - R["moe_b1"]["val09"], R["nestor"]["val09"] - R["moe_b2"]["val09"]]
assert abs(REG[0] - SA["differences"]["nestor_minus_moe_b1_val09"]) < 1e-6 and abs(REG[1] - SA["differences"]["nestor_minus_moe_b2_val09"]) < 1e-6
PRE = SA["paper_table3_5B_tokens_heldout"]["nestor"] - SA["paper_table3_5B_tokens_heldout"]["moe"]
B = D["stageB_5B"]
assert abs(B["registered_0p5B_extras"]["pct_of_moe"]["forgetting"]["mean"][0] - SBR["differences_vs_moe"]["nestor_100m"]["mean_forgetting_pct"]) < 1e-9
STEPS = (1908, 3816, 7632, 11448, 19080)
H = D["stage2_heldout"]


def ci_ok(v):
    return v is not None and v[1] is not None and v[2] is not None


def point(ax, x, v, filled, marker="o", ms=4.8, z=3, color=NC):
    """a point with its 95% interval (if any), filled or open"""
    if ci_ok(v):
        ax.plot([x, x], [v[1], v[2]], color=color, lw=1.0, zorder=z - 1, solid_capstyle="butt")
    ax.plot([x], [v[0]], ls="none", marker=marker, ms=ms, mfc=color if filled else "white", mec=color, mew=1.1, zorder=z)


# ------------------------------------------------------------------ figure 1: trajectory
fig = fs.figure(2.35)
gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.06)
ax, bx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
x09 = [H[f"val09_{s}"]["tokens_B"] for s in STEPS]
y09 = [H[f"val09_{s}"]["nestor_minus_moe"] for s in STEPS]
y10 = [H[f"val10_{s}"]["nestor_minus_moe"] for s in STEPS]
ax.axhline(0, color=fs.GREY, lw=0.8, zorder=0)
ax.plot(x09, [v[0] for v in y09], color=NC, lw=1.2, zorder=1)
ax.plot([x + 0.07 for x in x09], [v[0] for v in y10], color=NC, lw=1.0, ls=(0, (3, 2)), zorder=1)
for x, v in zip(x09, y09):
    point(ax, x, v, True)
for x, v in zip(x09, y10):
    point(ax, x + 0.07, v, False, ms=4.2)
for k, (dx, v) in enumerate(((-0.08, REG[0]), (0.08, REG[1]))):
    ax.plot([0.5 + dx], [v], ls="none", marker="D", ms=4.2, mfc="white", mec=NC, mew=1.1, zorder=3)
ax.plot([5.0 + 0.22], [PRE], ls="none", marker="^", ms=5.0, mfc="white", mec=fs.INK, mew=1.0, zorder=3)
ax.set_xlim(-0.05, 5.45)
ax.set_xticks([0, 1, 2, 3, 4, 5])
ax.set_ylim(-0.065, 0.175)
ax.set_yticks([-0.05, 0.0, 0.05, 0.10, 0.15])
ax.set_xlabel("Pretraining tokens (billions)")
ax.set_ylabel("NESTOR \N{MINUS SIGN} MoE (nats)")
ax.set_title("Held-out loss over the 5B schedule")
ax.legend(handles=[Line2D([], [], color=NC, lw=1.2, marker="o", ms=4.8, mfc=NC, mec=NC, label="val09"),
                   Line2D([], [], color=NC, lw=1.0, ls=(0, (3, 2)), marker="o", ms=4.2, mfc="white", mec=NC, mew=1.1, label="val10"),
                   Line2D([], [], ls="none", marker="D", ms=4.2, mfc="white", mec=NC, mew=1.1, label="registered 0.5B runs"),
                   Line2D([], [], ls="none", marker="^", ms=5.0, mfc="white", mec=fs.INK, mew=1.0, label="preprint, 5B")],
          loc="upper right", handletextpad=0.4, borderaxespad=0.2, labelspacing=0.3)
G = D["stage2_trainloss_gap"]
bx.axhline(0, color=fs.GREY, lw=0.8, zorder=0)
bx.plot([w["mid_tokens_B"] for w in G], [w["mean_gap"] for w in G], color=NC, lw=1.2, marker="o", ms=3.2, mfc=NC, mec=NC, zorder=2)
bx.set_xlim(-0.05, 5.45)
bx.set_xticks([0, 1, 2, 3, 4, 5])
bx.set_ylim(-0.065, 0.175)
bx.set_yticks([-0.05, 0.0, 0.05, 0.10, 0.15])
bx.set_xlabel("Pretraining tokens (billions)")
bx.set_ylabel("NESTOR \N{MINUS SIGN} MoE (nats)")
bx.set_title("Training loss, 1,000-step means")
fs.add_letters(fig, [ax, bx], ["a", "b"], align=True)
figalign.finalize(fig)
figcheck.check(fig, "fig_exp5b_traj")
fs.save(fig, "fig_exp5b_traj")
print("fig_exp5b_traj written")

# ------------------------------------------------------------------ figure 2: budget effects
fig = fs.figure(2.55)
gs = fig.add_gridspec(1, 3, width_ratios=[0.62, 1.12, 1.55], wspace=0.08)
ax, bx, cx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
for a in (ax, bx, cx):
    a.axhline(0, color=fs.GREY, lw=0.8, zorder=0)
# (a) end of pretraining
point(ax, -0.08, [REG[0], None, None], False)
point(ax, 0.08, [REG[1], None, None], False)
point(ax, 1.0, H["val09_19080"]["nestor_minus_moe"], True)
ax.set_xlim(-0.55, 1.55)
ax.set_xticks([0, 1])
ax.set_xticklabels(["0.5B", "5B"])
ax.set_ylim(-0.045, 0.215)
ax.set_yticks([0.0, 0.05, 0.10, 0.15, 0.20])
ax.set_ylabel("NESTOR \N{MINUS SIGN} MoE (nats)")
ax.set_title("Held-out loss")
# (b) context extension
S1x, S5x = D["stage1_longctx_from_0p5B"], D["stageC5b_longctx_from_5B"]
pos = {("8192", "0p5"): 0.0, ("8192", "5"): 1.0, ("16384", "0p5"): 2.45, ("16384", "5"): 3.45}
for S in ("8192", "16384"):
    for key, blk, filled in (("0p5", S1x, False), ("5", S5x, True)):
        x0 = pos[(S, key)]
        for dx, setting, mk in ((-0.15, "equal_tokens", "o"), (0.15, "equal_flops_new", "D")):
            e = blk[f"{S}_{setting}"]
            v = e["nestor_minus_moe"] or [e["nestor_minus_moe_point"], None, None]
            point(bx, x0 + dx, v, filled, marker=mk, ms=4.6 if mk == "o" else 4.2)
bx.set_xlim(-0.6, 4.05)
bx.set_xticks([0, 1, 2.45, 3.45])
bx.set_xticklabels(["0.5B", "5B", "0.5B", "5B"])
bx.set_ylim(-0.045, 0.215)
bx.set_yticks([0.0, 0.05, 0.10, 0.15, 0.20])
for xc, lab in ((0.5, "$S=8{,}192$"), (2.95, "$S=16{,}384$")):
    bx.annotate(lab, xy=(xc, 0), xycoords=("data", "axes fraction"), xytext=(0, -17), textcoords="offset points",
                ha="center", va="top", fontsize=fs.SIZE_SECOND)
bx.set_title("Context extension")
# (c) forgetting after stage B, % of MoE
CORP = [("mean", "mean"), ("pg19", "books"), ("owm", "math"), ("algstack", "code"), ("fw2de", "German")]
P5, P05 = B["pct_of_moe"]["forgetting"], B["registered_0p5B_extras"]["pct_of_moe"]["forgetting"]
xs = [0.0, 1.25, 2.25, 3.25, 4.25]
for (c, _), x in zip(CORP, xs):
    point(cx, x - 0.17, P05[c], False)
    point(cx, x + 0.17, P5[c], True)
cx.axvline(0.625, color=fs.LIGHT, lw=0.8, zorder=0)
cx.set_xlim(-0.55, 4.8)
cx.set_xticks(xs)
cx.set_xticklabels([lab for _, lab in CORP])
cx.tick_params(axis="x", length=0)
cx.set_ylim(-17, 21)
cx.set_yticks([-15, -10, -5, 0, 5, 10, 15, 20])
cx.set_ylabel("Forgetting relative\nto MoE (%)")
cx.set_title("Forgetting after adaptation")
fig.legend(handles=[Line2D([], [], ls="none", marker="o", ms=4.6, mfc="white", mec=NC, mew=1.1, label="0.5B-token bases (registered)"),
                    Line2D([], [], ls="none", marker="o", ms=4.6, mfc=NC, mec=NC, mew=1.1, label="5B-token bases (exploratory)"),
                    Line2D([], [], ls="none", marker="o", ms=4.6, mfc="white", mec=fs.GREY, mew=1.1, label="equal tokens"),
                    Line2D([], [], ls="none", marker="D", ms=4.2, mfc="white", mec=fs.GREY, mew=1.1, label="equal FLOPs")],
           loc="outside lower center", ncol=4, columnspacing=1.4, handletextpad=0.3)
fs.add_letters(fig, [ax, bx, cx], ["a", "b", "c"], align=True)
figalign.finalize(fig)
figcheck.check(fig, "fig_exp5b_budget")
fs.save(fig, "fig_exp5b_budget")
print("fig_exp5b_budget written")
