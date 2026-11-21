# NESTOR versus MoE at the full 5B-token budget: exploratory extension on an AMD MI300X

Status: exploratory work outside the pre-registered study, done after registration. One training run per model and condition. All 95% intervals are paired window-bootstrap intervals (4,000 resamples, seed 20261114) and cover evaluation-window sampling only, not run-to-run variation.

## Summary

- With the authors' full 5B-token budget, NESTOR ends pretraining below MoE on held-out DCLM: val09 -0.0296 [-0.0302, -0.0289] nats, val10 -0.0289 [-0.0299, -0.0279]. At 10% of the budget (the registered 0.5B runs) it was +0.149 to +0.155 above. On the 5B schedule the held-out gap changes sign between 0.5B and 1B tokens.
- At 5B tokens the held-out losses differ from the preprint's three-decimal 100M values by 0.0016 nats (MoE 3.3876 vs 3.386) and 0.0021 nats (NESTOR 3.3581 vs 3.356), and the gap matches (-0.0296 vs -0.030).
- Context extension, which NESTOR could not run on the 16 GB GPU, ran on the MI300X. From the 0.5B bases NESTOR is +0.173 (8,192) and +0.187 (16,384) nats worse than MoE; from the 5B bases it is -0.022 and -0.020 (better).
- Forgetting does not follow the pretraining reversal: after the registered 96-step domain adaptations NESTOR forgets 9.7% [9.2, 10.2] more than MoE with 5B bases (7.4% [6.4, 8.3] with 0.5B bases; the preprint reports 2.7% less), and more on every domain.
- Both architectures forget more and gain less when adapted from the longer-trained bases.
- Cost: 36.74 billed MI300X hours (about $73 at $1.99/h) plus 6.45 h on the local RTX 4080 SUPER.

## 1 Setup

- Hardware: AMD Instinct MI300X VF (gfx942, 192 GB), PyTorch 2.15.0+rocm10.2.0; the project code bundle with platform flags from a probe (the varlen attention paths are not usable on this build, so NESTOR ran without them).
- Equivalence (stage 0): the registered 0.5B bases reproduce their recorded held-out CE (largest difference 7.7e-7 nats); short training-path checks agree within 0.0025 nats. All 19 measured rows passed; the formal verdict was FLAG only because six optional rows (dense, MoE base 3, NESTOR with H100 flags) were not run.
- Throughput (5B recipe, median s/step): MoE 1.802, NESTOR 3.167 (micro-batch 16). Sharing the GPU slows MoE x1.57 and NESTOR x2.22, so the pre-specified rule chose 5B tokens, run sequentially (projected 28.15 h).
- Pretraining: the authors' 100M recipe, 19,080 steps x 262,144 tokens (5.0B), warm-up 1,526, cosine schedule, Muon 0.01 / AdamW 3e-4, weight decay 0.1, seed 42, the same batch sequence for both models (DCLM global shard 01, 1,221,120 of 1,277,733 distinct 4,096-token windows). Weights were exported at 0.5, 1, 2, 3 and 5B tokens.
- Held-out evaluation: fp32 cross-entropy on 4,096-token windows, val09 first 10,004,085 tokens (2,443 windows) and val10 first 5,004,090 tokens (1,222 windows), as in the registered study.
- Context extension: the registered stage-C recipe (48 steps x 1,048,576 tokens at S = 8,192 and 16,384; NESTOR also at equal FLOPs, 52 and 54 steps), evaluated on the first S tokens of 200 held-out documents of length >= S; MoE as anchor; from the 0.5B and from the 5B bases.
- Forgetting: the registered stage-B recipe (96 steps x 262,144 tokens on books/PG-19, math/OpenWebMath, code/AlgebraicStack, German/FineWeb-2; Muon 0.0025 / AdamW 7.5e-5; routers frozen); forgetting = DCLM val09 CE after minus before, gain = target CE before minus after, 500 paired windows; run on the same RTX 4080 SUPER as the registered stage B.

## 2 Pretraining to 5B tokens

| tokens (B) | MoE val09 | NESTOR val09 | NESTOR - MoE, val09 | NESTOR - MoE, val10 |
|---|---|---|---|---|
| 0.5 | 4.7300 | 4.8304 | +0.1004 [+0.0992, +0.1016] | +0.1006 [+0.0977, +0.1033] |
| 1.0 | 4.1153 | 4.1039 | -0.0114 [-0.0124, -0.0103] | -0.0126 [-0.0145, -0.0109] |
| 2.0 | 3.8091 | 3.7692 | -0.0399 [-0.0409, -0.0390] | -0.0374 [-0.0395, -0.0353] |
| 3.0 | 3.6563 | 3.6125 | -0.0437 [-0.0447, -0.0428] | -0.0428 [-0.0446, -0.0411] |
| 5.0 | 3.3876 | 3.3581 | -0.0296 [-0.0302, -0.0289] | -0.0289 [-0.0299, -0.0279] |

Milestones before 5B are points on one 5B cosine schedule, not separately decayed runs. Final training loss: MoE 3.3838, NESTOR 3.3492. Registered fully decayed 0.5B runs (val09): NESTOR 4.7841, MoE base 1 4.6287, MoE base 2 4.6352.

![Figure 1](../figures/fig_stage2_gap.png)

*Figure 1. NESTOR minus MoE during 5B-token pretraining: (a) held-out cross-entropy at the exported milestones with 95% window-bootstrap intervals (smaller than the markers; n = 2,443 val09 and 1,222 val10 windows); (b) training loss, means over 1,000-step windows (100 logged steps each, identical batches for both models). One run per model.*

## 3 Context extension

| S | NESTOR run | NESTOR CE, 0.5B bases | NESTOR - MoE, 0.5B bases | NESTOR CE, 5B bases | NESTOR - MoE, 5B bases |
|---|---|---|---|---|---|
| 8,192 | equal tokens | 4.8075 | +0.1728 [+0.1641, +0.1819] | 3.3765 | -0.0223 [-0.0254, -0.0184] |
| 8,192 | equal FLOPs | 4.8050 | +0.1703 [+0.1620, +0.1796] | 3.3743 | -0.0244 [-0.0276, -0.0209] |
| 16,384 | equal tokens | 4.8125 | +0.1865 [+0.1786, +0.1958] | 3.3860 | -0.0199 [-0.0233, -0.0165] |
| 16,384 | equal FLOPs | 4.8084 | +0.1824 [+0.1745, +0.1913] | 3.3815 | -0.0244 [-0.0275, -0.0211] |

MoE anchor (equal tokens): 0.5B bases 4.6348 at 8,192 and 4.6259 at 16,384 (the local RTX 4080 SUPER values 4.6348 and 4.6260 are reproduced within 2e-5); 5B bases 3.3987 and 3.4059. The 8,192 and 16,384 evaluation sets contain different documents, so compare models within one S, not across S.

## 4 Forgetting after domain adaptation

| domain | MoE, 0.5B | NESTOR, 0.5B | NESTOR vs MoE, 0.5B | MoE, 5B | NESTOR, 5B | NESTOR vs MoE, 5B |
|---|---|---|---|---|---|---|
| books | 0.1450 | 0.1562 | +7.7% [+6.7, +8.7] | 0.2350 | 0.2575 | +9.6% [+8.9, +10.3] |
| math | 0.0427 | 0.0377 | -11.7% [-14.8, -8.7] | 0.0977 | 0.1054 | +7.9% [+6.6, +9.2] |
| code | 0.0820 | 0.0940 | +14.6% [+12.6, +16.7] | 0.1575 | 0.1839 | +16.8% [+15.8, +17.8] |
| German | 0.1592 | 0.1725 | +8.4% [+7.4, +9.3] | 0.2806 | 0.2989 | +6.5% [+5.9, +7.1] |
| mean | 0.1072 | 0.1151 | +7.4% [+6.4, +8.3] | 0.1927 | 0.2114 | +9.7% [+9.2, +10.2] |

Forgetting is the rise of DCLM val09 cross-entropy (nats) after adaptation. Mean gain on the target domain: MoE 0.450, NESTOR 0.456 with 5B bases (0.5B: 0.506 and 0.556). The NESTOR-MoE gain difference at 5B is small and depends on the evaluation set (+1.2% on the window halves, -0.2% on the first-2M-token evaluations).

## 5 What the full budget changes

![Figure 2](../figures/fig_budget_effects.png)

*Figure 2. NESTOR minus MoE with 0.5B-token bases (open) and 5B-token bases (filled): (a) held-out val09 cross-entropy at the end of pretraining (0.5B: two MoE seeds); (b) context extension at 8,192 and 16,384 tokens, equal tokens (circles) and equal FLOPs (diamonds); (c) extra forgetting of NESTOR as % of MoE. Bars: 95% window-bootstrap intervals; one run per cell.*

## 6 Comparison with the preprint at the 100M scale

| quantity | preprint (Table 8 / Table 6; differences of its rounded table values) | this extension (5B-token bases) |
|---|---|---|
| held-out loss at 4k, MoE | 3.386 | 3.3876 |
| held-out loss at 4k, NESTOR | 3.356 | 3.3581 |
| NESTOR - MoE at 4k | -0.030 | -0.0296 [-0.0302, -0.0289] |
| NESTOR - MoE after extension to 8,192 (equal tokens) | -0.027 | -0.0223 [-0.0254, -0.0184] |
| NESTOR - MoE after extension to 16,384 (equal tokens) | -0.028 | -0.0199 [-0.0233, -0.0165] |
| NESTOR - MoE forgetting, % of MoE | -2.7% (500M, 32k, 0.5B adaptation tokens) | 9.7% [9.2, 10.2] (100M, 4k, 25M adaptation tokens) |

The preprint's 100M models were trained on 5B tokens; its Table 8 gives held-out losses before (4k) and after context extension. Our held-out set (val09) and long-context evaluation (first S tokens of 200 documents) differ from the preprint's, so the agreement of absolute losses (to within 0.0021 nats of its three-decimal values) and of the 4k gap is agreement, not identity. The preprint's text gives NESTOR minus MoE of -0.028 to -0.030 nats at equal tokens for its 100M models; the differences in the table come from its rounded values. The forgetting comparison crosses scale, context length and adaptation length, so it bounds the preprint's claim at our scale rather than refuting its 500M result.

## 7 Compute and cost

| work | hardware | wall time |
|---|---|---|
| stage 0: setup checks, equivalence, throughput | MI300X | 1.9 h (incl. 0.6 h idle from a script bug) |
| context extension from 0.5B bases | MI300X | 1.95 h |
| pretraining MoE, 5B tokens | MI300X | 9.75 h |
| pretraining NESTOR, 5B tokens | MI300X | 17.20 h |
| final held-out evaluation | MI300X | 0.73 h |
| per-window evaluations, context extension from 5B bases | MI300X | 2.82 h |
| forgetting test from 5B bases | RTX 4080 SUPER | 6.45 h |
| billed MI300X time until the end of the GPU work |  | 36.74 h (about $73) |

## 8 Caveats and deviations

- One run per model and condition. The intervals cover evaluation windows only; for scale, two MoE seeds at 0.5B differ by 0.0065 nats on val09. After the same full adaptation (data seed 101, registered runs from the 0.5B-token bases) the two MoE seeds differ by 0.9% in four-corpus mean forgetting and by -7.7% to +3.9% on single corpora, so single-corpus differences of several percent can arise between two seeds of one architecture.
- Only the 5B end point is a fully decayed run; earlier milestones sit on the 5B schedule.
- 100M-parameter models only; the preprint's Table 6 uses 500M-scale models adapted at 32k context.
- Operational deviations: a GPU-monitor deadlock idled the GPU for 36 min; the first concurrent-throughput measurement did not overlap and was replaced by a proper one before the decision; one local post-processing step was blocked by a safety check of the software that runs the analysis steps and not rerun (it concerns a copy of a per-window file and per-run log statistics); the initialisation line was checked directly for 2 of the 6 context-extension runs from 5B bases, and all six CE values (3.37-3.41 versus 4.6-4.8 from 0.5B bases) confirm the 5B start.
- The forgetting test ran with computation-neutral environment differences from the registered stage B (interpreter paths, fresh compile caches, compiler language); all recipe settings were identical and the registered files were left unchanged.
