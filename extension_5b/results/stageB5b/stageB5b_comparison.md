# Stage B (domain adaptation) with 5B-token bases vs the registered 0.5B-token bases

Exploratory, outside the registered study. Same recipe as the registered stage B (96 steps x 262,144 tokens, warm-up 10, Muon 0.0025 / AdamW 7.5e-5, routers frozen, MoE micro 2 without and NESTOR micro 4 with activation checkpointing, block 4096); only the base checkpoints differ (0.5B-token local/H100 bases vs MI300X 5B-token final exports). Single runs per cell. Window-based values: 500 even windows of 4096 tokens (DCLM val09; evaluation half of each target test bin), token-weighted CE, 95% percentile CIs from 4000 window-bootstrap resamples (seed 20261114), paired across models and across the two budgets (identical windows and resamples); the CIs cover window sampling only, not run-to-run variation.

## Forgetting = DCLM CE after - before (lower = less forgetting)

| Domain | MoE 0.5B | MoE 5B | NESTOR 0.5B | NESTOR 5B | NESTOR-MoE 0.5B | NESTOR-MoE 5B | NESTOR-MoE % of MoE 0.5B | NESTOR-MoE % of MoE 5B |
|---|---|---|---|---|---|---|---|---|
| Books (PG-19) | 0.1450 [0.1415, 0.1482] | 0.2350 [0.2310, 0.2389] | 0.1562 [0.1524, 0.1598] | 0.2575 [0.2529, 0.2619] | +0.0112 [+0.0097, +0.0127] | +0.0225 [+0.0208, +0.0241] | +7.7% [+6.7, +8.7] | +9.6% [+8.9, +10.3] |
| Math (OpenWebMath) | 0.0427 [0.0402, 0.0452] | 0.0977 [0.0956, 0.0998] | 0.0377 [0.0346, 0.0408] | 0.1054 [0.1033, 0.1075] | -0.0050 [-0.0062, -0.0038] | +0.0077 [+0.0065, +0.0089] | -11.7% [-14.8, -8.7] | +7.9% [+6.6, +9.2] |
| Code (AlgebraicStack) | 0.0820 [0.0801, 0.0838] | 0.1575 [0.1547, 0.1603] | 0.0940 [0.0916, 0.0963] | 0.1839 [0.1809, 0.1870] | +0.0120 [+0.0104, +0.0136] | +0.0264 [+0.0249, +0.0279] | +14.6% [+12.6, +16.7] | +16.8% [+15.8, +17.8] |
| German (FineWeb2) | 0.1592 [0.1570, 0.1613] | 0.2806 [0.2778, 0.2835] | 0.1725 [0.1704, 0.1746] | 0.2989 [0.2959, 0.3017] | +0.0133 [+0.0119, +0.0148] | +0.0182 [+0.0166, +0.0199] | +8.4% [+7.4, +9.3] | +6.5% [+5.9, +7.1] |
| Mean (equal weight) | 0.1072 [0.1056, 0.1089] | 0.1927 [0.1904, 0.1951] | 0.1151 [0.1133, 0.1169] | 0.2114 [0.2090, 0.2139] | +0.0079 [+0.0069, +0.0089] | +0.0187 [+0.0178, +0.0196] | +7.4% [+6.4, +8.3] | +9.7% [+9.2, +10.2] |

## Gain = target CE before - after (higher = more adaptation)

| Domain | MoE 0.5B | MoE 5B | NESTOR 0.5B | NESTOR 5B | NESTOR-MoE 0.5B | NESTOR-MoE 5B | NESTOR-MoE % of MoE 0.5B | NESTOR-MoE % of MoE 5B |
|---|---|---|---|---|---|---|---|---|
| Books (PG-19) | 0.2164 [0.2115, 0.2213] | 0.1123 [0.1072, 0.1169] | 0.2472 [0.2421, 0.2525] | 0.1161 [0.1114, 0.1205] | +0.0308 [+0.0292, +0.0325] | +0.0038 [+0.0023, +0.0053] | +14.2% [+13.4, +15.1] | +3.4% [+2.0, +4.8] |
| Math (OpenWebMath) | 0.2206 [0.2087, 0.2324] | 0.1477 [0.1355, 0.1606] | 0.2534 [0.2399, 0.2671] | 0.1363 [0.1252, 0.1481] | +0.0329 [+0.0285, +0.0370] | -0.0114 [-0.0145, -0.0083] | +14.9% [+12.9, +16.8] | -7.7% [-9.6, -5.8] |
| Code (AlgebraicStack) | 0.4726 [0.4627, 0.4830] | 0.4357 [0.4214, 0.4504] | 0.5347 [0.5244, 0.5454] | 0.4214 [0.4078, 0.4354] | +0.0621 [+0.0580, +0.0661] | -0.0143 [-0.0185, -0.0104] | +13.1% [+12.2, +14.1] | -3.3% [-4.2, -2.4] |
| German (FineWeb2) | 1.1137 [1.1015, 1.1252] | 1.1058 [1.0917, 1.1196] | 1.1870 [1.1741, 1.1995] | 1.1498 [1.1348, 1.1642] | +0.0733 [+0.0708, +0.0760] | +0.0440 [+0.0418, +0.0463] | +6.6% [+6.4, +6.8] | +4.0% [+3.8, +4.2] |
| Mean (equal weight) | 0.5058 [0.5008, 0.5110] | 0.4504 [0.4443, 0.4565] | 0.5556 [0.5502, 0.5611] | 0.4559 [0.4500, 0.4619] | +0.0498 [+0.0481, +0.0514] | +0.0055 [+0.0041, +0.0070] | +9.8% [+9.5, +10.2] | +1.2% [+0.9, +1.6] |

## Change from the 0.5B to the 5B bases (5B minus 0.5B, same windows and resamples)

| Quantity | MoE | NESTOR | NESTOR-MoE |
|---|---|---|---|
| Mean forgetting | +0.0855 [+0.0839, +0.0871] | +0.0963 [+0.0943, +0.0983] | +0.0108 [+0.0095, +0.0122] |
| Mean gain | -0.0555 [-0.0588, -0.0519] | -0.0997 [-0.1036, -0.0958] | -0.0442 [-0.0463, -0.0422] |
| NESTOR-MoE forgetting, % of MoE (percentage points) | | | +2.3 [+1.3, +3.4] |
| Forgetting, Books (PG-19) | +0.0900 [+0.0877, +0.0923] | +0.1013 [+0.0987, +0.1040] | +0.0113 [+0.0093, +0.0134] |
| Forgetting, Math (OpenWebMath) | +0.0550 [+0.0533, +0.0567] | +0.0676 [+0.0654, +0.0699] | +0.0127 [+0.0110, +0.0143] |
| Forgetting, Code (AlgebraicStack) | +0.0755 [+0.0731, +0.0780] | +0.0899 [+0.0870, +0.0929] | +0.0144 [+0.0121, +0.0167] |
| Forgetting, German (FineWeb2) | +0.1215 [+0.1194, +0.1236] | +0.1263 [+0.1240, +0.1288] | +0.0049 [+0.0030, +0.0067] |

## Full evaluations of run_continual.py (first 2,000,000 tokens of each test bin and of DCLM val09; points, no CIs)

| Model | Base | DCLM CE before | Books forgetting / gain | Math forgetting / gain | Code forgetting / gain | German forgetting / gain | Mean forgetting | Mean gain |
|---|---|---|---|---|---|---|---|---|
| MoE | 0.5B | 4.6067 | 0.1443 / 0.2126 | 0.0426 / 0.2092 | 0.0810 / 0.8579 | 0.1589 / 1.1726 | 0.1067 | 0.6131 |
| MoE | 5B | 3.3711 | 0.2340 / 0.1180 | 0.0977 / 0.1259 | 0.1581 / 0.7853 | 0.2803 / 1.2151 | 0.1925 | 0.5611 |
| NESTOR | 0.5B | 4.7593 | 0.1568 / 0.2418 | 0.0388 / 0.2464 | 0.0956 / 0.9272 | 0.1734 / 1.2403 | 0.1162 | 0.6639 |
| NESTOR | 5B | 3.3422 | 0.2563 / 0.1183 | 0.1046 / 0.1145 | 0.1833 / 0.7420 | 0.2982 / 1.2641 | 0.2106 | 0.5597 |
| NESTOR-MoE | 0.5B | | | | | | +0.0095 (+8.9% of MoE) | +0.0509 (+8.3% of MoE) |
| NESTOR-MoE | 5B | | | | | | +0.0181 (+9.4% of MoE) | -0.0014 (-0.2% of MoE) |

Preprint Table 6 (500M-scale NESTOR and MoE, 0.5B adaptation tokens at 32k context; points): mean forgetting NESTOR 0.254, MoE 0.261 (-2.7% of MoE); mean gain NESTOR 0.732, MoE 0.734. Scale, adaptation length and context differ from both rows above.

Sources: stageB_window_ci.json (registered, 0.5B bases), stageB5b_window_ci.json (5B bases), continual.jsonl (registered B| records), stageB5b_continual.jsonl (5B B| records).
