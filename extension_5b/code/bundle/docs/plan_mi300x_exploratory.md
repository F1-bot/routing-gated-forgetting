# Exploratory MI300X extension of "routing-gated-forgetting" — pre-specified plan

Version 1.0, written 2026-11-21, before any droplet exists. Status: **EXPLORATORY — outside the registered study.**
Nothing produced under this plan changes a registered result, hypothesis or conclusion of the study; every number it
produces is reported separately and labelled "exploratory (MI300X)". The sha256 of this file is stored next to it
(`plan_mi300x_exploratory.md.sha256`) and in the bundle manifest; the code tree on the droplet carries the same file
(`docs/plan_mi300x_exploratory.md`, covered by `CODE_SHA256SUMS`).

## 1. Questions

* **Q0 (stage 0, platform):** does one AMD Instinct MI300X (ROCm build of PyTorch, provider image) reproduce the
  recorded fp32 held-out cross-entropy of the same checkpoints and the recorded first training steps?
* **Q1 (stage 1, context extension):** the project's stage C (4,096 → 8,192 / 16,384 tokens) for NESTOR, which ran
  out of memory on the 16 GB local GPU, with MoE base 1 as the same-hardware anchor.
* **Q2 (stage 2, longer pretraining):** at the 100M scale, how does the held-out gap NESTOR − MoE evolve when both
  models are pretrained beyond the study's 0.5B tokens with the authors' recipe (target 2B, 3B or 5B tokens; 5B is
  the authors' 100M budget)?

## 2. Fixed inputs

* Code: upstream commit c797821bb2b933523d863b8cbb019f3473197ac5 (github.com/Ma-Lab-Berkeley/Nestor), unmodified,
  plus the study's runtime shims (compat.py, conftest.py, shim/nestor/data/token_documents.py = upstream file) and
  the project scripts listed in `mi300x_prep_report.md`; the code tree is pinned by `CODE_SHA256SUMS`.
* Flag set of the registered bases (unchanged): fused head cross-entropy with 1,024-row chunks, stacked expert banks,
  dense-no-router; no activation checkpointing on the MI300X (it is a memory measure, not part of the model).
* Base checkpoints (sha256 in `inventory.json`): NESTOR 0.5B (H100 base), MoE base 1 (seed 42, local), MoE base 2
  (seed 43, H100), optional dense (seed 42) and MoE base 3 (seed 44, 1.5B tokens).
* Held-out data: `dclm_val.bin` (val09) and `dclm_val10.bin` (val10), long-document bins
  `dclm_longdoc_ge{8192,16384}_{train,val}.bin` — all must match the project's sha256.
* Training data for stage 2: DCLM-baseline global shard 01, local shard 0, files 0..LAST (LAST = 49 by default),
  tokenized on the droplet with the project's tokenizer driver; accepted only if its first 6,955,688,428 bytes hash to
  the `dclm_train16.bin` value and the per-file token counts of files 0–15 equal the project's.

## 3. Stage 0 — equivalence rule (decides whether stages 1 and 2 run)

Held-out evaluation (eval_ckpt.py, fp32, block 4,096; val09 = first 10,000,000 requested tokens → 10,004,085 scored
tokens, val10 → 5,004,090; the scored-token count must match exactly, otherwise the row is STOP):

| row | reference | required |
|---|---|---|
| NESTOR, local flag set | local value 4.784087012759975 / 4.843787853606063 | yes |
| MoE base 2, local flag set | H100 value 4.635177489565825 / 4.695905422996801 | yes |
| NESTOR, H100 flag set (varlen/packed paths) | H100 value 4.7841129895508 / 4.843795768811113 | if the varlen probe passes |
| MoE base 1, dense, MoE base 3 | recorded local / H100 values | optional |

Tiers per row, |MI300X − reference| in nats: **PASS ≤ 1e-4; FLAG ≤ 1e-3; STOP > 1e-3.** (The largest recorded
cross-platform difference of the same checkpoint is 2.6e-5, NESTOR local vs H100.)

Training-path check (same seed 42, data `dclm_train16.bin`, batch shape and schedule as the recorded local runs, varlen
paths off): MoE base-1 recipe (1,907-step schedule, warm-up 153, micro 2 × accumulation 32) train loss at steps 10 and
20; NESTOR 12-step run (warm-up 2, micro 4 × accumulation 16) at steps 2–12.
MoE steps 10, 20 and NESTOR steps 2–4: **PASS ≤ 0.01, FLAG ≤ 0.05, STOP > 0.05**; NESTOR steps 5–12: **FLAG > 0.05,
STOP > 0.2** (divergence of non-deterministic trajectories grows after warm-up).

Verdict (tools_mi300x/compare_equiv.py): STOP if any row is STOP or a required row is missing; else FLAG if any row is
FLAG or an optional row is missing; else PASS.

* PASS → stages 1 and 2. FLAG → stages 1 and 2; the flagged rows are reported with the results.
* STOP → at most 45 min of diagnosis, using only these fallbacks (each leaves the model and the recipe unchanged):
  `NESTOR_COMPILE=0` (eager), `RGF_GROUPED_MM_FALLBACK=1` (exact per-segment GEMM loop instead of
  torch._grouped_mm), varlen/packed attention paths off, `NESTOR_NO_PERSISTENT_REDUCTIONS=1`. Stage 0 is then re-run
  once. A second STOP ends the session: stage-0 results are copied back and the droplet is destroyed.
* Not allowed at any point: changing the layout flags, the dtype policy, the recipe or the data.

Throughput (stage0_throughput.sh): stage-2 recipe of the 5B target, runs stopped at logged step 25; timing = median
sec_per_step after the first 5 logged steps; a run is valid with ≥ 10 timed steps and no out-of-memory or traceback.
Shapes: micro 8 × accumulation 8 and micro 16 × accumulation 4 (global batch always 64 × 4,096 tokens); NESTOR with
the varlen/packed paths on (if the probe passed) and off; then the fastest valid shape of each model concurrently.

## 4. Stage 2 — token-target rule (tools_mi300x/choose_target.py)

Targets T ∈ {5B, 3B, 2B}. steps(T) = 19,080 × T / 5B = 19,080 / 11,448 / 7,632; warm-up = round(0.08 × steps) =
1,526 / 916 / 611; cosine to 1e-5 ending at steps(T); Muon 0.01 / AdamW 3e-4, weight decay 0.1, seed 42 for both
models, 64 × 4,096 tokens per optimizer step. With s_M, s_N = alone sec/step of MoE and NESTOR at their fastest valid
shape and s_M,c, s_N,c = sec/step when both run at once:

    W_seq(T) = steps(T) × (s_M + s_N) × 1.05 + 0.5 h
    W_con(T) = [t1 + (steps(T) − t1 / s_slow,c) × s_slow] × 1.05 + 0.5 h,   t1 = steps(T) × s_fast,c
    mode     = concurrent if W_con(5B) < 0.95 × W_seq(5B), else sequential
    target   = largest T with W_mode(T) ≤ 35 h and steps(T) × 64 ≤ distinct 4,096-token windows of the training bin

If no T qualifies, stage 2 does not run. The decision is written to `results/stage2_decision.json` before stage 2
starts and is not changed afterwards (an explicit override must be recorded in the log as a deviation). The windows
condition is evaluated on the bin that exists at decision time (train16 alone, 424,541 windows, supports no target).

Checkpoints every 477 steps (0.125B tokens). Milestones (slim exports): 1,908 / 3,816 / 7,632 / 11,448 steps
(0.50 / 1.00 / 2.00 / 3.00B tokens) where ≤ steps(T), and the end. Milestones before the end are **not annealed**
(the learning rate follows the cosine of the full target), so a 0.5B milestone is not equivalent to the study's 0.5B
bases; comparisons between the two models at the same milestone are on equal terms (same schedule, same data order).

## 5. Stage 1 — context extension (project stage C, recipe unchanged)

For S ∈ {8,192, 16,384}: RoPE base 5e5 / 1e6; 48 steps × 1,048,576 tokens on `dclm_longdoc_ge{S}_train.bin` (equal
tokens); NESTOR additionally equal FLOPs on new documents: ceil(48 / r(S)) = 52 / 54 steps with both peak learning
rates × r(S) (r = 0.94019 / 0.89517). Evaluation: first S tokens of 200 held-out documents ≥ S
(`dclm_longdoc_ge{S}_val.bin`), fp32, RoPE base of the run, with eval_ckpt.py and the chunked-head evaluator.
Models: NESTOR (H100 base) both arms at both S; MoE base 1 equal tokens at both S (anchor).

Anchor rule: |MI300X − local| of MoE base 1 (local 4.634778981647158 at 8,192 with eval_ckpt.py; 4.6259550728943735 at
16,384 with the chunked evaluator): ≤ 0.01 → "consistent"; 0.01–0.03 → "flagged"; > 0.03 → "inconsistent", and the
NESTOR stage-C values are then reported only against the MoE values of the same hardware.

## 6. Stop criteria

* Budget: at most 50 billed hours from creation to destruction. Stage-2 deadline = t0 + 46.5 h (t0 = creation time,
  given to setup.sh); the final stage starts no later than that; the droplet is destroyed (not powered off) after the
  copy-back and its verification, at the latest at t0 + 50 h.
* Stage 0: STOP rule of section 3. If stage 0 runs longer than 3 h, the optional items are dropped (`--quick`).
* Stage 1: wall-time cap 3.5 h from its start (`--cap-h 3.5`); runs cut by the cap are reported as missing; a run that
  fails twice is reported as failed and not retried again.
* Stage 2: the guard stops a run on a checkpoint when its projected end passes the deadline; that run is reported as
  truncated at its last milestone. One automatic restart from the newest checkpoint after a crash (including a
  non-finite loss); a second failure ends that model's run and the other model continues. Old non-milestone
  checkpoints are pruned when free disk space falls below the guard's minimum.
* Data: if the extended training bin is not verified when stage 1 ends, at most 1 h of waiting; then the target rule
  is applied to the bin that exists (a shorter LAST is allowed; it changes only the windows condition).

## 7. Reported quantities (all labelled exploratory)

* **R0** stage-0 table (every row of section 3 with reference, MI300X value, |d|, tier), verdict, probe results and
  the throughput table (sec/step, tokens/s, peak memory; alone and concurrent).
* **R1** stage-C cross-entropy at S for NESTOR (both arms) and MoE base 1, the NESTOR − MoE difference at each S (equal
  tokens) and the anchor difference with its label.
* **R2** for each model and milestone (0.5 / 1 / 2 / 3B, end): fp32 held-out cross-entropy on val09 (first 10M tokens)
  and val10 (first 5M tokens), block 4,096, local flag set; the gap G = CE(NESTOR) − CE(MoE) per set and milestone
  (positive = NESTOR worse) and its trajectory; the end gap next to the study's 0.5B gaps (H100 pair +0.1489 / +0.1479;
  local pair +0.1554 / +0.1498 on val09 / val10). Also train-loss curves, tokens seen, wall time, resumes, guard
  actions and the billed hours.
* Reading rule (descriptive, one seed per model, no statistical test): a change of G between two milestones smaller
  than 0.013 nats (twice the largest seed-to-seed MoE difference at 0.5B, 0.0065 on val09) is "no clear change";
  "narrowing" or "widening" is used only when the change is ≥ 0.013 on both sets in the same direction.

## 8. Known differences from the authors' setting and from the study

Single seed per model; MI300X with ROCm instead of NVIDIA GPUs; training data = the first 50 files of one DCLM-baseline
shard (the study used files 0–15 of the same shard); intermediate milestones not annealed; no dense model in stage 2;
the project's flag set (section 2). Throughput and billed-hour figures in the preparation documents are projections
from H100 measurements and are provisional until stage 0 has measured them.
