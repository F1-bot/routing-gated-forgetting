# Exploratory extension: MoE and NESTOR at the 5B-token budget

This folder holds the exploratory extension that the paper reports in Section 5.6 and Appendix J ("Exploratory
extension to the 5B-token budget") and in record X-1 of Appendix A. It was run after the freeze, outside the
registered study; no registered test, label or decision uses it. Each model and condition has one run, and the 95%
intervals cover the sampling of evaluation windows, not the variation between runs.

## What was run

- **Pretraining to 5B tokens.** MoE and NESTOR at 100M parameters with the preprint's recipe at its full budget:
  19,080 steps of 262,144 tokens (5.0B DCLM tokens), a warm-up of 1,526 steps, cosine decay, seed 42 and the same
  batches in the same order for both models. Weights were exported at 0.5, 1, 2, 3 and 5B tokens and evaluated on
  the held-out sets val09 and val10, window by window.
- **Platform check (stage 0).** On the accelerator the registered 0.5B-token bases reproduced their recorded held-out
  losses (largest difference 7.7e-7 nats). Throughput measurements then fixed the token budget by a rule set before
  any pretraining step.
- **Context extension (stage C).** The registered stage-C recipe at 8,192 and 16,384 tokens, from the registered
  0.5B-token bases and from the 5B-token bases.
- **Forgetting (stage B).** The registered stage-B recipe (96 adaptation steps on each of four domains) from the
  5B-token bases.

The pretraining and the context extension ran on one AMD Instinct MI300X (192 GB) of the AMD Developer Cloud; the
forgetting test ran on the NVIDIA GeForce RTX 4080 SUPER (16 GB) of the registered stage B. The extension used 36.74
hours of the MI300X, counted to the end of its GPU work, and 6.45 hours of the local GPU, all outside the registered
budget.

## Contents

| Path | Content |
|---|---|
| `code/bundle/` | The code bundle that ran on the MI300X (archive SHA-256 `f5cb4797e219d116a330ad1781581e401aa52cdbac8e046aaba8305f418b268c`): stage scripts (`scripts/`), MI300X tools (`tools_mi300x/`), the project files they use, reference values (`ref/`), the plan (`docs/plan_mi300x_exploratory.md`) and the hash list of the bundle (`CODE_SHA256SUMS`); two parts are not included (see below) |
| `code/postfinal/` | Scripts of the per-window evaluations and of the context extension from the 5B-token bases (`postfinal_code/` in the results folder of the accelerator) |
| `code/stageB5b/` | Launcher and tools of the forgetting test from the 5B-token bases |
| `analysis/` | `build_data.py`, `make_figures.py` and `make_report.py` |
| `results/mi300x/` | The results folder of the accelerator without the checkpoints: evaluations (`evals_stage0.jsonl`, `evals_stage2.jsonl`), per-window files and acceptance checks (`windows/`), context-extension rows (`stageC*_mi300x_*.jsonl`), stage-0 and stage-2 records, summaries (`summary_mi300x.*`), checkpoint sidecars (`export*/`), throughput measurements, protected-file checks (`stageC5b_checks/`), logs (`logs/`) and its hash list (`SHA256SUMS`) |
| `results/stageB5b/` | Forgetting test from the 5B-token bases: run results, per-window files (`stageB_windows/`), window-bootstrap record, summary and comparison with the registered stage B |
| `results/methods/` | Methods and verification notes of the work after pretraining and of the forgetting test |
| `results/mi300x_extension_data.json` | The values of the report and of the figures |
| `figures/` | The two figures of the report |
| `report/` | The report (Markdown and PDF) |

Paths in the notes and logs follow the layouts in which the work ran: `results/...` and `/rgf/...` on the accelerator
(its `results/` folder is `results/mi300x/` here, and `results/postfinal_code/` is `code/postfinal/`), and
`stageB5b/root` for the local working root of the forgetting test. Of the 319 entries of `results/mi300x/SHA256SUMS`,
296 match the files here, one differs (`logs/sha256sums_postfinal.log`, whose last line was written after the list;
see the methods note) and 22 are checkpoints that are not included. The logs are unchanged. The per-window `.npz` files
are published byte-identical; their metadata (`meta_json`) record the absolute local paths of the evaluation machine and
are informational only.

## Recomputing the values

From the repository root (Python with numpy; matplotlib for the figures, reportlab for the PDF):

```
python extension_5b/analysis/build_data.py
python extension_5b/analysis/make_figures.py
python extension_5b/analysis/make_report.py --pdf
```

- `build_data.py` writes `results/mi300x_extension_data.json`: the held-out losses at the pretraining milestones,
  the training-loss gap, the context-extension results and the forgetting record, with paired window-bootstrap
  intervals (4,000 resamples, seed 20261114, 95% percentile intervals) from the per-window sums in
  `results/mi300x/windows/`. From the published files it reproduces every number of the original data file; only
  the recorded source paths differ.
- `make_figures.py` draws the two figures into `figures/rebuilt/`. They show the same values as the PNG files in
  `figures/`, which were drawn with slightly different styling.
- `make_report.py` writes `report/`. It also reads `results/stageB_window_ci.json` and
  `results/analysis/analysis_confirm.json` at the repository root and the plain text of the preprint
  (arXiv:2610.31818), which is not distributed (default `paper/fulltext.txt`, option `--fulltext`); it takes the
  100M rows of the preprint's Table 8 from that text.
- `code/stageB5b/tools/stageB5b_window_ci.py` recomputes the forgetting record `results/stageB5b/stageB5b_window_ci.json`
  from the per-window files of the forgetting runs (`stageB_windows/` at the repository root for the registered
  0.5B-token bases, `results/stageB5b/stageB_windows/` for the 5B-token bases):
  `python extension_5b/code/stageB5b/tools/stageB5b_window_ci.py --out <file>`. From the published files it reproduces
  every number of the record.

## Not included

- Checkpoints: the 22 slim exports, 33.08 GB in total (10 pretraining milestones, 15.02 GB; 6 context-extension
  models from the 0.5B-token bases and 6 from the 5B-token bases, 9.03 GB per group), whose sizes and SHA-256 values
  are in the sidecars `results/mi300x/export*/*.pt.json` and in `results/mi300x/SHA256SUMS`, and the 8 adapted models
  of the forgetting test (27.08 GB). The full checkpoints with optimizer state of the pretraining and
  context-extension runs were not copied from the accelerator.
- Tokenized data: the DCLM training shard, the held-out sets and the long-document sets.
  `code/bundle/scripts/fetch_data.sh` rebuilds them from the DCLM-baseline shards (`tools_mi300x/fetch_dclm.py`,
  `tools_mi300x/data_build.py`); the registered sets are described in [data/README.md](../data/README.md).
- `code/bundle/repo/` (198 files): the upstream NESTOR code at commit `c797821bb2b933523d863b8cbb019f3473197ac5`,
  byte-identical to the files that `tools/setup_upstream.py` fetches.
- `code/bundle/cache/tiktoken/9b5ad71b2ce5302211f9c61530b329a4922fc6a4`: the public `cl100k_base` vocabulary of
  tiktoken (SHA-256 `223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7`), which tiktoken downloads
  itself.

`CODE_SHA256SUMS` lists the files of the last two items. The checkpoints and the tokenized data are available from the
author on reasonable request.

## Code copies

The code files are the files that ran. As in the rest of the repository, local paths and a few comments, docstrings
and messages were edited; [VERIFY.md](../VERIFY.md) lists the SHA-256 of every original. `code/bundle/scripts/common.sh`
is the version that ran: one line (`disown $! 2>/dev/null || true` after the start of the GPU monitor) was added on the
accelerator during stage 0, because a plain `wait` in the stage scripts deadlocked on the monitor loop
(`results/mi300x/logs/patches.log`). `CODE_SHA256SUMS` lists the value of the bundle,
`b18917157b5d451d2d3a4a0c61982aec60368131ef8ec00b4a48485c00504e7b`; the file here has
`6288878c75185671848dd7a7e111641c49ea1f8ec57177b6348d6226aa08a77d`. The three scripts in `analysis/` contain the
original functions and a command-line entry point that reads the published files.

## Acknowledgment

The pretraining and context-extension runs of the exploratory extension ran on an AMD Instinct MI300X of the AMD
Developer Cloud, and we thank AMD for the compute credits that covered them.
