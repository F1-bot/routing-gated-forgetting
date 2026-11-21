# MI300X post-final work: per-window evaluations and stage C from the 5B bases

Exploratory extension on the rented MI300X droplet, outside the registered study. One seed per model, single runs. Values are read from the result files named in each section.

## 1. What ran, and when (UTC)

| Step | Script | Start | End | Wall (h) | GPU |
|---|---|---|---|---|---|
| self-test eval_windows vs eval_ckpt | `/rgf/state/selftest_windows.sh` | 2026-11-22T22:23:47Z | 2026-11-22T22:24:35Z | 0.013 | yes |
| item 1 + item 3 (stage-1): 26 evaluations, 3 lanes | `run_windows.sh pre` | 2026-11-22T22:24:53Z | 2026-11-22T23:14:12Z | 0.822 | yes |
| item 2: stage C5b, MoE (2 runs + evals) | `run_stageC5b.sh (ctxext_mi300x.py)` | 2026-11-22T23:14:20Z | 2026-11-22T23:37:56Z | 0.393 | yes |
| item 2: stage C5b, NESTOR (4 runs + evals) | `run_stageC5b.sh (ctxext_mi300x.py)` | 2026-11-22T23:37:56Z | 2026-11-23T01:07:40Z | 1.496 | yes |
| item 2: slim exports of the 6 new models | `export_slim.py` | 2026-11-23T01:07:40Z | 2026-11-23T01:08:22Z | 0.012 | no (CPU) |
| item 3 (new models): 6 evaluations, 3 lanes | `run_windows.sh longctx_c5b` | 2026-11-23T01:08:28Z | 2026-11-23T01:14:18Z | 0.097 | yes |
| protected-file manifest after + compare | `manifest_protected.py` | 2026-11-23T01:14:18Z | 2026-11-23T01:14:27Z | 0.003 | no (CPU) |
| item 4: SHA256SUMS rebuilt | `find | sort -z | xargs -0 sha256sum` | 2026-11-23T01:17:37Z | 2026-11-23T01:18:00Z | 0.006 | no (CPU) |

GPU time used by this work: **2.821 h** on the single MI300X (sum of the GPU rows; span 2026-11-22T22:23:47Z to 2026-11-23T01:14:18Z = 2.842 h). All GPU work finished at **2026-11-23T01:14:18Z**, 4 h 46 min before the 2026-11-23T06:00Z guard; the GPU is idle since. Billing runs from t0 2026-11-21T12:30:00Z until the droplet is destroyed: 36.74 h had elapsed at the end of the GPU work. The self-test end time is an upper bound (the time its completion was observed). The stage-C cap (3.5 h from the start of the stage-C script, earliest of that and 05:30Z) was 02:44:20Z and was not reached.

## 2. Code

New files only; no existing file was modified. Copies are in `results/postfinal_code/` (sha256 from `results/SHA256SUMS`).

| File | sha256 | Role |
|---|---|---|
| `eval_windows.py` | `705d53026c2677e67f88a19c7c61bee7510e2fb6b2f182836114fda70459679a` | per-window evaluator (tools_mi300x/) |
| `check_windows.py` | `8a2f772680e39e25238da484aa5ac0bbf625780cd53d48871689dc5a3d4c7384` | assembles windows_<group>.jsonl and acceptance_<group>.json (tools_mi300x/) |
| `run_windows.sh` | `78ace6ff5578b5d704ccb0af443a597a7d5a22945b16a560f00c83652bec3fae` | evaluation runner, groups stage2 / longctx_stage1 / longctx_c5b / pre (/rgf/state/) |
| `run_stageC5b.sh` | `f5c5adccf7cc9393235e36542a1f39e54c8514afa50cf5e77d7e1a555a834d48` | stage C from the 5B bases with isolation checks and slim exports (/rgf/state/) |
| `c5b_dry_check.py` | `a226a90ed5935e7c78b82f29d43ce38a7cdeefd953ba546d6838e98607caec25` | pre-training dry check of pins, run roots and logs (/rgf/state/) |
| `manifest_protected.py` | `1c5f879c2302271944c2b163bd1f05867586de5f06756a9fdfa00c26539f5296` | hash/mtime manifest of protected files and comparison (/rgf/state/) |
| `run_postfinal.sh` | `766c3abffe0020d03df557dee524a212e8641a59fcb4b288e524c15c3fc7b98e` | chain of the steps (/rgf/state/) |
| `selftest_windows.sh` | `01e29edfc7e40911f631b64d24b6300060311ca97599f236b11f4b834e2da545` | self-test of eval_windows.py against eval_ckpt.py (/rgf/state/) |
| `pins_c5b_moe.json` | `fae50f312ca99595ac21c1411e882e156ddceaa46f0088a44615dcdd82c897e2` | pin file, MoE 5B final export |
| `pins_c5b_nestor.json` | `baae72fcba0c490cb5abd1254f7dedb1f572d6fc2deeaa262d1b1f986d497832` | pin file, NESTOR 5B final export |

`eval_windows.py` is `eval_ckpt.py` plus per-window bookkeeping: it keeps the summed cross-entropy and the predicted-token count of every window. Model loading (`load_experiment_checkpoint` with the `run_exp.SPEED_STACK` defaults, `NESTOR_COMPILE=0`), windowing (non-overlapping `DclmTokenDataset` windows, the first ceil(max_tokens / 4,095); with `--first-per-doc` the first S tokens of the first 200 documents of at least S tokens), batch size 1, the fp32 forward and the summation order are those of `eval_ckpt.py`, and `sys.path` is set as for `eval_ckpt.py`. Self-test before the runs (`results/windows/selftest/`, logs `results/logs/windows/selftest_*`): totals bit-identical to `eval_ckpt.py` for the MoE and NESTOR 5B finals on 10 val10 windows (3.4446049154838216 and 3.424025607638889) and for the stage-1 MoE 8,192 export on 3 long documents (5.925523726498596).

Environments reproduce the original evaluations. 4k sets: the environment that `scripts/final_eval.sh` gives `tools_mi300x/eval_run.py --config local_flags` (DCLM_ROPE_BASE, DCLM_BLOCK_SIZE, DCLM_DATA_PATH, DCLM_INIT_CHECKPOINT and DCLM_RUN_SUFFIX removed; varlen, packed and Triton-packed attention off; NESTOR_PROJECT_ROOT and cwd = code tree). Long context: the environment of `run_continual.evaluate` inside the stage-C driver (DCLM_BLOCK_SIZE = S, DCLM_ROPE_BASE = ROPE_BASE[S] = 500,000 at 8,192 and 1,000,000 at 16,384, the same attention flags off, DCLM_NUM_WORKERS = 0, and no NESTOR_GATHERED_CAP_BUCKET, which run_continual sets only for training).

## 3. Commands

One chain inside the `rgf` container, started on the droplet host:

```
tmux new-window -d -t rgf -n postfinal "docker exec rgf bash /rgf/state/run_postfinal.sh 2>&1 | tee -a /rgf/results/logs/postfinal.log"
```

`run_postfinal.sh` runs in order: `run_windows.sh pre --deadline 2026-11-23T06:00:00Z` (20 stage-2 and 6 stage-1 evaluations, 3 lanes as in final_eval.sh), `run_stageC5b.sh --cap-h 3.5 --deadline 2026-11-23T05:30:00Z`, `run_windows.sh longctx_c5b --deadline 2026-11-23T06:00:00Z`, `manifest_protected.py snap after` and `manifest_protected.py compare before after` (the `before` snapshot was taken at 22:23:21Z to 22:23:30Z, before any GPU work). Per evaluation (`run_windows.sh`):

```
# 4k, stage-2 exports (val09: --max-tokens 10000000 on /rgf/data/dclm/dclm_val.bin; val10: 5000000 on dclm_val10.bin)
cd /rgf/code/rgf_code && env -u DCLM_ROPE_BASE -u DCLM_BLOCK_SIZE -u DCLM_DATA_PATH -u DCLM_INIT_CHECKPOINT -u DCLM_RUN_SUFFIX \
    NESTOR_PROJECT_ROOT=/rgf/code/rgf_code NESTOR_GATHERED_VARLEN=0 NESTOR_ATTN_PACKED_VARLEN=0 NESTOR_TRITON_PACKED_ATTN=0 \
    python3 tools_mi300x/eval_windows.py <moe_100m|nestor_100m> /rgf/results/export/<export>.pt /rgf/data/dclm/dclm_val.bin \
    --block 4096 --max-tokens 10000000 --out /rgf/results/windows/parts/stage2__<export>__val09.json
# long context, S in {8192, 16384}; ROPE_BASE[S] read from nestor.continual.extension
cd /rgf/code/rgf_code && env -u DCLM_DATA_PATH -u DCLM_INIT_CHECKPOINT -u DCLM_RUN_SUFFIX -u NESTOR_GATHERED_CAP_BUCKET \
    DCLM_NUM_WORKERS=0 NESTOR_GATHERED_VARLEN=0 NESTOR_ATTN_PACKED_VARLEN=0 NESTOR_TRITON_PACKED_ATTN=0 DCLM_BLOCK_SIZE=S DCLM_ROPE_BASE=ROPE_BASE[S] \
    python3 tools_mi300x/eval_windows.py <exp> <slim export> /rgf/code/rgf_code/data/longctx/dclm_longdoc_geS_val.bin \
    --block S --max-tokens 2000000 --first-per-doc --docs 200 --out /rgf/results/windows/parts/<group>__<export>.json
```

Stage C from the 5B bases (`run_stageC5b.sh`): the stage-1 driver `scripts/stage1_ctxext.sh` in sequential mode with the same recipe (run_continual.stage_c: 48 steps x 1,048,576 tokens at equal tokens; NESTOR also equal FLOPs on new documents with ceil(48 / r(S)) steps and both peak learning rates x r(S); warm-up int(0.1 x steps); RoPE base 5e5 / 1e6; NESTOR_GATHERED_CAP_BUCKET = S / 32; corpora data/longctx/dclm_longdoc_ge{S}_train.bin; then the chunked-head evaluator):

```
export RGF_CODE=/rgf/code/rgf_code_c5b; . $RGF_CODE/scripts/common.sh; export DCLM_NUM_WORKERS=0; cd $RGF_CODE
timeout -k 120 <seconds left> env NESTOR_GATHERED_VARLEN=0 NESTOR_ATTN_PACKED_VARLEN=0 NESTOR_TRITON_PACKED_ATTN=0 \
    python3 tools_mi300x/ctxext_mi300x.py --pins /rgf/state/pins_c5b_moe.json --micro4k 8 \
    --res /rgf/results/stageC5b_mi300x_moe.jsonl --chunked-res /rgf/results/stageC5b_mi300x_moe_chunked.jsonl
# then the same with pins_c5b_nestor.json and stageC5b_mi300x_nestor*.jsonl (attention flags = RGF_VARLEN_OK = 0)
nice -n 10 python3 tools_mi300x/export_slim.py <run root>/.../checkpoints/model_final.pt \
    /rgf/results/export_stageC5b/<run, _100m_ -> _100m_lt5b_>_final_slim.pt --json <same>.json
( cd /rgf/results && find . -type f ! -name SHA256SUMS ! -name '*.tmp' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS )
```

Pins: `/rgf/results/export/moe_100m_lt5b_final_slim.pt` (sha256 9687f679a520...) and `/rgf/results/export/nestor_100m_lt5b_final_slim.pt` (sha256 3d934eea4c78...), both checked against `results/SHA256SUMS` before training.

## 4. Isolation of stage C

In the code tree, `outputs -> /rgf/outputs`, `logs -> /rgf/results/logs` and `results -> /rgf/results` are symbolic links. A plain `cp -a` copy would therefore have trained into the stage-1 run roots. It would also have overwritten the stage-1 run logs (opened with mode 'w') and appended to `continual_driver.log`. The trainer's auto-resume (newest checkpoint under the run root, preferred over DCLM_INIT_CHECKPOINT) would then have continued the stage-1 models. The copy `/rgf/code/rgf_code_c5b` was made with tar, excluding those three links, with `outputs -> /rgf/outputs_c5b` and `logs -> /rgf/results/logs/stageC5b` (both new and empty) and no `results` link. Before training, `run_stageC5b.sh` checked (log `results/logs/stageC5b/stageC5b_20261122_231412.log`):

- both pin hashes equal their `results/SHA256SUMS` entries;
- both links resolve as intended and there is no `results` link;
- `/rgf/outputs_c5b` is empty and no `stageC5b_mi300x_*.jsonl` exists yet;
- the copy passes `CODE_SHA256SUMS` (240 files);
- NESTOR_PROJECT_ROOT is the copy and no PYTHONPATH entry is in the original tree;
- for each model, a dry run of the copy's `run_continual` (`c5b_dry_check.py`): the pin resolves to the 5B export, the other models are skipped, all six planned run roots are under `/rgf/outputs_c5b` and the run logs under `results/logs/stageC5b`, and none of them exists yet.

The trainer log of the first MoE run and of the first NESTOR run shows `Initialising weights from /rgf/results/export/<model>_100m_lt5b_final_slim.pt (non-strict)` (205/205 and 859/859 weights). The other four runs' logs were not parsed line by line (see section 9). Each of those runs had a new, empty run root, and the export sidecars name the new run roots as their sources. Their CE values (about 3.37 to 3.41) are far from the stage-1 values (4.63 to 4.81).

Protected files ([protected_compare_before_after.json](../mi300x/stageC5b_checks/protected_compare_before_after.json)): 307 files hashed before and after: 0 changed, 0 missing, 0 added. 84 files of `/rgf/outputs/stage2` compared by size and mtime: 0 changed, 0 missing. Unchanged = **True**. Covered: every file under `/rgf/outputs/continual` (the six stage-1 run directories), `results/export`, `results/export_stage1` and the original code tree, plus `stageC_mi300x_*.jsonl`, `evals_stage2.jsonl`, `summary_mi300x.*` and the stage-1 logs.

## 5. Acceptance checks

### Stage-2 exports at 4,096 (reference `evals_stage2.jsonl`)

20/20 pass (tolerance 1e-06); max |window mean - recorded| = 8.88e-16; missing: none. File [acceptance_stage2.json](../mi300x/windows/acceptance_stage2.json).

| Model | Step | Set | Windows | Tokens | Recorded CE | Mean of window CE | abs diff | Sum-based CE bit-identical | Pass |
|---|---|---|---|---|---|---|---|---|---|
| moe | 1908 | val09 | 2443 | 10,004,085 | 4.729966459 | 4.729966459 | 0.0e+00 | True | True |
| moe | 1908 | val10 | 1222 | 5,004,090 | 4.768191374 | 4.768191374 | 0.0e+00 | True | True |
| moe | 3816 | val09 | 2443 | 10,004,085 | 4.115297050 | 4.115297050 | 0.0e+00 | True | True |
| moe | 3816 | val10 | 1222 | 5,004,090 | 4.154159311 | 4.154159311 | 8.9e-16 | True | True |
| moe | 7632 | val09 | 2443 | 10,004,085 | 3.809109686 | 3.809109686 | 0.0e+00 | True | True |
| moe | 7632 | val10 | 1222 | 5,004,090 | 3.857180708 | 3.857180708 | 0.0e+00 | True | True |
| moe | 11448 | val09 | 2443 | 10,004,085 | 3.656253751 | 3.656253751 | 0.0e+00 | True | True |
| moe | 11448 | val10 | 1222 | 5,004,090 | 3.715036861 | 3.715036861 | 4.4e-16 | True | True |
| moe | 19080 | val09 | 2443 | 10,004,085 | 3.387632924 | 3.387632924 | 4.4e-16 | True | True |
| moe | 19080 | val10 | 1222 | 5,004,090 | 3.462376132 | 3.462376132 | 0.0e+00 | True | True |
| nestor | 1908 | val09 | 2443 | 10,004,085 | 4.830408074 | 4.830408074 | 0.0e+00 | True | True |
| nestor | 1908 | val10 | 1222 | 5,004,090 | 4.868756382 | 4.868756382 | 0.0e+00 | True | True |
| nestor | 3816 | val09 | 2443 | 10,004,085 | 4.103946587 | 4.103946587 | 0.0e+00 | True | True |
| nestor | 3816 | val10 | 1222 | 5,004,090 | 4.141510522 | 4.141510522 | 0.0e+00 | True | True |
| nestor | 7632 | val09 | 2443 | 10,004,085 | 3.769170943 | 3.769170943 | 4.4e-16 | True | True |
| nestor | 7632 | val10 | 1222 | 5,004,090 | 3.819827010 | 3.819827010 | 4.4e-16 | True | True |
| nestor | 11448 | val09 | 2443 | 10,004,085 | 3.612518323 | 3.612518323 | 0.0e+00 | True | True |
| nestor | 11448 | val10 | 1222 | 5,004,090 | 3.672223703 | 3.672223703 | 0.0e+00 | True | True |
| nestor | 19080 | val09 | 2443 | 10,004,085 | 3.358067038 | 3.358067038 | 0.0e+00 | True | True |
| nestor | 19080 | val10 | 1222 | 5,004,090 | 3.433459542 | 3.433459542 | 0.0e+00 | True | True |

### Stage-1 models at S (reference `stageC_mi300x_*.jsonl`, evaluated on the full checkpoints)

6/6 pass (tolerance 1e-06); max |window mean - recorded| = 0.00e+00; missing: none. File [acceptance_longctx_stage1.json](../mi300x/windows/acceptance_longctx_stage1.json).

| Model | S | Setting | Step | Windows | Recorded CE | Mean of window CE | abs diff | Chunked CE (recorded) | Export source = recorded ckpt | Tensor-identical | Pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| moe_100m | 8192 | equal_tokens | 48 | 200 | 4.634760922 | 4.634760922 | 0.0e+00 | 4.634760932 | True | True | True |
| moe_100m | 16384 | equal_tokens | 48 | 200 | 4.625941388 | 4.625941388 | 0.0e+00 | 4.625941396 | True | True | True |
| nestor_100m | 8192 | equal_flops_new | 52 | 200 | 4.805046469 | 4.805046469 | 0.0e+00 | 4.805046447 | True | True | True |
| nestor_100m | 8192 | equal_tokens | 48 | 200 | 4.807534679 | 4.807534679 | 0.0e+00 | 4.807534697 | True | True | True |
| nestor_100m | 16384 | equal_flops_new | 54 | 200 | 4.808366083 | 4.808366083 | 0.0e+00 | 4.808366078 | True | True | True |
| nestor_100m | 16384 | equal_tokens | 48 | 200 | 4.812464875 | 4.812464875 | 0.0e+00 | 4.812464855 | True | True | True |

### Stage-C5b models at S (reference `stageC5b_mi300x_*.jsonl`, evaluated on the full checkpoints)

6/6 pass (tolerance 1e-06); max |window mean - recorded| = 4.44e-16; missing: none. File [acceptance_longctx_c5b.json](../mi300x/windows/acceptance_longctx_c5b.json).

| Model | S | Setting | Step | Windows | Recorded CE | Mean of window CE | abs diff | Chunked CE (recorded) | Export source = recorded ckpt | Tensor-identical | Pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| moe_100m | 8192 | equal_tokens | 48 | 200 | 3.398711501 | 3.398711501 | 0.0e+00 | 3.398711510 | True | True | True |
| moe_100m | 16384 | equal_tokens | 48 | 200 | 3.405890392 | 3.405890392 | 0.0e+00 | 3.405890388 | True | True | True |
| nestor_100m | 8192 | equal_flops_new | 52 | 200 | 3.374285264 | 3.374285264 | 0.0e+00 | 3.374285245 | True | True | True |
| nestor_100m | 8192 | equal_tokens | 48 | 200 | 3.376458664 | 3.376458664 | 0.0e+00 | 3.376458666 | True | True | True |
| nestor_100m | 16384 | equal_flops_new | 54 | 200 | 3.381502512 | 3.381502512 | 0.0e+00 | 3.381502514 | True | True | True |
| nestor_100m | 16384 | equal_tokens | 48 | 200 | 3.385954853 | 3.385954853 | 4.4e-16 | 3.385954862 | True | True | True |

The window sets are identical across models within each evaluation set (same `window_start` arrays: 2,443 val09 and 1,222 val10 windows, 200 documents at 8,192 and 200 at 16,384), so per-window differences between models are paired. The stage-1 and stage-C5b rows also show that each slim export reproduces its full checkpoint, since the references were evaluated on the full `model_final.pt`.

## 6. Stage C from the 5B bases: results

Held-out CE on the first S tokens of 200 documents of at least S tokens (fp32, RoPE base of the run), from `eval_ckpt.py` on the full checkpoint ([stageC5b_mi300x_moe.jsonl](../mi300x/stageC5b_mi300x_moe.jsonl), [stageC5b_mi300x_nestor.jsonl](../mi300x/stageC5b_mi300x_nestor.jsonl)) and from the chunked-head evaluator ([stageC5b_mi300x_moe_chunked.jsonl](../mi300x/stageC5b_mi300x_moe_chunked.jsonl), [stageC5b_mi300x_nestor_chunked.jsonl](../mi300x/stageC5b_mi300x_nestor_chunked.jsonl)). Stage 1 (from the 0.5B bases) is shown for reference.

| Model | S | Setting | Steps | r(S) | CE, 5B base | CE chunked, 5B base | CE, 0.5B base (stage 1) |
|---|---|---|---|---|---|---|---|
| moe_100m | 8192 | equal_tokens | 48 | 1.0000 | 3.398712 | 3.398712 | 4.634761 |
| moe_100m | 16384 | equal_tokens | 48 | 1.0000 | 3.405890 | 3.405890 | 4.625941 |
| nestor_100m | 8192 | equal_tokens | 48 | 1.0000 | 3.376459 | 3.376459 | 4.807535 |
| nestor_100m | 8192 | equal_flops_new | 52 | 0.9402 | 3.374285 | 3.374285 | 4.805046 |
| nestor_100m | 16384 | equal_tokens | 48 | 1.0000 | 3.385955 | 3.385955 | 4.812465 |
| nestor_100m | 16384 | equal_flops_new | 54 | 0.8952 | 3.381503 | 3.381503 | 4.808366 |

- S = 8,192, equal tokens: NESTOR - MoE = -0.0223 nats from the 5B bases (+0.1728 from the 0.5B bases).
- S = 16,384, equal tokens: NESTOR - MoE = -0.0199 nats from the 5B bases (+0.1865 from the 0.5B bases).

These are single runs per cell. The 8,192 and 16,384 evaluation sets differ, so values compare across models within one S, not across S. Run logs are in `results/logs/stageC5b/`.

## 7. Slim exports of the new models

| Export (results/export_stageC5b/) | Bytes | Step | Tensors | Tensor-identical to source | Source (full checkpoint) |
|---|---|---|---|---|---|
| `moe_100m_lt5b_ext16384_equal_tokens_m2_final_slim.pt` | 1,493,630,076 | 48 | 205 | True | `/rgf/code/rgf_code_c5b/outputs/continual/moe_100m_ext16384_equal_tokens_m2/moe_100m_ext16384_equal_tokens/20261122_232322__moe_100m_ext16384_equal_tokens_train/checkpoints/model_final.pt` |
| `moe_100m_lt5b_ext8192_equal_tokens_m4_final_slim.pt` | 1,493,629,865 | 48 | 205 | True | `/rgf/code/rgf_code_c5b/outputs/continual/moe_100m_ext8192_equal_tokens_m4/moe_100m_ext8192_equal_tokens/20261122_231426__moe_100m_ext8192_equal_tokens_train/checkpoints/model_final.pt` |
| `nestor_100m_lt5b_ext16384_equal_flops_new_m2_final_slim.pt` | 1,510,368,412 | 54 | 859 | True | `/rgf/code/rgf_code_c5b/outputs/continual/nestor_100m_ext16384_equal_flops_new_m2/nestor_100m_ext16384_equal_flops_new/20261123_003518__nestor_100m_ext16384_equal_flops_new_train/checkpoints/model_final.pt` |
| `nestor_100m_lt5b_ext16384_equal_tokens_m2_final_slim.pt` | 1,510,365,817 | 48 | 859 | True | `/rgf/code/rgf_code_c5b/outputs/continual/nestor_100m_ext16384_equal_tokens_m2/nestor_100m_ext16384_equal_tokens/20261123_001340__nestor_100m_ext16384_equal_tokens_train/checkpoints/model_final.pt` |
| `nestor_100m_lt5b_ext8192_equal_flops_new_m4_final_slim.pt` | 1,510,367,547 | 52 | 859 | True | `/rgf/code/rgf_code_c5b/outputs/continual/nestor_100m_ext8192_equal_flops_new_m4/nestor_100m_ext8192_equal_flops_new/20261122_235523__nestor_100m_ext8192_equal_flops_new_train/checkpoints/model_final.pt` |
| `nestor_100m_lt5b_ext8192_equal_tokens_m4_final_slim.pt` | 1,510,364,952 | 48 | 859 | True | `/rgf/code/rgf_code_c5b/outputs/continual/nestor_100m_ext8192_equal_tokens_m4/nestor_100m_ext8192_equal_tokens/20261122_233802__nestor_100m_ext8192_equal_tokens_train/checkpoints/model_final.pt` |

Export names carry `_lt5b_`, so they differ from the stage-1 exports in `results/export_stage1/`. This matters because sync_back.ps1 flattens every .pt under results into one local folder by file name.

## 8. Hash list and copy-back

`results/SHA256SUMS` was rebuilt at 2026-11-23T01:18:00Z with final_eval.sh's command: 319 entries, sha256 dfbb99576b8ad133a098bf174035cfcc6ffb478cfec8a547e6d85ff74ad1831c. The previous list (178 entries, sha256 d84cdbb65e02eb18..., as in the local snapshot sync_20261122_211224) is kept as `results/stageC5b_checks/SHA256SUMS_before_postfinal`. Compared with it: 141 entries added, 0 removed, 2 changed. The changed ones are `./logs/chain12.log`, `./logs/final_eval_20261122_195344.log`: their last lines were written after final_eval.sh built the old list, so the new list records their final content.

To copy, run in Windows PowerShell with the EN keyboard layout: `powershell -NoProfile -ExecutionPolicy Bypass -File mi300x\scripts\sync_back.ps1 -WithCheckpoints`. It unpacks every non-.pt file into a new `results\sync_<UTC stamp>\` folder and downloads the .pt files that are not yet local into `results\export\`:

- 12 new .pt files: 6 in `export_stageC5b/` (this work, 9.03 GB) and 6 in `export_stage1/` (written at 21:54Z to 21:55Z after the old list, 9.03 GB). The 10 stage-2 exports are already local and are skipped by hash.
- 129 new non-.pt files: `windows/` (32 part files, 3 combined JSONL, 3 acceptance files, 3 self-test files), `stageC5b_mi300x_{moe,nestor}{,_chunked}.jsonl`, the 12 export sidecars (6 in `export_stageC5b/`, 6 in `export_stage1/`), `stageC5b_checks/` (manifests before/after, comparison, old hash list), `postfinal_code/`, and logs (`logs/windows/`, `logs/stageC5b/`, `postfinal.log`, `selftest_windows.log`, `manifest_protected.log`, `sha256sums_postfinal.log`, 3 GPU monitor CSVs, and `export_stage1.log`).
- An expected MISMATCH line for `logs/sha256sums_postfinal.log`: its final line was appended after the list was built.

Not under results, so not copied: the six full stage-C5b checkpoints with optimizer state in `/rgf/outputs_c5b/continual/` (only needed to continue training) and the isolated code copy `/rgf/code/rgf_code_c5b`.

## 9. Notes and deviations

- A safety check of the software that runs the analysis steps blocked one local post-processing step; it was not retried. The step would have (1) concatenated the 6 local long-context part files of the new models into `windows_longctx_c5b.jsonl` and compared its sha256 with the droplet file (df244dc1849225b5...), (2) parsed the six stage-C5b trainer logs (median seconds per step, last logged loss, the `Initialising weights` lines, any `Auto-resume` lines) and the driver log (training minutes per run), and (3) written two helper JSON inputs for this note. Consequences: this note has no per-run training statistics; the per-window file of the 6 new models exists on the droplet (`results/windows/windows_longctx_c5b.jsonl`, listed in SHA256SUMS) and comes back with sync_back.ps1, but this note was written without it. Its acceptance summary was available.
- The stage-C chunked-head evaluations (`*_chunked.jsonl`) ran inside the stage-C driver as in stage 1.
- New files were added to the droplet's original code tree (`tools_mi300x/eval_windows.py`, `tools_mi300x/check_windows.py`) and to `/rgf/state/`. Both tools are also present, byte-identical, in the copy. Nothing was deleted or overwritten apart from the planned rebuild of `results/SHA256SUMS` and the two pin files of this work.

## Files

- [windows_stage2.jsonl](../mi300x/windows/windows_stage2.jsonl)
- [windows_longctx_stage1.jsonl](../mi300x/windows/windows_longctx_stage1.jsonl)
- [stageC5b_mi300x_moe.jsonl](../mi300x/stageC5b_mi300x_moe.jsonl)
- [stageC5b_mi300x_nestor.jsonl](../mi300x/stageC5b_mi300x_nestor.jsonl)
- [stageC5b_mi300x_moe_chunked.jsonl](../mi300x/stageC5b_mi300x_moe_chunked.jsonl)
- [stageC5b_mi300x_nestor_chunked.jsonl](../mi300x/stageC5b_mi300x_nestor_chunked.jsonl)
- [acceptance_stage2.json](../mi300x/windows/acceptance_stage2.json)
- [acceptance_longctx_stage1.json](../mi300x/windows/acceptance_longctx_stage1.json)
- [acceptance_longctx_c5b.json](../mi300x/windows/acceptance_longctx_c5b.json)
- [protected_compare_before_after.json](../mi300x/stageC5b_checks/protected_compare_before_after.json)
