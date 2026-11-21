# Stage B with the 5B-token MI300X bases: methods and verification note

Generated 2026-11-23 08:41 (host-local time, UTC+2). Exploratory analysis outside the registered study; the registered 0.5B-base stage B (results/stageB_summary.json, results/stageB_window_ci.json) is unchanged and is used only as the comparison.

## 1. Inputs

| Model | Base checkpoint (MI300X stage-2 final export, step 19,080, 5.00B tokens) | Size (bytes) | SHA-256 | Matches SHA256SUMS |
|---|---|---|---|---|
| moe_100m | mi300x\results\export\moe_100m_lt5b_final_slim.pt | 1,493,622,433 | 9687f679a520ec708719e114cf3309cf27898aba18c805b3bfb0b56321e23842 | True (entry ./export/moe_100m_lt5b_final_slim.pt of sync_20261122_211224/results/SHA256SUMS) |
| nestor_100m | mi300x\results\export\nestor_100m_lt5b_final_slim.pt | 1,510,336,192 | 3d934eea4c78676a85722d93ee99d9a9fdc72fbff5c6741326df4a1f559c8ebd | True (entry ./export/nestor_100m_lt5b_final_slim.pt of sync_20261122_211224/results/SHA256SUMS) |

Pins: stageB5b/root/ckpt_pins_5b.json written by the registered pins_check.py (make) with path, size and SHA-256 of both files and verified by `pins_check.py verify --full --require moe_100m,nestor_100m` at every chain start (logs/pins_verify.json). NESTOR_CKPT_PINS points to it; dense_100m has no pin, so run_continual.py and stageB_windows.py skip it (no dense run at 5B, as specified). No 'newest checkpoint' lookup is reachable: with NESTOR_CKPT_PINS set, run_continual.pretrained() and stageB_windows.base_ckpt() read only the pins file.

## 2. Code

Working root stageB5b/root. Every module of the stage-B import closure was copied from the file whose SHA-256 equals logs/after_B_code_sha256.json, the code record written at the end of the registered stage B (2026-11-14 00:38:45). Two root files changed after the registered stage B and were therefore taken from older copies: adapt_extras.py (stage-B version in phase5/) and weight_controls.py (stage-B version in .stage6/). The authors' package (repo/nestor, 154 code files) is byte-identical to the same record.

| File | Source | SHA-256 (= after_B record) |
|---|---|---|
| adapt_extras.py | phase5\adapt_extras.py | 69bd5bb265be1f79... |
| analyze_stageB.py | analyze_stageB.py | 3bbe60ef079edf6d... |
| compat.py | compat.py | 33a34c09b1d75180... |
| eval_ckpt.py | eval_ckpt.py | 6a610c2a69fc0b1c... |
| eval_windows.py | eval_windows.py | 0f909d1e23c2e1bd... |
| memguard.py | memguard.py | 3f0ba60f4ca94406... |
| pins_check.py | pins_check.py | f849b2a5f6f3b060... |
| run_continual.py | run_continual.py | a13ff3dd14c66387... (working copy after the one-line patch below: a9fe7e57c07b0e99...) |
| run_exp.py | run_exp.py | 6394d7426d7e62fb... |
| stageB_windows.py | stageB_windows.py | 06ac8da92342b95e... |
| subset_adapt.py | subset_adapt.py | 4b86df24add074b3... |
| weight_controls.py | .stage6\weight_controls.py | 473ff8c58542f7f3... |

One line differs from the stage-B-time code: run_continual.py's interpreter path. The registered file derives it from the root (HERE/.venv/...); the working root cannot hold the venv except through a junction, and a junctioned venv breaks Triton's MSVC build (realpath returns '\\?\Global\G:\...', cl.exe error C1083). The stage-B-time copy is kept as isolation/run_continual.py.stageBtime_copy.

```diff
--- run_continual.py (stage-B-time, a13ff3dd)
+++ stageB5b/root/run_continual.py
@@ -19,7 +19,7 @@
 HERE = os.path.dirname(os.path.abspath(__file__))
 os.chdir(HERE)
 sys.path.insert(0, os.path.join(HERE, "repo"))
-PY = os.path.join(HERE, ".venv", "nestor", "Scripts", "python.exe")
+PY = r".venv\nestor\Scripts\python.exe"  # stageB5b working copy: real venv path (a junctioned venv breaks Triton's cl.exe build via realpath)
 RES = os.path.join(HERE, "results", "continual.jsonl")
 os.makedirs("results", exist_ok=True)
 MODELS = ["dense_100m", "moe_100m", "nestor_100m"]
```

## 3. Environment and launch

Host: NVIDIA GeForce RTX 4080 SUPER, 617.42, 16376 MiB; Windows-10-10.0.19045-SP0; Python 3.12.16 (.venv/nestor), torch 2.14.1+cu130 13.0, Triton 3.9.0, numpy 2.5.4.

Launcher stageB5b/launch_stageB5b.ps1 reproduces chain6b.ps1 lines 52-75 (Root = working root): process priority BelowNormal (inherited by children); msvc_env.ps1; OMP/MKL/OPENBLAS/NUMEXPR/RAYON_NUM_THREADS=12; TORCHINDUCTOR_COMPILE_THREADS=1; NESTOR_VRAM_GUARD=1, NESTOR_VRAM_BUDGET_FRAC=0.90; MEM_FRAC=0.85; TEMP/TMP=root/.tmp; PYTHONSAFEPATH removed; PYTHONUNBUFFERED=1; PYTHONUTF8=1; WANDB_MODE=disabled; NESTOR_CKPT_PINS=root/ckpt_pins_5b.json. Steps as chain6b: pins verify, `run_continual.py B`, completeness check (26 keys, registered micro/ckpt, no OOM fallback; tools/check_stageB5b.py), `stageB_windows.py`, `analyze_stageB.py` (torch-free, conda Library/bin on PATH). run_continual.py sets the per-run variables itself (DCLM_* data/LR/init, NESTOR_FREEZE_ROUTERS=1, NESTOR_OUTPUT_ROOT, MEM_FRAC, DCLM_LOG_FREQ=5, DCLM_CKPT_FREQ=100000, activation-checkpoint flags) exactly as in the registered runs.

Infrastructure-only differences (no effect on the computation): (i) interpreter .venv/nestor/Scripts/python.exe and PYTHONPATH root;sitecustom;repo (the registered root put repo/ on sys.path through its own folder); (ii) data/ is a junction to the project's data/ folder (read only); (iii) fresh TRITON_CACHE_DIR / TORCHINDUCTOR_CACHE_DIR (stageB5b/tc, stageB5b/ic) instead of the project's caches; (iv) PYTHONPYCACHEPREFIX=stageB5b/pycache so no bytecode is written into the project tree; (v) VSLANG=1033: a first-time Triton build makes the localized link.exe print an OEM-code-page line that crashes run_continual.evaluate()'s UTF-8 capture (registered runs had a warm cache and never built); (vi) GPU-idle gate before the GPU steps.

Commands: `powershell -NoProfile -ExecutionPolicy Bypass -File stageB5b\launch_stageB5b.ps1 -IdleMaxW 60 -IdleSamples 4`; then `tools/stageB5b_window_ci.py` (window-bootstrap record), `tools/stageB5b_compare.py` (comparison table), `tools/isolation_snapshot.py snap/compare`.

## 4. Chain log (verbatim lines)

```
[stageB5b] 2026-11-23T00:34:54 ##### start (PID 34032); python stageB5b\root\.venv\nestor\Scripts\python.exe; OMP/MKL 12, compile threads 1, VRAM guard 1 @ 0.90, MEM_FRAC 0.85, priority BelowNormal, pins stageB5b\root\ckpt_pins_5b.json
[stageB5b] 2026-11-23T00:35:01 pins verified (size + sha256)
[stageB5b] 2026-11-23T00:35:01 GPU wait: memory.used 5904 MiB, util 4 %, consecutive idle samples 0/20
[stageB5b] 2026-11-23T00:40:03 GPU wait: memory.used 5857 MiB, util 88 %, consecutive idle samples 0/20
[stageB5b] 2026-11-23T00:45:04 GPU wait: memory.used 5855 MiB, util 3 %, consecutive idle samples 0/20
[stageB5b] 2026-11-23T00:50:05 GPU wait: memory.used 6064 MiB, util 10 %, consecutive idle samples 0/20
[stageB5b] 2026-11-23T00:55:06 GPU wait: memory.used 2019 MiB, util 38 %, consecutive idle samples 0/20
[stageB5b] 2026-11-23T01:00:07 GPU wait: memory.used 1831 MiB, util 11 %, consecutive idle samples 0/20
[stageB5b] 2026-11-23T01:05:08 GPU wait: memory.used 2484 MiB, util 26 %, consecutive idle samples 0/20
[stageB5b] 2026-11-23T01:10:09 GPU wait: memory.used 2441 MiB, util 14 %, consecutive idle samples 0/20
[stageB5b] 2026-11-23T01:15:10 GPU wait: memory.used 2277 MiB, util 19 %, consecutive idle samples 0/20
[stageB5b] 2026-11-23T01:20:11 GPU wait: memory.used 2505 MiB, util 13 %, consecutive idle samples 0/20
[stageB5b] 2026-11-23T01:39:14 ##### start (PID 49140); python stageB5b\root\.venv\nestor\Scripts\python.exe; OMP/MKL 12, compile threads 1, VRAM guard 1 @ 0.90, MEM_FRAC 0.85, priority BelowNormal, pins stageB5b\root\ckpt_pins_5b.json
[stageB5b] 2026-11-23T01:39:24 pins verified (size + sha256)
[stageB5b] 2026-11-23T01:39:24 GPU wait: memory.used 2416 MiB, util 31 %, power 16.75 W, consecutive idle samples 1/20
[stageB5b] 2026-11-23T01:44:10 GPU idle (no competing compute): 20 consecutive samples 15 s apart with memory.used <= 3000 MiB, power <= 60 W, util <= 100 % (last: 2403 MiB, 36 %, 18.29 W)
[stageB5b] 2026-11-23T01:44:10 GPU monitor PID 17864 (60 s)
[stageB5b] 2026-11-23T01:44:10 === stageB
[stageB5b] 2026-11-23T01:44:55 stageB exit 1
[stageB5b] 2026-11-23T01:44:55 GPU monitor stopped
[stageB5b] 2026-11-23T01:44:55 reproduction stage B failed
[stageB5b] 2026-11-23T02:10:56 ##### start (PID 15168); python .venv\nestor\Scripts\python.exe; OMP/MKL 12, compile threads 1, VRAM guard 1 @ 0.90, MEM_FRAC 0.85, priority BelowNormal, pins stageB5b\root\ckpt_pins_5b.json
[stageB5b] 2026-11-23T02:11:06 pins verified (size + sha256)
[stageB5b] 2026-11-23T02:11:06 GPU wait: memory.used 1628 MiB, util 16 %, power 11.05 W, consecutive idle samples 1/4
[stageB5b] 2026-11-23T02:11:51 GPU idle (no competing compute): 4 consecutive samples 15 s apart with memory.used <= 3000 MiB, power <= 60 W, util <= 100 % (last: 1633 MiB, 8 %, 11.32 W)
[stageB5b] 2026-11-23T02:11:51 GPU monitor PID 30972 (60 s)
[stageB5b] 2026-11-23T02:11:51 === stageB
[stageB5b] 2026-11-23T07:32:06 stageB exit 0
[stageB5b] 2026-11-23T07:32:06 --- stageB done: 26/26 stage-B results (2 models), registered micro/ckpt
[stageB5b] 2026-11-23T07:32:06 === stageB_windows
[stageB5b] 2026-11-23T08:38:56 stageB_windows exit 0
[stageB5b] 2026-11-23T08:38:56 --- stageB_windows done: per-window re-evaluation done
[stageB5b] 2026-11-23T08:38:56 === stageB_analyze
[stageB5b] 2026-11-23T08:38:57 stageB_analyze exit 0
[stageB5b] 2026-11-23T08:38:57 --- stageB_analyze done: stage-B tables written (working root)
[stageB5b] 2026-11-23T08:38:57 GPU monitor stopped
[stageB5b] 2026-11-23T08:38:57 ##### all steps done
```

## 5. Run times

| Adaptation | Configuration (driver log) | Training wall time (min) |
|---|---|---|
| moe_100m_adapt_pg19 | moe_100m steps=96 warmup=10 seq=4096 micro=2 accum=32 ckpt=False | 14.7 |
| nestor_100m_adapt_pg19 | nestor_100m steps=96 warmup=10 seq=4096 micro=4 accum=16 ckpt=True | 56.9 |
| moe_100m_adapt_owm | moe_100m steps=96 warmup=10 seq=4096 micro=2 accum=32 ckpt=False | 14.6 |
| nestor_100m_adapt_owm | nestor_100m steps=96 warmup=10 seq=4096 micro=4 accum=16 ckpt=True | 42.7 |
| moe_100m_adapt_algstack | moe_100m steps=96 warmup=10 seq=4096 micro=2 accum=32 ckpt=False | 14.7 |
| nestor_100m_adapt_algstack | nestor_100m steps=96 warmup=10 seq=4096 micro=4 accum=16 ckpt=True | 43.2 |
| moe_100m_adapt_fw2de | moe_100m steps=96 warmup=10 seq=4096 micro=2 accum=32 ckpt=False | 14.2 |
| nestor_100m_adapt_fw2de | nestor_100m steps=96 warmup=10 seq=4096 micro=4 accum=16 ckpt=True | 42.8 |

Before/after evaluations (2,000,000 tokens, fp32): MoE 13 runs, median 1.4 min; NESTOR 13 runs, median 4.5 min.

| Window re-evaluation (stageB_windows/<exp>/<tag>) | Seconds |
|---|---|
| moe_100m\adapt_algstack | 150 |
| moe_100m\adapt_fw2de | 150 |
| moe_100m\adapt_owm | 150 |
| moe_100m\adapt_pg19 | 151 |
| moe_100m\base | 347 |
| nestor_100m\adapt_algstack | 466 |
| nestor_100m\adapt_fw2de | 622 |
| nestor_100m\adapt_owm | 461 |
| nestor_100m\adapt_pg19 | 446 |
| nestor_100m\base | 1067 |

GPU monitor (nvidia-smi every 60 s, 388 samples, 2026/11/23 02:11:52.012 to 2026/11/23 08:38:55.861): memory.used max 12721 MiB, median 11853 MiB; power max 237 W.

## 6. Isolation evidence

Snapshot before (316 files: results/continual.jsonl, results/stageB_*.json, the 12 registered outputs/continual/*adapt* run folders, stageB_windows/, the stage-B logs, ckpt_pins.json, the source code files, repo/nestor, the data bins, sitecustom, the 5B bases and SHA256SUMS; size + mtime for all, SHA-256 for all files up to 64 MiB and for the two bases) vs after (316 files): added 0, removed 0, changed 0; identical = True (294 files compared by SHA-256). Records: stageB5b/isolation/snapshot_before.json, snapshot_after.json, isolation_compare.json.

## 7. Headline numbers (window-based, 95% window-bootstrap CIs)

- Mean forgetting at 5B: MoE 0.1927 [0.1904, 0.1951], NESTOR 0.2114 [0.2090, 0.2139]; NESTOR-MoE +0.0187 [+0.0178, +0.0196] = +9.7% [+9.2, +10.2] of MoE.
- Mean gain at 5B: MoE 0.4504 [0.4443, 0.4565], NESTOR 0.4559 [0.4500, 0.4619].
- Registered 0.5B bases, same windows and resamples: NESTOR-MoE forgetting +7.4% [+6.4, +8.3] of MoE.

Single adaptation run per cell; the CIs cover window sampling only (no seed replication).

## 8. Incidents, deviations from the plan and additional checks

1. GPU not idle at the start. The first nvidia-smi check (00:20 local) showed 5,830-6,064 MiB in use, 83-88 % utilization and about 220-231 W from a process that could not be identified: nvidia-smi listed no processes (WDDM), per-process GPU counters were not readable, no torch process of this work existed at that time, no other job of this project was using the local GPU and no project folder was being written; its identity and location are unknown. Nothing was started. The load ended at about 00:52 (chain log above). On this display-attached GPU the desktop baseline afterwards was 1.6-2.5 GB, 11-18 W with 3-45 % 'utilization', so the launcher's first idle rule (util <= 10 %) could never pass; it was replaced by 'memory.used <= 3,000 MiB and power <= 60 W' (no competing compute), sustained 20 samples x 15 s (attempt at 01:39) and 4 samples x 15 s for the final start (02:11, right after a manual 2-minute check: median 15.7 W).
2. First chain attempt failed (01:44:10-01:44:55, before any training; one evaluation subprocess only). With the venv reached through a junction, Triton's first build of its CUDA helper (fresh Triton cache) passed '\\?\Global\G:\...' paths to cl.exe (C1083), and the localized cl/link output in the OEM code page made run_continual.evaluate()'s UTF-8 capture raise UnicodeDecodeError (p.stdout None). Nothing was recorded (no results file existed yet). Fixes: interpreter and repo by real paths (one-line patch of run_continual.py, launcher), VSLANG=1033. Smoke tests in stageB5b/dryrun (10-window MoE eval, CE 3.2709; 2-step MoE m2 training from the 5B base, peak 9.1691 GiB alloc as in the registered runs) warmed the new Triton/inductor caches; a 2-step NESTOR smoke run was stopped during its compile to start the real chain early.
3. Recipe identity at the job-config level: for each of the 8 runs the trainer's full config.json (375 fields MoE, 471 NESTOR) was compared with the registered run's: exactly 5 fields differ, all paths: experiment.jobs[0].resume_model_checkpoint, experiment.jobs[0].train_dataset.data_path, experiment.output_root, job.resume_model_checkpoint, job.train_dataset.data_path (init checkpoint = the pinned 5B base; data path = the same file through the data junction; output root = the working root). Record: stageB5b/isolation/config_diffs_vs_registered.json. The train logs show 'Loaded 205/205 weights' (MoE) and 'Loaded 859/859 weights' (NESTOR) from the pinned exports and the same router freeze as the registered runs (MoE 28 router parameters, 0.63M of 373.4M elements, 161/189 trainable; NESTOR 145, 1.32M of 377.5M, 590/735).
4. Training wall time vs the registered runs (min): moe_100m pg19 14.7 vs 17.3; nestor_100m pg19 56.9 vs 52.0; moe_100m owm 14.6 vs 14.2; nestor_100m owm 42.7 vs 41.8; moe_100m algstack 14.7 vs 14.1; nestor_100m algstack 43.2 vs 43.4; moe_100m fw2de 14.2 vs 15.4; nestor_100m fw2de 42.8 vs 43.7. The first NESTOR run includes the one-time compile into the empty inductor cache and a slower stretch (29.4 vs 25.6 s/step registered); the other runs match the registered speed (MoE about 8.6 s/step, NESTOR 25.4 s/step).
5. GPU sharing during the run: the 60-s monitor (388 samples) peaks at 12,721 MiB, i.e. own process (NESTOR peak reservation 10.47 GiB) plus the desktop baseline; no sign of a competing compute job. VRAM guard and OOM fallback never fired (driver log: no OOM/FAILED line; tools/check_stageB5b.py: 26/26 keys, no problems).
6. Window identity: the 5B window files carry the same 500 window start offsets and token hashes as the registered 0.5B files for dclm09 and all four target sets (asserted by tools/stageB5b_window_ci.py; record key windows.identical_to_registered_0p5B). The script first recomputes the registered results/stageB_window_ci.json from the registered window files (128 values, 0 differ at 1e-12) and then uses the very same resample index arrays for 5B, so model-vs-model and 0.5B-vs-5B comparisons are paired by window.
7. Gain definitions: the window-based gain uses the evaluation half of each target test bin (registered convention of stageB_window_ci.json); run_continual's full evaluation uses the first 2,000,000 tokens of each test bin (registered convention of stageB_summary.json). At 5B the NESTOR-MoE mean-gain difference is small and set-dependent: +0.0055 [+0.0041, +0.0070] (window, eval halves) vs -0.0014 (full evaluation, point).
8. Not done / out of scope: no dense model at 5B (as specified); single adaptation run per cell (no seed replication); the registered paper/release trees were not touched.
