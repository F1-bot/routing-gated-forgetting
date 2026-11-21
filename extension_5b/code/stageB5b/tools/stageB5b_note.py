"""Methods / verification note for the 5B-base stage-B repeat; every value is read from the run's files."""
import csv, glob, json, os, re, sys, time
W = r"stageB5b"; WR = os.path.join(W, "root"); R = r"."
out = sys.argv[1]
if os.path.exists(out): sys.exit(f"refusing to overwrite {out}")
J = lambda p: json.load(open(p, encoding="utf-8-sig"))
base = J(os.path.join(W, "isolation", "base_info.json"))
pins = J(os.path.join(WR, "ckpt_pins_5b.json"))["pins"]
copies = J(os.path.join(W, "isolation", "code_copies.json"))
envv = J(os.path.join(W, "isolation", "env_versions.json"))
iso = J(os.path.join(W, "isolation", "isolation_compare.json"))
ci = J(os.path.join(R, "results", "stageB5b_window_ci.json"))
diff = open(os.path.join(W, "isolation", "run_continual_patch.diff"), encoding="utf-8").read()
chain = open(os.path.join(WR, "logs", "stageB5b_chain.log"), encoding="utf-8-sig", errors="replace").read().splitlines()
drv = open(os.path.join(WR, "logs", "continual_driver.log"), encoding="utf-8", errors="replace").read().splitlines()
run_start = [i for i, l in enumerate(drv) if "=== stage B ===" in l][-1]
drv_run = drv[run_start:]
trains = [(m.group(1), float(m.group(2))) for l in drv_run for m in [re.search(r"train (\S+) done in ([0-9.]+) min", l)] if m]
cfgs = [l.split("] ", 1)[1] for l in drv_run if re.search(r"train \S+: ", l)]
def ts(l): return time.mktime(time.strptime(l.split()[1] + " " + l.split()[2], "%Y-%m-%d %H:%M:%S"))
evals = []
prev = ts(drv_run[0])
for l in drv_run:
    if "train " in l and ("done in" in l or ": " in l): prev = ts(l); continue
    m = re.search(r"(B\|[^:\s]+): ce=", l)
    if m:
        t = ts(l); evals.append((m.group(1), t - prev)); prev = t
win = []
for d in sorted(glob.glob(os.path.join(WR, "stageB_windows", "*", "*", "DONE"))):
    dd = J(d); win.append((os.path.relpath(os.path.dirname(d), os.path.join(WR, "stageB_windows")), dd["seconds"]))
mons = [m for m in sorted(glob.glob(os.path.join(WR, "logs", "gpu_monitor_*.csv"))) if os.path.basename(m) >= "gpu_monitor_20261123_0211"]
mon = []
for m in mons:
    with open(m, encoding="utf-8", errors="replace") as fh:
        rows = [r for r in csv.reader(fh)][1:]
    for r in rows:
        try: mon.append((r[0].strip(), float(r[1].split()[0]), float(r[2].split()[0]), float(r[3].split()[0])))
        except Exception: pass
L = []
A = L.append
A("# Stage B with the 5B-token MI300X bases: methods and verification note")
A("")
A(f"Generated {time.strftime('%Y-%m-%d %H:%M')} (host-local time, UTC+2). Exploratory analysis outside the registered study; the registered 0.5B-base stage B (results/stageB_summary.json, results/stageB_window_ci.json) is unchanged and is used only as the comparison.")
A("")
A("## 1. Inputs")
A("")
A("| Model | Base checkpoint (MI300X stage-2 final export, step 19,080, 5.00B tokens) | Size (bytes) | SHA-256 | Matches SHA256SUMS |")
A("|---|---|---|---|---|")
for exp, n in (("moe_100m", "moe_100m_lt5b_final_slim.pt"), ("nestor_100m", "nestor_100m_lt5b_final_slim.pt")):
    b = base[n]
    A(f"| {exp} | {b['path']} | {b['size']:,} | {b['sha256']} | {b['match']} (entry ./export/{n} of sync_20261122_211224/results/SHA256SUMS) |")
A("")
A("Pins: stageB5b/root/ckpt_pins_5b.json written by the registered pins_check.py (make) with path, size and SHA-256 of both files and verified by `pins_check.py verify --full --require moe_100m,nestor_100m` at every chain start (logs/pins_verify.json). NESTOR_CKPT_PINS points to it; dense_100m has no pin, so run_continual.py and stageB_windows.py skip it (no dense run at 5B, as specified). No 'newest checkpoint' lookup is reachable: with NESTOR_CKPT_PINS set, run_continual.pretrained() and stageB_windows.base_ckpt() read only the pins file.")
A("")
A("## 2. Code")
A("")
A("Working root stageB5b/root. Every module of the stage-B import closure was copied from the file whose SHA-256 equals logs/after_B_code_sha256.json, the code record written at the end of the registered stage B (2026-11-14 00:38:45). Two root files changed after the registered stage B and were therefore taken from older copies: adapt_extras.py (stage-B version in phase5/) and weight_controls.py (stage-B version in .stage6/). The authors' package (repo/nestor, 154 code files) is byte-identical to the same record.")
A("")
A("| File | Source | SHA-256 (= after_B record) |")
A("|---|---|---|")
for k, v in sorted(copies.items()):
    extra = f" (working copy after the one-line patch below: {v['working_copy_sha256_after_patch'][:16]}...)" if v.get('working_copy_sha256_after_patch') else ""
    A(f"| {k} | {v['source']} | {v['sha256'][:16]}...{extra} |")
A("")
A("One line differs from the stage-B-time code: run_continual.py's interpreter path. The registered file derives it from the root (HERE/.venv/...); the working root cannot hold the venv except through a junction, and a junctioned venv breaks Triton's MSVC build (realpath returns '\\\\?\\Global\\G:\\...', cl.exe error C1083). The stage-B-time copy is kept as isolation/run_continual.py.stageBtime_copy.")
A("")
A("```diff")
A(diff.strip())
A("```")
A("")
A("## 3. Environment and launch")
A("")
A(f"Host: {envv['gpu']}; {envv['platform']}; Python {envv['python']} (.venv/nestor), torch {envv['torch_cuda']}, Triton {envv['triton']}, numpy {envv['numpy']}.")
A("")
A("Launcher stageB5b/launch_stageB5b.ps1 reproduces chain6b.ps1 lines 52-75 (Root = working root): process priority BelowNormal (inherited by children); msvc_env.ps1; OMP/MKL/OPENBLAS/NUMEXPR/RAYON_NUM_THREADS=12; TORCHINDUCTOR_COMPILE_THREADS=1; NESTOR_VRAM_GUARD=1, NESTOR_VRAM_BUDGET_FRAC=0.90; MEM_FRAC=0.85; TEMP/TMP=root/.tmp; PYTHONSAFEPATH removed; PYTHONUNBUFFERED=1; PYTHONUTF8=1; WANDB_MODE=disabled; NESTOR_CKPT_PINS=root/ckpt_pins_5b.json. Steps as chain6b: pins verify, `run_continual.py B`, completeness check (26 keys, registered micro/ckpt, no OOM fallback; tools/check_stageB5b.py), `stageB_windows.py`, `analyze_stageB.py` (torch-free, conda Library/bin on PATH). run_continual.py sets the per-run variables itself (DCLM_* data/LR/init, NESTOR_FREEZE_ROUTERS=1, NESTOR_OUTPUT_ROOT, MEM_FRAC, DCLM_LOG_FREQ=5, DCLM_CKPT_FREQ=100000, activation-checkpoint flags) exactly as in the registered runs.")
A("")
A("Infrastructure-only differences (no effect on the computation): (i) interpreter .venv/nestor/Scripts/python.exe and PYTHONPATH root;sitecustom;repo (the registered root put repo/ on sys.path through its own folder); (ii) data/ is a junction to the project's data/ folder (read only); (iii) fresh TRITON_CACHE_DIR / TORCHINDUCTOR_CACHE_DIR (stageB5b/tc, stageB5b/ic) instead of the project's caches; (iv) PYTHONPYCACHEPREFIX=stageB5b/pycache so no bytecode is written into the project tree; (v) VSLANG=1033: a first-time Triton build makes the localized link.exe print an OEM-code-page line that crashes run_continual.evaluate()'s UTF-8 capture (registered runs had a warm cache and never built); (vi) GPU-idle gate before the GPU steps.")
A("")
A("Commands: `powershell -NoProfile -ExecutionPolicy Bypass -File stageB5b\\launch_stageB5b.ps1 -IdleMaxW 60 -IdleSamples 4`; then `tools/stageB5b_window_ci.py` (window-bootstrap record), `tools/stageB5b_compare.py` (comparison table), `tools/isolation_snapshot.py snap/compare`.")
A("")
A("## 4. Chain log (verbatim lines)")
A("")
A("```")
L.extend(chain)
A("```")
A("")
A("## 5. Run times")
A("")
A("| Adaptation | Configuration (driver log) | Training wall time (min) |")
A("|---|---|---|")
for (name, mins), cfg in zip(trains, [c for c in cfgs]):
    A(f"| {name} | {cfg.split(': ', 1)[1]} | {mins:.1f} |")
A("")
ev_m = [s for k, s in evals if "|moe_100m|" in k]; ev_n = [s for k, s in evals if "|nestor_100m|" in k]
A(f"Before/after evaluations (2,000,000 tokens, fp32): MoE {len(ev_m)} runs, median {sorted(ev_m)[len(ev_m)//2]/60:.1f} min; NESTOR {len(ev_n)} runs, median {sorted(ev_n)[len(ev_n)//2]/60:.1f} min.")
A("")
A("| Window re-evaluation (stageB_windows/<exp>/<tag>) | Seconds |")
A("|---|---|")
for k, s in win:
    A(f"| {k} | {s:.0f} |")
A("")
if mon:
    A(f"GPU monitor (nvidia-smi every 60 s, {len(mon)} samples, {mon[0][0]} to {mon[-1][0]}): memory.used max {max(m[1] for m in mon):.0f} MiB, median {sorted(m[1] for m in mon)[len(mon)//2]:.0f} MiB; power max {max(m[3] for m in mon):.0f} W.")
    A("")
A("## 6. Isolation evidence")
A("")
A(f"Snapshot before ({iso['files_before']} files: results/continual.jsonl, results/stageB_*.json, the 12 registered outputs/continual/*adapt* run folders, stageB_windows/, the stage-B logs, ckpt_pins.json, the source code files, repo/nestor, the data bins, sitecustom, the 5B bases and SHA256SUMS; size + mtime for all, SHA-256 for all files up to 64 MiB and for the two bases) vs after ({iso['files_after']} files): added {len(iso['added'])}, removed {len(iso['removed'])}, changed {len(iso['changed'])}; identical = {iso['identical']} ({iso['hashed_compared']} files compared by SHA-256). Records: stageB5b/isolation/snapshot_before.json, snapshot_after.json, isolation_compare.json.")
A("")
A("## 7. Headline numbers (window-based, 95% window-bootstrap CIs)")
A("")
pm = ci["per_model"]; dv = ci["differences_vs_moe"]["nestor_100m"]; pc = ci["pct_of_moe"]
f = lambda v: f"{v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}]"
A(f"- Mean forgetting at 5B: MoE {f(pm['moe_100m']['mean_forgetting'])}, NESTOR {f(pm['nestor_100m']['mean_forgetting'])}; NESTOR-MoE {dv['mean_forgetting'][0]:+.4f} [{dv['mean_forgetting'][1]:+.4f}, {dv['mean_forgetting'][2]:+.4f}] = {pc['forgetting']['mean'][0]:+.1f}% [{pc['forgetting']['mean'][1]:+.1f}, {pc['forgetting']['mean'][2]:+.1f}] of MoE.")
A(f"- Mean gain at 5B: MoE {f(pm['moe_100m']['mean_gain'])}, NESTOR {f(pm['nestor_100m']['mean_gain'])}.")
x05 = ci["registered_0p5B_extras"]["pct_of_moe"]["forgetting"]["mean"]
A(f"- Registered 0.5B bases, same windows and resamples: NESTOR-MoE forgetting {x05[0]:+.1f}% [{x05[1]:+.1f}, {x05[2]:+.1f}] of MoE.")
A("")
A("Single adaptation run per cell; the CIs cover window sampling only (no seed replication).")
with open(out, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(L) + "\n")
print("written", out)
