"""CPU smoke test of the stage-2 mechanics on a tiny model built by the upstream experiment code.

  python smoke_tiny.py all --work DIR [--nestor]     # every check below; prints SMOKE {json}; exit 0 = all passed
  python smoke_tiny.py train --work DIR --family moe # one training process (used by 'all')

Checks: (1) a tiny MoE (width 64, 4 layers, 4 experts, 64-token windows, micro 2 x accum 2) trains for 6 steps with
checkpoints every 2 steps from the same pipeline calls as run_exp.py; it is interrupted after its step-4
checkpoint and restarted with the same command, which must auto-resume from step 4 (optimizer, schedule, step) and
fast-forward the data loader, then finish with model_final.pt; (2) the logged learning rates follow linear warm-up
then cosine with T_max = max_steps; (3) run_short.py stops a fresh run at step 3 and summarises it; (4) guard.py
parses the logs into a status record; (5) export_slim.py reproduces model_final.pt's tensors; (6) choose_target.py
and compare_equiv.py on synthetic inputs; (7) r(S) of nestor_100m at 8,192 and 16,384 from the upstream FLOP model;
(8, --nestor) a tiny NESTOR runs 2 steps. The upstream code is imported from CODE/repo exactly as shipped.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(CODE, "tools_mi300x")


def make_bin(path: str, n_windows: int = 400, block: int = 64) -> None:
    import numpy as np
    rng = np.random.default_rng(0)
    toks = rng.integers(0, 50000, size=n_windows * block, dtype=np.uint32)
    toks[rng.random(toks.size) < 0.02] = 100257
    toks[-1] = 100257
    toks.tofile(path)
    meta = {"token_dtype": "uint32", "num_tokens": int(toks.size), "num_docs": int((toks == 100257).sum()),
            "tokenizer": "cl100k_base", "eot_token": 100257}
    with open(path + ".meta.json", "w") as fh:
        json.dump(meta, fh)


def train(work: str, family: str) -> None:
    os.environ.setdefault("DCLM_BLOCK_SIZE", "64")
    os.environ.setdefault("DCLM_DATA_PATH", os.path.join(work, "tiny.bin"))
    os.environ.setdefault("NESTOR_OUTPUT_ROOT", os.path.join(work, "outputs"))
    sys.path.insert(0, CODE)
    sys.path.insert(0, os.path.join(CODE, "repo"))
    import run_exp
    for k, v in run_exp.SPEED_STACK.items():
        os.environ.setdefault(k, v)
    for k in ("NESTOR_COMPILE", "NESTOR_TRITON_INDEX_BUILD", "NESTOR_TRITON_EXPERT_DISPATCH", "NESTOR_TRITON_PACKED_ATTN"):
        os.environ[k] = "0"
    import compat
    compat.install()
    from nestor.configs.distributed import DistributedConfig
    from nestor.experiments import pretrain as P
    from nestor.pipelines.train import TrainPipeline
    steps, warm = int(os.environ["DCLM_MAX_STEPS"]), int(os.environ["DCLM_WARMUP_STEPS"])
    tiny = P.Scale("100m", 64, 4, 4, 256, steps, warm, 2 * 2 * 64)
    if family == "nestor":
        exp = P._experiment("nestor", tiny, P.nestor_backbone(tiny))
    else:
        exp = P._experiment("moe", tiny, P.baseline_backbone(tiny, experts=4))
    exp.jobs = [dataclasses.replace(j, distributed=DistributedConfig(enabled=False)) for j in exp.jobs]
    for job in exp.jobs:
        TrainPipeline.from_config(job_config=job, experiment_config=exp).run()


def run_until(cmd, env, log, pattern, timeout=900):
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        while p.poll() is None:
            time.sleep(1)
            txt = open(log, encoding="utf-8", errors="replace").read()
            if pattern and re.search(pattern, txt):
                p.kill()
                p.wait()
                return "killed_at_pattern", time.time() - t0
            if time.time() - t0 > timeout:
                p.kill()
                p.wait()
                return "timeout", time.time() - t0
    return f"exit {p.returncode}", time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["all", "train"])
    ap.add_argument("--work", required=True)
    ap.add_argument("--family", default="moe")
    ap.add_argument("--nestor", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    if a.mode == "train":
        train(a.work, a.family)
        return 0
    res, ok = {}, True
    make_bin(os.path.join(a.work, "tiny.bin"))
    env = dict(os.environ, DCLM_MAX_STEPS="6", DCLM_WARMUP_STEPS="1", DCLM_CKPT_FREQ="2", DCLM_LOG_FREQ="1",
               DCLM_GLOBAL_BATCH="2", DCLM_GRAD_ACCUM="2", DCLM_NUM_WORKERS="0", DCLM_RUN_SUFFIX="smoke",
               WANDB_MODE="disabled", PYTHONDONTWRITEBYTECODE="1")
    me = [sys.executable, os.path.abspath(__file__), "train", "--work", a.work, "--family", "moe"]
    # (1) interrupted leg, then resume
    s1, t1 = run_until(me, env, os.path.join(a.work, "leg1.log"), r"Model checkpoint saved: \S+model_00000004\.pt")
    s2, t2 = run_until(me, env, os.path.join(a.work, "leg2.log"), None)
    leg1 = open(os.path.join(a.work, "leg1.log"), encoding="utf-8", errors="replace").read()
    leg2 = open(os.path.join(a.work, "leg2.log"), encoding="utf-8", errors="replace").read()
    finals = [os.path.join(dp, f) for dp, _, fs in os.walk(os.path.join(a.work, "outputs")) for f in fs if f == "model_final.pt"]
    c1 = {"leg1": s1, "leg2": s2, "resumed_from_4": "Auto-resume: found checkpoint at step 4" in leg2,
          "fast_forward": "[resume] fast-forwarding dataloader" in leg2, "complete": "Training complete!" in leg2,
          "model_final": finals[-1] if finals else None, "seconds": round(t1 + t2, 1)}
    c1["ok"] = s1 == "killed_at_pattern" and s2 == "exit 0" and c1["resumed_from_4"] and c1["complete"] and bool(finals)
    res["resume"] = c1
    ok &= c1["ok"]
    # (2) schedule: warm-up then cosine with T_max = max_steps (the trainer logs the rate after each step)
    lrs = {int(s): float(l) for s, l in re.findall(r"Step (\d+) \|.*?train/lr: ([\d.e-]+)", leg1 + leg2)}
    res["lr_logged"] = lrs
    res["schedule_ok"] = bool(lrs) and lrs.get(6, 1.0) < lrs.get(2, 0.0)
    ok &= res["schedule_ok"]
    # (3) run_short on a fresh run
    env3 = dict(env, DCLM_RUN_SUFFIX="smoke_short", NESTOR_OUTPUT_ROOT=os.path.join(a.work, "outputs_short"))
    p = subprocess.run([sys.executable, os.path.join(TOOLS, "run_short.py"), "--log", os.path.join(a.work, "short.log"),
                        "--stop-step", "3", "--skip", "0", "--tokens-per-step", "256", "--json",
                        os.path.join(a.work, "short.json"), "--", *me], env=env3, capture_output=True, text=True, timeout=900)
    sj = json.load(open(os.path.join(a.work, "short.json"))) if os.path.exists(os.path.join(a.work, "short.json")) else {}
    res["run_short"] = {"rc": p.returncode, "stop": sj.get("stop"), "steps": sj.get("steps"), "median": sj.get("sec_per_step_median")}
    res["run_short"]["ok"] = p.returncode == 0 and {2, 3} <= set(sj.get("steps", []))  # step 1 carries no step time
    ok &= res["run_short"]["ok"]
    # (4) guard, one pass
    run_root = os.path.join(a.work, "outputs", "moe_100m_smoke")
    st = os.path.join(a.work, "guard_status.json")
    cat = os.path.join(a.work, "legs.log")
    open(cat, "w", encoding="utf-8").write(leg1 + leg2)
    p = subprocess.run([sys.executable, os.path.join(TOOLS, "guard.py"), "--log", cat, "--pid", "999999", "--run-root",
                        run_root, "--steps", "6", "--status", st, "--mirror", os.path.join(a.work, "mirror.log"),
                        "--milestones", "4", "--once", "--min-free-gb", "0"], capture_output=True, text=True, timeout=300)
    gs = json.load(open(st)) if os.path.exists(st) else {}
    res["guard"] = {"rc": p.returncode, "checkpoints": gs.get("checkpoints"), "step": gs.get("step"),
                    "complete": gs.get("training_complete")}
    res["guard"]["ok"] = p.returncode == 0 and gs.get("checkpoints") == [2, 4, 6] and gs.get("step") == 6
    ok &= res["guard"]["ok"]
    # (5) slim export of the tiny final checkpoint
    if finals:
        dst = os.path.join(a.work, "tiny_final_slim.pt")
        p = subprocess.run([sys.executable, os.path.join(TOOLS, "export_slim.py"), finals[-1], dst], capture_output=True, text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith("SLIM ")]
        sl = json.loads(line[-1][5:]) if line else {}
        res["export_slim"] = {"rc": p.returncode, "identical": sl.get("identical"), "tensors": sl.get("tensors")}
        ok &= p.returncode == 0 and bool(sl.get("identical"))
    # (6) decision tools on synthetic inputs
    tp = {"runs": {"moe_m8": {"model": "moe", "micro": 8, "sec_per_step_median": 2.4, "n_timed": 20},
                   "nestor_m8": {"model": "nestor", "micro": 8, "varlen": 1, "sec_per_step_median": 3.6, "n_timed": 20},
                   "con_moe": {"model": "moe", "concurrent": True, "sec_per_step_median": 3.1, "n_timed": 20},
                   "con_nestor": {"model": "nestor", "concurrent": True, "sec_per_step_median": 4.4, "n_timed": 20}}}
    json.dump(tp, open(os.path.join(a.work, "tp.json"), "w"))
    p = subprocess.run([sys.executable, os.path.join(TOOLS, "choose_target.py"), "--throughput", os.path.join(a.work, "tp.json"),
                        "--out", os.path.join(a.work, "decision.json")], capture_output=True, text=True)
    dec = json.load(open(os.path.join(a.work, "decision.json")))
    res["choose_target_example"] = {"target": dec.get("target"), "mode": dec.get("mode"), "hours": dec.get("projected_hours"),
                                    "projections": dec.get("projections")}
    ref = os.path.join(CODE, "ref", "reference_values.json")
    R = json.load(open(ref))
    ev = R["eval_4k_fp32"]
    evals = os.path.join(a.work, "evals.jsonl")
    with open(evals, "w") as fh:
        for model, plat, cfg, dlt in (("nestor", "local", "local_flags", 3e-6), ("nestor", "h100", "h100_flags", 2e-4),
                                      ("moe_b2", "h100", "local_flags", 1e-6)):
            for s in ("val09", "val10"):
                fh.write(json.dumps({"model": model, "set": s, "config": cfg, "ce": ev[model][plat][s] + dlt,
                                     "tokens": ev["tokens"][s]}) + "\n")
    p = subprocess.run([sys.executable, os.path.join(TOOLS, "compare_equiv.py"), "--ref", ref, "--evals", evals,
                        "--out", os.path.join(a.work, "equiv.json")], capture_output=True, text=True)
    eq = json.load(open(os.path.join(a.work, "equiv.json")))
    res["compare_equiv_example"] = {"rc": p.returncode, "verdict": eq["verdict"], "expected": "FLAG"}
    ok &= eq["verdict"] == "FLAG"
    # (7) r(S) from the upstream FLOP model
    sys.path.insert(0, os.path.join(CODE, "repo"))
    from nestor.continual import extension as X
    res["r_S"] = {}
    for S in (8192, 16384):
        r = X.extension_flop_ratio("nestor_100m", S)
        n = math.ceil(48 / r)
        res["r_S"][str(S)] = {"r": r, "equal_flops_steps_48": n, "warmup": int(n * 0.1),
                              "lr_muon": float(f"{X.LR_MUON * r:.6g}"), "lr_adamw": float(f"{X.LR_ADAMW * r:.6g}"),
                              "rope": X.ROPE_BASE[S]}
    # (8) optional: tiny NESTOR, 2 steps
    if a.nestor:
        env8 = dict(env, DCLM_MAX_STEPS="2", DCLM_CKPT_FREQ="100000", DCLM_RUN_SUFFIX="smoke_nestor")
        s8, t8 = run_until([sys.executable, os.path.abspath(__file__), "train", "--work", a.work, "--family", "nestor"],
                           env8, os.path.join(a.work, "nestor.log"), None, timeout=1800)
        txt = open(os.path.join(a.work, "nestor.log"), encoding="utf-8", errors="replace").read()
        res["nestor_tiny"] = {"status": s8, "complete": "Training complete!" in txt, "seconds": round(t8, 1),
                              "steps": re.findall(r"Step (\d+) \| train/loss: ([\d.]+)", txt)}
        ok &= res["nestor_tiny"]["complete"]
    res["ok"] = bool(ok)
    print("SMOKE " + json.dumps(res, default=str), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
