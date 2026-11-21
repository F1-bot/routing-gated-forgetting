"""Progress, checkpoint and budget guard for one stage-2 trainer (adapted from the project's guard_b15s44.py).

  python guard.py --log LOG --pid PID --run-root OUT/<run name> --steps N --stop-by EPOCH --status STATUS.json
                  --mirror MIRROR.log --milestones 1908,3816,7632 [--export-dir DIR] [--reserve 600]
                  [--min-free-gb 150] [--keep-last 2] [--poll 30]

Every poll: the train log is copied atomically to --mirror (so a sync can read progress), the logged steps are
parsed, and a status JSON is written (step, loss, lr, median sec_per_step of the last 100 logged steps, ETA,
projected finish, deadline, checkpoints seen, milestones exported, free disk).
Checkpoints: each "Model checkpoint saved: .../model_<8 digits>.pt" line is recorded once the trainer has written it
(the line is logged after torch.save returns). A milestone checkpoint gets a slim export (export_slim.py, CPU, lowest
priority) into --export-dir. When free space at the run root falls below --min-free-gb, step checkpoints that are
neither milestones nor among the newest --keep-last are deleted (never model_final.pt, never a milestone).
Budget: after each new step checkpoint N the finish time is projected as now + (steps - N) x sps x 1.005 + reserve;
if it is later than --stop-by the trainer's process group gets SIGTERM, so the run stops on checkpoint N and stays
resumable. A hard backstop stops it once stop_by - reserve has passed. The deadline can be moved while the job
runs by writing an epoch value into <status>.stop_by.
Legs: stage2_pretrain.sh appends every attempt to the same log after a "=== leg start" line; projections and the
non-finite check use only the newest leg, so a restarted run is never judged by checkpoints of an earlier attempt.
Non-finite loss: a logged "train/loss: nan|inf" in the newest leg stops the trainer (SIGTERM, no budget marker, so
the driver may restart it once), and after the trainer has exited every step checkpoint newer than the last finite
logged step is renamed to *.pt.nonfinite; the authors' auto-resume only considers model_[0-9]*.pt, so the restart
continues from the newest checkpoint written before the loss became non-finite.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SAVED = re.compile(r"Model checkpoint saved: (\S+)")
STEP = re.compile(r"Step (\d+) \| train/loss: ([\d.]+).*?train/lr: ([\d.e-]+).*?train/sec_per_step: ([\d.]+)")
NONFINITE = re.compile(r"Step (\d+) \| train/loss: ([-+]?(?:nan|inf))", re.IGNORECASE)
LEG = "=== leg start"


def utc(t=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t if t is not None else time.time()))


def say(msg):
    print(f"[guard {utc()}] {msg}", flush=True)


def atomic_copy(src, dst):
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    shutil.copyfile(src, dst + ".tmp")
    os.replace(dst + ".tmp", dst)


def alive(pid):
    if os.name == "nt":  # local tests only: os.kill(pid, 0) is not a probe on Windows
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return True


def stop_group(pid, reason, status_path):
    say("BUDGET_STOP " + reason)
    with open(status_path + ".BUDGET_STOP", "w") as fh:
        fh.write(utc() + " " + reason + "\n")
    signal_trainer(pid)


def signal_trainer(pid):
    # The trainer is started with setsid, so it leads its own process group (with its data-loader workers). Never
    # signal a group the trainer does not lead: that group would contain the driver script and the other trainer.
    try:
        if os.getpgid(pid) == pid:
            os.killpg(pid, signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)
    except (OSError, AttributeError):  # AttributeError: os.getpgid does not exist on Windows (local tests)
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


def quarantine_after(run_root, last_ok):
    moved = []
    for q in glob.glob(os.path.join(run_root, "*", "checkpoints", "model_[0-9]*.pt")):
        n = int(re.search(r"model_(\d{8})", os.path.basename(q)).group(1))
        if n > last_ok:
            os.replace(q, q + ".nonfinite")
            moved.append(q)
    return sorted(moved)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--stop-by", type=float, default=0.0)
    ap.add_argument("--reserve", type=float, default=600.0)
    ap.add_argument("--status", required=True)
    ap.add_argument("--mirror", required=True)
    ap.add_argument("--milestones", default="")
    ap.add_argument("--export-dir", default=None)
    ap.add_argument("--min-free-gb", type=float, default=150.0)
    ap.add_argument("--keep-last", type=int, default=2)
    ap.add_argument("--poll", type=float, default=30.0)
    ap.add_argument("--once", action="store_true", help="one pass, then exit (tests)")
    a = ap.parse_args()
    milestones = {int(x) for x in a.milestones.split(",") if x.strip()}
    stop_by, stopped, seen, exported, nonfinite = a.stop_by, False, {}, {}, None
    if os.path.exists(a.status):
        try:
            old = json.load(open(a.status))
            exported = {int(k): v for k, v in old.get("milestones_exported", {}).items()}
        except Exception:  # noqa: BLE001
            pass
    exports = []
    say(f"start: pid {a.pid}, steps {a.steps}, stop_by {utc(stop_by) if stop_by else 'off'}, milestones {sorted(milestones)}")
    while True:
        running = alive(a.pid)
        try:
            v = float(open(a.status + ".stop_by").read().strip())
            if v != stop_by:
                say(f"stop_by override -> {utc(v)}")
                stop_by = v
        except (OSError, ValueError):
            pass
        try:
            txt = open(a.log, encoding="utf-8", errors="replace").read()
        except FileNotFoundError:
            txt = ""
        if txt:
            try:
                atomic_copy(a.log, a.mirror)
            except OSError as e:
                say(f"log mirror failed: {e}")
        leg_at = txt.rfind(LEG)
        leg = txt[leg_at:] if leg_at >= 0 else txt
        leg_saved = set(SAVED.findall(leg))
        rows = [(int(s), float(l), float(lr), float(sps)) for s, l, lr, sps in STEP.findall(txt)]
        sps_vals = [r[3] for r in rows][-100:]
        sps = statistics.median(sps_vals) if sps_vals else None
        for p in SAVED.findall(txt):
            m = re.search(r"model_(\d{8})\.pt$", p)
            if not m or p in seen:
                continue
            n = int(m.group(1))
            seen[p] = n
            say(f"checkpoint step {n}: {p}")
            if n in milestones and n not in exported and a.export_dir and os.path.exists(p):
                dst = os.path.join(a.export_dir, f"{os.path.basename(a.run_root)}_step{n:08d}_slim.pt")
                cmd = (["nice", "-n", "19"] if shutil.which("nice") else []) + [
                    sys.executable, os.path.join(HERE, "export_slim.py"), p, dst, "--json", dst + ".json"]
                exports.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
                exported[n] = dst
                say(f"milestone {n}: slim export started -> {dst}")
            if stop_by > 0 and sps and n < a.steps and not stopped and nonfinite is None and p in leg_saved:
                t_done = time.time() + (a.steps - n) * sps * 1.005 + a.reserve
                say(f"projection at step {n}: {sps:.3f} s/step -> finish {utc(t_done)}; deadline {utc(stop_by)}")
                if t_done > stop_by:
                    stop_group(a.pid, f"step {n}: projected finish {utc(t_done)} > deadline {utc(stop_by)}", a.status)
                    stopped = True
        bad = NONFINITE.search(leg)
        if bad and nonfinite is None and not stopped:
            nstep = int(bad.group(1))
            finite_before = [r[0] for r in rows if r[0] < nstep]
            last_ok = max(finite_before) if finite_before else -1
            say(f"NONFINITE training loss ({bad.group(2)}) at step {nstep}; last finite logged step {last_ok}; stopping the trainer")
            signal_trainer(a.pid)
            t_wait = time.time()
            while alive(a.pid) and time.time() - t_wait < 300:
                time.sleep(2)
            moved = quarantine_after(a.run_root, last_ok)
            say(f"quarantined {len(moved)} checkpoint(s) newer than step {last_ok}: {moved}")
            nonfinite = {"step": nstep, "value": bad.group(2), "last_finite_step": last_ok, "quarantined": moved,
                         "utc": utc()}
            running = alive(a.pid)
        if stop_by > 0 and running and not stopped and nonfinite is None and time.time() > stop_by - a.reserve:
            stop_group(a.pid, f"hard backstop at {utc()}", a.status)
            stopped = True
        free_gb = shutil.disk_usage(a.run_root if os.path.exists(a.run_root) else "/").free / 1e9
        if free_gb < a.min_free_gb:
            ck = sorted(glob.glob(os.path.join(a.run_root, "*", "checkpoints", "model_[0-9]*.pt")),
                        key=lambda q: int(re.search(r"model_(\d{8})", q).group(1)))
            keep = set(ck[-a.keep_last:])
            for q in ck:
                n = int(re.search(r"model_(\d{8})", q).group(1))
                if q in keep or n in milestones:
                    continue
                os.remove(q)
                say(f"pruned {q} (free {free_gb:.0f} GB < {a.min_free_gb:.0f} GB)")
        last = rows[-1] if rows else None
        status = {"utc": utc(), "pid": a.pid, "running": running, "steps_total": a.steps,
                  "step": last[0] if last else None, "loss": last[1] if last else None, "lr": last[2] if last else None,
                  "sec_per_step_median_last100": sps,
                  "eta_utc": utc(time.time() + (a.steps - last[0]) * sps) if (last and sps) else None,
                  "deadline_utc": utc(stop_by) if stop_by else None, "budget_stop": stopped,
                  "checkpoints": sorted(seen.values()), "milestones_exported": {str(k): v for k, v in exported.items()},
                  "training_complete": "Training complete!" in txt, "free_gb": round(free_gb, 1),
                  "nonfinite": nonfinite, "leg_offset": leg_at}
        with open(a.status + ".tmp", "w") as fh:
            json.dump(status, fh, indent=1)
        os.replace(a.status + ".tmp", a.status)
        if not running or a.once:
            for e in exports:
                e.wait()
            say("trainer exited" if not running else "single pass done")
            break
        time.sleep(a.poll)
    return 0


if __name__ == "__main__":
    sys.exit(main())
