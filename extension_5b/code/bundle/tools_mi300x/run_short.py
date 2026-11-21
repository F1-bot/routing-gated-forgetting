"""Run a training command until "Step N |" appears in its log, then stop it and summarise the log.

  python run_short.py --log LOG --stop-step N [--timeout 2400] [--skip 5] [--json OUT] -- CMD ...

The command's stdout and stderr go to LOG. After the stop step is logged the process group gets SIGTERM (SIGKILL
30 s later). The summary holds every logged step (loss, lr, sec_per_step, peak allocated / reserved memory), the
median sec_per_step over the logged steps after the first --skip of them, tokens per second at 262,144 tokens per
optimizer step (override with --tokens-per-step), and flags for out-of-memory errors and tracebacks.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time

STEP = re.compile(r"Step (\d+) \| train/loss: ([\d.]+).*?train/lr: ([\d.e-]+).*?train/sec_per_step: ([\d.]+)"
                  r"(?:.*?train/mem_peak_alloc_gib: ([\d.]+))?(?:.*?train/mem_peak_reserved_gib: ([\d.]+))?")


def summarise(txt: str, skip: int, tokens_per_step: int) -> dict:
    rows = [(int(a), float(b), float(c), float(d), float(e) if e else None, float(f) if f else None)
            for a, b, c, d, e, f in STEP.findall(txt)]
    sps = [r[3] for r in rows[skip:]] or [r[3] for r in rows]
    med = statistics.median(sps) if sps else None
    return {"steps": [r[0] for r in rows], "loss": {str(r[0]): r[1] for r in rows}, "lr": {str(r[0]): r[2] for r in rows},
            "sec_per_step": [r[3] for r in rows], "sec_per_step_median": med, "n_timed": len(sps),
            "tokens_per_s": (tokens_per_step / med) if med else None,
            "mem_peak_alloc_gib": max((r[4] for r in rows if r[4] is not None), default=None),
            "mem_peak_reserved_gib": max((r[5] for r in rows if r[5] is not None), default=None),
            "oom": "OutOfMemoryError" in txt or "out of memory" in txt.lower(),
            "traceback": "Traceback (most recent call last)" in txt,
            "tail": txt[-2000:] if not rows else ""}


def stop(p: subprocess.Popen) -> None:
    """SIGTERM to the whole process group (trainer + data-loader workers), SIGKILL after 30 s; Windows: terminate."""
    if os.name == "nt":  # local tests only
        p.terminate()
        p.wait()
        return
    os.killpg(p.pid, signal.SIGTERM)
    try:
        p.wait(30)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--stop-step", type=int, required=True)
    ap.add_argument("--timeout", type=float, default=2400)
    ap.add_argument("--skip", type=int, default=5)
    ap.add_argument("--tokens-per-step", type=int, default=262144)
    ap.add_argument("--json", default=None)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        sys.exit("no command given")
    os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
    t0 = time.time()
    with open(a.log, "w", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        why = "exited"
        pat = re.compile(rf"Step {a.stop_step} \|")
        while p.poll() is None:
            time.sleep(2)
            try:
                txt = open(a.log, encoding="utf-8", errors="replace").read()
            except OSError:
                txt = ""
            if pat.search(txt):
                why = f"reached step {a.stop_step}"
                break
            if time.time() - t0 > a.timeout:
                why = "timeout"
                break
        if p.poll() is None:
            stop(p)
    txt = open(a.log, encoding="utf-8", errors="replace").read()
    res = summarise(txt, a.skip, a.tokens_per_step)
    res.update(cmd=cmd, stop=why, rc=p.returncode, wall_s=round(time.time() - t0, 1),
               compile_and_start_s=None)
    m = re.search(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) .*Run directory", txt, re.M)
    first = re.search(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) .*Step \d+ \|", txt, re.M)
    if m and first:
        fmt = "%Y-%m-%d %H:%M:%S"
        res["compile_and_start_s"] = time.mktime(time.strptime(first.group(1), fmt)) - time.mktime(time.strptime(m.group(1), fmt))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    print("SHORT " + json.dumps({k: res[k] for k in ("stop", "rc", "wall_s", "sec_per_step_median", "tokens_per_s",
                                                      "mem_peak_alloc_gib", "oom", "traceback")}), flush=True)
    return 0 if why.startswith("reached") else 1


if __name__ == "__main__":
    sys.exit(main())
