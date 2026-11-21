"""Stage-C context extension on the droplet with the project's run_continual.stage_c, unchanged in recipe.

  python ctxext_mi300x.py --pins PINS.json --res RESULTS.jsonl [--micro4k 8] [--chunked-res CHUNKED.jsonl]

What is the same as the local stage C: run_continual.stage_c itself (S in {8192, 16384}; equal tokens: 48 steps x
1,048,576 tokens; NESTOR also equal FLOPs on new documents with ceil(48 / r(S)) steps and both peak learning rates
times r(S); warm-up int(0.1 x steps); RoPE base 5e5 / 1e6; NESTOR_GATHERED_CAP_BUCKET = S / 32; the extension
corpora data/longctx/dclm_longdoc_ge{S}_train.bin; held-out loss on the first S tokens of 200 documents >= S of
dclm_longdoc_ge{S}_val.bin, fp32, the run's RoPE base, through eval_ckpt.py) and its OOM fallbacks.
What differs (infrastructure only):
  * the interpreter (run_continual.PY) is this Python instead of the Windows venv path;
  * batch shape: PRE_MICRO = --micro4k sequences of 4,096 per micro-step for every model (8 -> 4 sequences at 8k,
    2 at 16k; tokens per optimizer step unchanged) and no activation checkpointing (PRE_CKPT False); the 16 GB
    values were 2 (MoE) / 4 (NESTOR) with checkpointing for NESTOR;
  * results go to --res instead of results/continual.jsonl;
  * which models run is decided by the pins file (NESTOR_CKPT_PINS): a model without a pin is skipped, so two
    instances (MoE pins, NESTOR pins) can run side by side.
After stage_c, every new checkpoint is also scored with the chunked-head evaluator (stagec_reeval/eval_ckpt_chunked.py,
head rows 1024), the variant behind the local 16,384 value.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pins", required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--micro4k", type=int, default=8)
    ap.add_argument("--chunked-res", default=None)
    a = ap.parse_args()
    os.environ["NESTOR_CKPT_PINS"] = os.path.abspath(a.pins)
    sys.path.insert(0, CODE)
    import run_continual as rc  # noqa: E402  (chdir to CODE happens at import)

    rc.PY = sys.executable
    rc.RES = os.path.abspath(a.res)
    rc.PRE_MICRO = {k: a.micro4k for k in rc.PRE_MICRO}
    rc.PRE_CKPT = {k: False for k in rc.PRE_CKPT}
    rc.log(f"=== stage C on this host: PY={rc.PY} RES={rc.RES} PRE_MICRO={rc.PRE_MICRO} PRE_CKPT={rc.PRE_CKPT} "
           f"pins={a.pins}")
    rc.stage_c()
    if a.chunked_res:
        done = set()
        if os.path.exists(a.chunked_res):
            done = {json.loads(l)["checkpoint"] for l in open(a.chunked_res) if l.strip()}
        for line in open(rc.RES):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("stage") != "extension" or r["ckpt"] in done:
                continue
            S = int(r["S"])
            from nestor.continual.extension import ROPE_BASE
            env = dict(os.environ, DCLM_BLOCK_SIZE=str(S), DCLM_ROPE_BASE=str(ROPE_BASE[S]),
                       NESTOR_PROJECT_ROOT=CODE)
            env.pop("DCLM_DATA_PATH", None)
            val = os.path.join(CODE, "data", "longctx", f"dclm_longdoc_ge{S}_val.bin")
            cmd = [sys.executable, os.path.join(CODE, "eval_ckpt_chunked.py"), r["model"], r["ckpt"], val,
                   "--block", str(S), "--first-per-doc", "--docs", "200", "--head-rows", "1024"]
            p = subprocess.run(cmd, capture_output=True, text=True, env=env)
            res = [l_ for l_ in p.stdout.splitlines() if l_.startswith("RESULT ")]
            if res:
                out = json.loads(res[-1][7:])
                out.update(key=r["key"], setting=r["setting"], S=S, steps=r.get("steps"), r_S=r.get("r_S"))
                with open(a.chunked_res, "a") as fh:
                    fh.write(json.dumps(out) + "\n")
                rc.log(f"chunked {r['key']}: ce={out['ce']:.6f}")
            else:
                rc.log(f"chunked eval FAILED {r['key']}: {p.stderr[-600:]}")
    rc.log("=== stage C on this host done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
