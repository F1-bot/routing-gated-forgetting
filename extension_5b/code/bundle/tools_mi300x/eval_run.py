"""Run eval_ckpt.py (or the chunked-head variant) once and append a tagged result line.

  python eval_run.py --model nestor --set val09 --config local_flags --out EVALS.jsonl --log LOG \
         [--chunked] -- EXPERIMENT CHECKPOINT VAL_BIN [eval_ckpt options]

config local_flags: the speed-stack defaults of run_exp.py (varlen / packed / Triton-packed attention off), as in
the local stage-A evaluations; config h100_flags: NESTOR_GATHERED_VARLEN=1, NESTOR_ATTN_PACKED_VARLEN=1,
NESTOR_TRITON_PACKED_ATTN=1, as in the H100 evaluation of the NESTOR base. Context-extension variables from
other stages (DCLM_ROPE_BASE, DCLM_BLOCK_SIZE, DCLM_DATA_PATH, DCLM_INIT_CHECKPOINT) are removed first.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VARLEN = ("NESTOR_GATHERED_VARLEN", "NESTOR_ATTN_PACKED_VARLEN", "NESTOR_TRITON_PACKED_ATTN")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--set", required=True)
    ap.add_argument("--config", required=True, choices=["local_flags", "h100_flags"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--chunked", action="store_true")
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    rest = a.rest[1:] if a.rest and a.rest[0] == "--" else a.rest
    env = dict(os.environ, NESTOR_PROJECT_ROOT=CODE)
    for k in ("DCLM_ROPE_BASE", "DCLM_BLOCK_SIZE", "DCLM_DATA_PATH", "DCLM_INIT_CHECKPOINT", "DCLM_RUN_SUFFIX"):
        env.pop(k, None)
    for k in VARLEN:
        env[k] = "1" if a.config == "h100_flags" else "0"
    script = os.path.join(CODE, "eval_ckpt_chunked.py" if a.chunked else "eval_ckpt.py")
    t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
    with open(a.log, "w", encoding="utf-8") as lf:
        p = subprocess.run([sys.executable, script, *rest], stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=CODE)
    lines = [l for l in open(a.log, encoding="utf-8", errors="replace") if l.startswith("RESULT ")]
    if not lines:
        print(f"[eval] FAILED {a.model} {a.set} {a.config} rc={p.returncode}; see {a.log}", flush=True)
        return 1
    r = json.loads(lines[-1][7:])
    r.update(model=a.model, set=a.set, config=a.config, wall_s=round(time.time() - t0, 1),
             utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), evaluator=os.path.basename(script))
    with open(a.out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(r) + "\n")
    print(f"[eval] {a.model} {a.set} {a.config}: ce={r['ce']:.9f} tokens={r['tokens']:,} ({r['wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
