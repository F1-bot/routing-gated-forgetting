"""Choose the last file of global shard 01 for the stage-2 training corpus from the file sizes (before downloading).

  python choose_last.py --plan PLAN.json --ref REF.json [--target-windows 1221120] [--margin 0.03] [--ratio 0.5006]
                        [--out choose_last.json]

PLAN.json is the output of `fetch_dclm.py --plan-only --spec g01:16-MAX` (expected size of every listed file). Tokens
of a file are estimated as bytes x ratio; the default ratio 0.5006 is the lowest tokens-per-compressed-byte value of
the project's files 0-15 (range 0.5006-0.5194, pooled 0.5092), so the estimate is conservative. Files 0-15 count with
their exact token total (dclm_train16.bin). Output: the smallest LAST >= 16 whose estimated corpus has at least
target-windows x (1 + margin) windows of 4,096 tokens (default target: the 5B schedule, 19,080 x 64 windows). Prints
LAST; exit 0, or 3 (and prints the largest listed file) if the listed files are not enough, or 4 (prints nothing)
if file 16 is not listed.
"""
from __future__ import annotations

import argparse
import json
import re


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--target-windows", type=int, default=19080 * 64)
    ap.add_argument("--margin", type=float, default=0.03)
    ap.add_argument("--ratio", type=float, default=0.5006)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ref = json.load(open(a.ref, encoding="utf-8"))["data"]
    tokens = int(ref["bins"]["dclm_train16.bin"]["tokens"])
    need = int(a.target_windows * (1 + a.margin)) * 4096
    files = {}
    for it in json.load(open(a.plan))["plan"]:
        m = re.search(r"global-shard_01_of_10/local-shard_0_of_10/shard_(\d{8})_processed\.jsonl\.zst$", it["path"])
        if m and int(m.group(1)) >= 16:
            files[int(m.group(1))] = int(it["bytes"])
    if 16 not in files:
        print("choose_last: file 16 is not listed (tree API unreachable?)", file=__import__("sys").stderr)
        return 4
    rows, last, k = [], None, 16
    while k in files:
        tokens += int(files[k] * a.ratio)
        rows.append({"file": k, "bytes": files[k], "est_tokens_cum": tokens})
        if tokens >= need:
            last = k
            break
        k += 1
    rec = {"target_windows": a.target_windows, "margin": a.margin, "ratio": a.ratio, "tokens_needed": need,
           "last": last if last is not None else (k - 1), "enough": last is not None, "files": rows}
    if a.out:
        json.dump(rec, open(a.out, "w"), indent=1)
    print(rec["last"])
    return 0 if last is not None else 3


if __name__ == "__main__":
    raise SystemExit(main())
