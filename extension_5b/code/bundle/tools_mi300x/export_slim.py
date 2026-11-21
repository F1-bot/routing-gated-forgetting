"""Write a model-only ("slim") copy of a trainer checkpoint and verify it tensor by tensor.

The layout is the one used for the cloud exports of the bases: the model state dict plus step, epoch and
git_sha, with empty optimizer and scheduler entries. A slim file initialises a run through DCLM_INIT_CHECKPOINT
and is read by eval_ckpt.py exactly like the full file; it cannot resume an optimizer.

  python export_slim.py SRC.pt DST.pt [--json OUT.json]

Exit 0 only if every tensor of the source "model" dict is present in the copy with the same name, dtype,
shape and values (torch.equal). Prints one line: SLIM {json}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time


def sha256_file(path: str, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    import torch

    t0 = time.time()
    sd = torch.load(a.src, map_location="cpu", weights_only=False, mmap=True)
    model = sd["model"]
    slim = {"model": model, "step": sd.get("step"), "epoch": sd.get("epoch"), "git_sha": sd.get("git_sha"),
            "optimizer": {}, "scheduler": {}}
    os.makedirs(os.path.dirname(os.path.abspath(a.dst)), exist_ok=True)
    tmp = a.dst + ".tmp"
    torch.save(slim, tmp)
    os.replace(tmp, a.dst)
    back = torch.load(a.dst, map_location="cpu", weights_only=False, mmap=True)
    bm = back["model"]
    mismatched = [k for k in model
                  if k not in bm or bm[k].dtype != model[k].dtype or bm[k].shape != model[k].shape
                  or not torch.equal(bm[k], model[k])]
    extra = [k for k in bm if k not in model]
    res = {
        "src": os.path.abspath(a.src), "src_bytes": os.path.getsize(a.src), "src_sha256": sha256_file(a.src),
        "src_keys": sorted(k for k in sd.keys()),
        "dst": os.path.abspath(a.dst), "dst_bytes": os.path.getsize(a.dst), "dst_sha256": sha256_file(a.dst),
        "step": sd.get("step"), "epoch": sd.get("epoch"), "git_sha": sd.get("git_sha"),
        "tensors": len(model), "params": int(sum(t.numel() for t in model.values())),
        "dtypes": sorted({str(t.dtype) for t in model.values()}),
        "mismatched": mismatched[:20], "n_mismatched": len(mismatched), "extra_keys": extra[:20],
        "identical": not mismatched and not extra, "seconds": round(time.time() - t0, 1),
    }
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
    print("SLIM " + json.dumps(res), flush=True)
    return 0 if res["identical"] else 2


if __name__ == "__main__":
    sys.exit(main())
