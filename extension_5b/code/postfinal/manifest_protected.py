"""Manifest of the files the post-final work must leave unchanged (exploratory MI300X extension).

  python3 /rgf/state/manifest_protected.py snap LABEL     -> /rgf/results/stageC5b_checks/protected_LABEL.json
  python3 /rgf/state/manifest_protected.py compare A B    -> /rgf/results/stageC5b_checks/protected_compare_A_B.json

Hashed (sha256) and stat'ed (size, mtime_ns): every regular file under /rgf/outputs/continual (the stage-1 run
directories), /rgf/results/export, /rgf/results/export_stage1 and the original code tree /rgf/code/rgf_code (symbolic
links are not followed), plus results/stageC_mi300x_*.jsonl, evals_stage2.jsonl, summary_mi300x.*, and the stage-1
logs (logs/cont_*.log, continual_driver.log, stage1_*.log, export_stage1.log). Stat only (size, mtime_ns): every file
under /rgf/outputs/stage2 (259 GB). compare lists changed, missing and added files; exit 0 when nothing was changed
or removed (added files are listed, e.g. new tools in the code tree).
"""
import glob
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

OUT = "/rgf/results/stageC5b_checks"
HASH_ROOTS = ("/rgf/outputs/continual", "/rgf/results/export", "/rgf/results/export_stage1", "/rgf/code/rgf_code")
HASH_GLOBS = ("/rgf/results/stageC_mi300x_*.jsonl", "/rgf/results/evals_stage2.jsonl", "/rgf/results/summary_mi300x.*",
              "/rgf/results/logs/cont_*.log", "/rgf/results/logs/continual_driver.log", "/rgf/results/logs/stage1_*.log",
              "/rgf/results/logs/export_stage1.log")
STAT_ROOTS = ("/rgf/outputs/stage2",)


def walk(root):
    for d, _dirs, fs in os.walk(root):          # followlinks=False
        for f in fs:
            p = os.path.join(d, f)
            if os.path.isfile(p) and not os.path.islink(p):
                yield p


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return p, h.hexdigest()


def st(p):
    s = os.stat(p)
    return {"size": s.st_size, "mtime_ns": s.st_mtime_ns}


def snap(label):
    path = os.path.join(OUT, f"protected_{label}.json")
    if os.path.exists(path):
        sys.exit(f"exists: {path}")
    os.makedirs(OUT, exist_ok=True)
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    hashed = set()
    for r in HASH_ROOTS:
        hashed.update(walk(r))
    for g in HASH_GLOBS:
        hashed.update(p for p in glob.glob(g) if os.path.isfile(p) and not os.path.islink(p))
    hashed = sorted(hashed)
    files = {p: st(p) for p in hashed}
    with ProcessPoolExecutor(4) as ex:
        for p, h in ex.map(sha, sorted(hashed, key=lambda q: -files[q]["size"])):
            files[p]["sha256"] = h
    for p in hashed:                            # a file that changed while being hashed shows up here
        if st(p) != {k: files[p][k] for k in ("size", "mtime_ns")}:
            files[p]["changed_during_snapshot"] = True
    stat_only = {p: st(p) for r in STAT_ROOTS for p in sorted(walk(r))}
    doc = {"label": label, "utc_start": t0, "utc_end": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "hash_roots": HASH_ROOTS, "hash_globs": HASH_GLOBS, "stat_roots": STAT_ROOTS,
           "n_hashed": len(files), "bytes_hashed": sum(v["size"] for v in files.values()),
           "n_stat_only": len(stat_only), "files": files, "stat_only": stat_only}
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=0)
    os.replace(path + ".tmp", path)
    print(f"[manifest] {label}: {len(files)} files hashed ({doc['bytes_hashed'] / 1e9:.2f} GB), "
          f"{len(stat_only)} stat-only, {doc['utc_start']} -> {doc['utc_end']}", flush=True)


def compare(a, b):
    A = json.load(open(os.path.join(OUT, f"protected_{a}.json"), encoding="utf-8"))
    B = json.load(open(os.path.join(OUT, f"protected_{b}.json"), encoding="utf-8"))
    out = {"a": a, "b": b, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for part in ("files", "stat_only"):
        fa, fb = A[part], B[part]
        out[part] = {"compared": len(set(fa) & set(fb)),
                     "changed": sorted(p for p in set(fa) & set(fb) if fa[p] != fb[p]),
                     "missing": sorted(set(fa) - set(fb)), "added": sorted(set(fb) - set(fa))}
    out["unchanged"] = not any(out[p][k] for p in ("files", "stat_only") for k in ("changed", "missing"))
    path = os.path.join(OUT, f"protected_compare_{a}_{b}.json")
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    os.replace(path + ".tmp", path)
    print(f"[manifest] compare {a} -> {b}: unchanged={out['unchanged']}; "
          + "; ".join(f"{p}: {out[p]['compared']} compared, {len(out[p]['changed'])} changed, "
                      f"{len(out[p]['missing'])} missing, {len(out[p]['added'])} added" for p in ("files", "stat_only")),
          flush=True)
    return 0 if out["unchanged"] else 1


if __name__ == "__main__":
    if sys.argv[1] == "snap":
        snap(sys.argv[2])
    elif sys.argv[1] == "compare":
        sys.exit(compare(sys.argv[2], sys.argv[3]))
    else:
        sys.exit("usage: snap LABEL | compare A B")
