"""Build and verify the token bins on the droplet with the project's own tools (tok_files.py, verify_bin.py).

  python data_build.py train16  --raw RAW --data DATA --code CODE --ref REF [--procs 12]
  python data_build.py longctx  --raw RAW --data DATA --code CODE --ref REF [--procs 4]
  python data_build.py val      --raw RAW --data DATA --code CODE --ref REF
  python data_build.py train_ext --raw RAW --data DATA --code CODE --ref REF --last-file N [--procs 12]
  python data_build.py check    --data DATA --ref REF        # re-verify every present bin against the reference

Every bin produced from shards the project already used must reproduce the project's sha256 exactly (same files,
same encoder, same order); a mismatch is renamed <bin>.MISMATCH and the command exits 2. The extended training bin
(global shard 01, files 0..N, in the order of scripts/preprocess_dclm.py) is checked through its prefix: the first
6,955,688,428 bytes must hash to the dclm_train16.bin value, and the per-file token counts of files 0..15 must match
the project's worker logs. Its own sha256, token and document counts and the per-file counts of the new files are
recorded in DATA/dclm/<bin>.record.json.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

TRAIN16 = "dclm_train16.bin"
TRAIN16_BYTES = 6955688428


def log(msg: str) -> None:
    print(time.strftime("[data %H:%M:%S] ") + msg, flush=True)


def sha256_prefix(path: str, nbytes: int, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    left = nbytes
    with open(path, "rb") as fh:
        while left > 0:
            b = fh.read(min(chunk, left))
            if not b:
                break
            h.update(b)
            left -= len(b)
    return h.hexdigest()


def driver(code: str, raw: str, out: str, gshard: int, procs: int, extra: list[str]) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(code, "shim"), os.path.join(code, "tools_mi300x", "site")])
    env.setdefault("TIKTOKEN_NUM_THREADS", "1")
    cmd = [sys.executable, os.path.join(code, "tok_files.py"), "driver", "--root", raw, "--global-shards", str(gshard),
           "--out", out, "--procs", str(procs), *extra]
    log("run " + " ".join(cmd))
    t0 = time.time()
    subprocess.run(cmd, check=True, env=env)
    log(f"driver done in {time.time() - t0:.0f}s -> {out}")


def verify(code: str, path: str, exp: dict | None) -> dict:
    sys.path.insert(0, code)
    import verify_bin as VB  # the project's checker
    r = VB.check(path, exp.get("tokens") if exp else None, exp.get("docs") if exp else None,
                 exp.get("sha256") if exp else None)
    log(f"verify {os.path.basename(path)}: tokens {r['tokens']:,} docs {r['docs']:,} sha256 {r['sha256'][:16]} "
        f"match {r['match']} problems {r['problems']}")
    return r


def parts_counts(parts_dir: str) -> dict:
    out = {}
    for b in sorted(glob.glob(os.path.join(parts_dir, "*.bin"))):
        out[os.path.basename(b)[:-4]] = os.path.getsize(b) // 4
    return out


def stem_to_path(stem: str) -> str:
    g, l, s = stem.split("__")
    return f"{g}/{l}/{s}.jsonl.zst"


def quarantine(path: str) -> None:
    for p in (path, path + ".meta.json"):
        if os.path.exists(p):
            os.replace(p, p + ".MISMATCH")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train16", "longctx", "val", "train_ext", "check"])
    ap.add_argument("--raw", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--code", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--ref", required=True)
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--last-file", type=int, default=None)
    ap.add_argument("--keep-parts", action="store_true")
    a = ap.parse_args()
    ref = json.load(open(a.ref, encoding="utf-8"))["data"]
    bins = ref["bins"]
    dclm, longctx = os.path.join(a.data, "dclm"), os.path.join(a.data, "longctx")
    os.makedirs(dclm, exist_ok=True)
    os.makedirs(longctx, exist_ok=True)
    bad = 0

    def build_and_check(out: str, gshard: int, procs: int, extra: list[str]) -> None:
        nonlocal bad
        name = os.path.basename(out)
        exp = bins[name]
        if os.path.exists(out):
            r = verify(a.code, out, exp)
            if r["match"]:
                log(f"{name} present and verified; not rebuilt")
                return
            quarantine(out)
        driver(a.code, a.raw, out, gshard, procs, extra)
        r = verify(a.code, out, exp)
        if not r["match"]:
            bad += 1
            quarantine(out)
            log(f"MISMATCH {name}: quarantined")

    if a.cmd == "train16":
        out = os.path.join(dclm, TRAIN16)
        build_and_check(out, 1, a.procs, ["--last-file", "15"])
        pdir = out + ".parts"
        if os.path.isdir(pdir):
            counts = parts_counts(pdir)
            exp = ref["g01_per_file_tokens"]
            diff = {s: (n, exp.get(stem_to_path(s))) for s, n in counts.items() if exp.get(stem_to_path(s)) != n}
            log(f"per-file token counts of train16 parts: {len(counts)} files, differences {diff}")
            bad += bool(diff)
    elif a.cmd == "longctx":
        for s in (8192, 16384):
            build_and_check(os.path.join(longctx, f"dclm_longdoc_ge{s}_train.bin"), 2, a.procs, ["--min-doc-tokens", str(s)])
            build_and_check(os.path.join(longctx, f"dclm_longdoc_ge{s}_val.bin"), 10, 1, ["--min-doc-tokens", str(s)])
    elif a.cmd == "val":
        build_and_check(os.path.join(dclm, "dclm_val.bin"), 9, 1, ["--target-tokens", "20000000"])
        build_and_check(os.path.join(dclm, "dclm_val10.bin"), 10, 1, ["--target-tokens", "20000000"])
    elif a.cmd == "train_ext":
        if a.last_file is None or a.last_file < 16:
            sys.exit("--last-file N with N >= 16 is required")
        name = f"dclm_train_g01_000_{a.last_file:03d}.bin"
        out = os.path.join(dclm, name)
        rec_path = out + ".record.json"
        if os.path.exists(out) and os.path.exists(rec_path) and json.load(open(rec_path)).get("ok"):
            log(f"{name} present with a passing record; not rebuilt")
            return 0
        pdir = out + ".parts"
        os.makedirs(pdir, exist_ok=True)
        # reuse finished per-file outputs of earlier builds (train16 and smaller/larger train_ext builds) by hard links;
        # only complete files (*.bin with its *.lens.npy) of global shard 01 with index <= --last-file are linked
        for src_dir in sorted(glob.glob(os.path.join(dclm, "dclm_train*.bin.parts"))):
            if os.path.abspath(src_dir) == os.path.abspath(pdir):
                continue
            for f in glob.glob(os.path.join(src_dir, "global-shard_01_of_10__*.bin")):
                m = re.search(r"__shard_(\d{8})_processed\.bin$", f)
                lens = f[:-4] + ".lens.npy"
                if not m or int(m.group(1)) > a.last_file or not os.path.exists(lens):
                    continue
                for s_, d_ in ((f, os.path.join(pdir, os.path.basename(f))), (lens, os.path.join(pdir, os.path.basename(lens)))):
                    if not os.path.exists(d_):
                        os.link(s_, d_)
        driver(a.code, a.raw, out, 1, a.procs, ["--last-file", str(a.last_file)])
        counts = parts_counts(pdir)
        exp = ref["g01_per_file_tokens"]
        old_diff = {s: (n, exp[stem_to_path(s)]) for s, n in counts.items() if stem_to_path(s) in exp and exp[stem_to_path(s)] != n}
        r = verify(a.code, out, None)
        prefix = sha256_prefix(out, TRAIN16_BYTES)
        ok = (prefix == bins[TRAIN16]["sha256"] and not old_diff and not r["problems"]
              and len(counts) == a.last_file + 1)
        rec = {"bin": out, "files": f"global-shard_01_of_10/local-shard_0_of_10 shard 0..{a.last_file}",
               "tokens": r["tokens"], "docs": r["docs"], "bytes": r["bytes"], "sha256": r["sha256"],
               "windows_4096": r["tokens"] // 4096, "prefix_sha256": prefix,
               "prefix_matches_train16": prefix == bins[TRAIN16]["sha256"], "per_file_tokens": counts,
               "known_file_differences": old_diff, "problems": r["problems"], "ok": ok,
               "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        json.dump(rec, open(rec_path, "w"), indent=1)
        log(f"{name}: tokens {r['tokens']:,} windows {r['tokens'] // 4096:,} prefix-match {rec['prefix_matches_train16']} ok {ok}")
        if not ok:
            bad += 1
        elif not a.keep_parts:
            shutil.rmtree(pdir, ignore_errors=True)
    elif a.cmd == "check":
        for name, exp in bins.items():
            sub = "longctx" if "longdoc" in name else "dclm"
            p = os.path.join(a.data, sub, name)
            if os.path.exists(p):
                r = verify(a.code, p, exp)
                bad += not r["match"]
    return 2 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
