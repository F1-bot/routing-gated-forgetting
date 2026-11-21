"""Download DCLM-baseline raw shards on the droplet, resumable and sha256-verified (Linux port of the project's
rebuild/dl_raw.py: plain https resolve URLs, Range resume, size + sha256 check against the LFS oid, atomic rename).

  python fetch_dclm.py --root RAW_DIR --spec g01:0-49,g02:0-11,g09:0,g10:0 --ref REF.json --out raw_manifest.json
                       [--threads 8] [--plan-only]

Expected hashes: shards that the project already used are taken from the project's data manifest (copied into
ref/reference_values.json, data.raw_known); all others from the Hugging Face tree API (lfs.oid), which is also
cross-checked against the known ones. A file whose expected hash cannot be obtained is not downloaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

REPO = "mlfoundations/dclm-baseline-1.0"
API = "https://huggingface.co/api/datasets/{repo}/tree/main/{path}"
RESOLVE = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"
_lock = threading.Lock()


def log(msg: str) -> None:
    with _lock:
        print(time.strftime("[fetch %H:%M:%S] ") + msg, flush=True)


def sha256_file(path: str, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def parse_spec(spec: str) -> list[str]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        g, rng = part.split(":")
        gnum = int(g.lstrip("g"))
        a, _, b = rng.partition("-")
        lo, hi = int(a), int(b or a)
        for i in range(lo, hi + 1):
            out.append(f"global-shard_{gnum:02d}_of_10/local-shard_0_of_10/shard_{i:08d}_processed.jsonl.zst")
    return out


def tree_listing(session: requests.Session, directory: str) -> dict:
    url = API.format(repo=REPO, path=directory)
    found = {}
    while url:
        r = session.get(url, timeout=(30, 120))
        r.raise_for_status()
        for it in r.json():
            if it.get("type") == "file" and it.get("lfs"):
                found[it["path"]] = {"bytes": int(it["lfs"]["size"]), "sha256": it["lfs"]["oid"]}
        url = r.links.get("next", {}).get("url")
    return found


def fetch(it: dict, session: requests.Session) -> None:
    url = RESOLVE.format(repo=REPO, path=it["path"])
    dest, part = it["dest"], it["dest"] + ".part"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    have = os.path.getsize(part) if os.path.exists(part) else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    with session.get(url, headers=headers, stream=True, allow_redirects=True, timeout=(30, 300)) as r:
        if have and r.status_code == 206:
            start = int(r.headers.get("Content-Range", "bytes 0-").split()[1].split("-")[0])
            if start != have:
                have = 0
        elif r.status_code == 200:
            have = 0
        elif r.status_code == 416:
            os.remove(part)
            raise requests.ConnectionError("416, restarting")
        else:
            r.raise_for_status()
        with open(part, "ab" if have else "wb") as fh:
            for chunk in r.iter_content(1 << 22):
                fh.write(chunk)


def one(it: dict, session: requests.Session, attempts: int = 6) -> dict:
    dest = it["dest"]
    t0 = time.time()
    if os.path.exists(dest) and os.path.getsize(dest) == it["bytes"]:
        if sha256_file(dest) == it["sha256"]:
            return {**it, "ok": True, "seconds": 0.0, "note": "present, verified"}
        os.replace(dest, dest + ".bad")
    for k in range(attempts):
        try:
            fetch(it, session)
            part = dest + ".part"
            size = os.path.getsize(part)
            if size != it["bytes"]:
                raise requests.ConnectionError(f"incomplete {size}/{it['bytes']}")
            digest = sha256_file(part)
            if digest != it["sha256"]:
                os.replace(part, part + ".bad")
                raise requests.ConnectionError(f"sha256 mismatch {digest[:12]} != {it['sha256'][:12]}")
            os.replace(part, dest)
            dt = time.time() - t0
            log(f"OK {it['path']} {it['bytes']:,} B in {dt:.0f}s")
            return {**it, "ok": True, "seconds": round(dt, 1)}
        except Exception as e:  # noqa: BLE001
            log(f"retry {k + 1}/{attempts} {it['path']}: {type(e).__name__}: {str(e)[:160]}")
            time.sleep(min(60, 5 * (k + 1)))
    return {**it, "ok": False, "error": "attempts exhausted"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args()
    known = json.load(open(a.ref, encoding="utf-8"))["data"]["raw_known"]
    wanted = parse_spec(a.spec)
    session = requests.Session()
    if os.environ.get("HF_TOKEN"):
        session.headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    listing, api_error = {}, None
    for d in sorted({p.rsplit("/", 1)[0] for p in wanted}):
        try:
            listing.update(tree_listing(session, d))
        except Exception as e:  # noqa: BLE001
            api_error = f"{type(e).__name__}: {str(e)[:200]}"
            log(f"tree API failed for {d}: {api_error}")
    plan, problems = [], []
    for p in wanted:
        k, l_ = known.get(p), listing.get(p)
        if k and l_ and (k["bytes"] != l_["bytes"] or k["lfs_sha256"] != l_["sha256"]):
            problems.append(f"{p}: project manifest and tree API disagree")
        exp = ({"bytes": k["bytes"], "sha256": k["lfs_sha256"], "hash_source": "project manifest"} if k else
               ({"bytes": l_["bytes"], "sha256": l_["sha256"], "hash_source": "tree API"} if l_ else None))
        if exp is None:
            problems.append(f"{p}: no expected hash (not in manifest, not listed by the API)")
            continue
        plan.append({"path": p, "dest": os.path.join(a.root, p), **exp})
    log(f"plan: {len(plan)} files, {sum(x['bytes'] for x in plan) / 1e9:.2f} GB; problems: {len(problems)}")
    for pr in problems:
        log("PROBLEM " + pr)
    if a.plan_only:
        json.dump({"plan": plan, "problems": problems, "api_error": api_error}, open(a.out, "w"), indent=1)
        return 0 if not problems else 2
    with ThreadPoolExecutor(a.threads) as ex:
        res = list(ex.map(lambda it: one(it, session), plan))
    bad = [r for r in res if not r["ok"]]
    json.dump({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": res, "problems": problems,
               "api_error": api_error, "ok": not bad and not problems}, open(a.out, "w"), indent=1)
    log(f"DONE ok={len(res) - len(bad)} fail={len(bad)} problems={len(problems)}")
    return 0 if not bad and not problems else 1


if __name__ == "__main__":
    sys.exit(main())
