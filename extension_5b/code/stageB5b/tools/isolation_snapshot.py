"""Isolation snapshot for the 5B-base stage-B repeat (read-only on the registered tree).
For every file under the given paths/globs: size, mtime_ns and, for files <= --hash-max bytes (or matching --hash-all),
SHA-256. Directories are walked recursively and their file lists recorded, so added/removed files are detected.
  python isolation_snapshot.py snap --root . --out snap.json PATTERN [PATTERN ...]
  python isolation_snapshot.py compare before.json after.json   (exit 0 identical, 1 any difference)"""
import argparse, glob, hashlib, json, os, sys, time

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

def files_of(root, pat):
    hits = sorted(glob.glob(os.path.join(root, pat)))
    out = []
    for h in hits:
        if os.path.isdir(h):
            for dp, dns, fns in os.walk(h):
                dns.sort()
                for fn in sorted(fns):
                    out.append(os.path.join(dp, fn))
        elif os.path.isfile(h):
            out.append(h)
    return hits, out

def snap(a):
    doc = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "root": a.root, "patterns": {}, "files": {}}
    t0 = time.time()
    for pat in a.patterns:
        hits, fl = files_of(a.root, pat)
        doc["patterns"][pat] = {"matches": [os.path.relpath(h, a.root) for h in hits], "n_files": len(fl)}
        for p in fl:
            rel = os.path.relpath(p, a.root)
            st = os.stat(p)
            e = {"size": st.st_size, "mtime_ns": st.st_mtime_ns,
                 "mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(st.st_mtime))}
            if st.st_size <= a.hash_max or any(glob.fnmatch.fnmatch(rel, g) for g in a.hash_all):
                e["sha256"] = sha256(p)
            doc["files"][rel] = e
    doc["n_files"] = len(doc["files"])
    doc["n_hashed"] = sum("sha256" in e for e in doc["files"].values())
    doc["bytes"] = sum(e["size"] for e in doc["files"].values())
    doc["seconds"] = round(time.time() - t0, 1)
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
    os.replace(tmp, a.out)
    print(f"snapshot {a.out}: {doc['n_files']} files, {doc['n_hashed']} hashed, {doc['bytes']/1e9:.2f} GB, {doc['seconds']} s")

def compare(a):
    A, B = json.load(open(a.before, encoding="utf-8")), json.load(open(a.after, encoding="utf-8"))
    fa, fb = A["files"], B["files"]
    added = sorted(set(fb) - set(fa)); removed = sorted(set(fa) - set(fb)); changed = []
    for k in sorted(set(fa) & set(fb)):
        x, y = fa[k], fb[k]
        if x["size"] != y["size"] or x["mtime_ns"] != y["mtime_ns"] or x.get("sha256") != y.get("sha256"):
            changed.append(k)
    res = {"before": a.before, "after": a.after, "files_before": len(fa), "files_after": len(fb),
           "hashed_compared": sum(1 for k in set(fa) & set(fb) if "sha256" in fa[k]),
           "added": added, "removed": removed, "changed": changed,
           "identical": not (added or removed or changed)}
    print(json.dumps(res, indent=1))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    return 0 if res["identical"] else 1

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("snap"); s.add_argument("--root", required=True); s.add_argument("--out", required=True)
    s.add_argument("--hash-max", type=int, default=64 << 20); s.add_argument("--hash-all", action="append", default=[])
    s.add_argument("patterns", nargs="+")
    c = sp.add_parser("compare"); c.add_argument("before"); c.add_argument("after"); c.add_argument("--out", default="")
    a = ap.parse_args()
    sys.exit(snap(a) or 0 if a.cmd == "snap" else compare(a))
