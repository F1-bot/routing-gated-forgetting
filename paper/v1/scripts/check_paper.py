import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # works with PYTHONSAFEPATH=1
"""Checks for paper v1.5.13 (run from anywhere; exit code 1 if a hard check fails).
All checks read main.tex and the files it reaches by \\input. 1. writing rules (banned words and constructions), 2. citation keys = bibliography keys,
3. \resultTBD inventory, 4. every printed number is in data/claims_ledger.json, and curated data entries
reproduce from data/*.json at the printed rounding, 5. generated tables regenerate byte-identically,
6. every included figure exists, 7. no list environment or \\item (lists are written as prose),
8. core fills (scripts/fill_core.py), if present: every filled ID is a slot in the text and the fills file matches its manifest,
9. (v1.7.2) every bound phrase that scripts/bounds_scan.py finds in the paper, fills/core_fills.tex and the cover letter has an
   entry in data/bounds_check.json, and every entry that states a bound (verdict holds or fixed) is checked in its direction
   against its source value: an upper bound is at least the largest value, a lower bound at most the smallest.
Ledger entries with "rounding": "up" (or "down") print a bound rounded outward and are checked with that rounding."""
import json, re, subprocess, tempfile, filecmp  # noqa: E402
from pathlib import Path  # noqa: E402
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_ledger as BL  # noqa: E402

BANNED = [r"\bdelv\w*", r"\bcrucial(ly)?\b", r"\bnotabl[ey]\b", r"\bpivotal\b", r"\blandscapes?\b", r"\brealms?\b", r"\btapestr\w*",
          r"\bunderscor\w*", r"\bshowcas\w*", r"\bleverag\w*", r"\bseamless\w*", r"\bintricate\w*", r"a testament to", r"\bunlock\w*",
          r"\bharness\w*", r"\bnavigat\w*", r"in conclusion", r"\bnot just\b", r"\bnot only\b", r"\bit is not\b", r"\bit's not\b", r"\bisn't\b"]
REVIEW = [r"\brather than\b", r"---", "\u2014"]

def files():
    return BL.included_files()

def resolve(obj, path):
    for part in re.findall(r'\["[^"]*"\]|\[\d+\]|[^.\[\]]+', path):
        if part.startswith('["'):
            obj = obj[part[2:-2]]
        elif part.startswith("["):
            obj = obj[int(part[1:-1])]
        else:
            obj = obj[part]
    return obj

def num_matches(n, v, rounding=None):
    """printed token n (normalized) against source value v: nearest rounding at the printed precision, or 'up'/'down' for a bound"""
    from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
    if rounding not in ("up", "down"):
        if "e" in n:
            return f"{abs(v):.1e}" == f"{float(n):.1e}"
        dec = len(n.split(".")[1]) if "." in n else 0
        return round(abs(v), dec) == float(n) or (dec == 0 and abs(v) == float(n))
    mode = ROUND_CEILING if rounding == "up" else ROUND_FLOOR
    d = Decimal(repr(abs(float(v))))
    if "e" in n:
        mant, ex = n.split("e")
        dec = len(mant.split(".")[1]) if "." in mant else 0
        return d.scaleb(-int(ex)).quantize(Decimal(1).scaleb(-dec), rounding=mode) == Decimal(mant)
    dec = len(n.split(".")[1]) if "." in n else 0
    return d.quantize(Decimal(1).scaleb(-dec), rounding=mode) == Decimal(n)


def bound_value(src, cache):
    """value of one bound source of data/bounds_check.json"""
    t = src["type"]
    if t in ("exact", "recorded"):
        return float(src["value"])
    if t == "external":            # outside the paper root: the recorded value; the file, when present, must still have its SHA-256
        p = ROOT.parent.parent / src["path"]
        if p.exists():
            import hashlib
            if hashlib.sha256(p.read_bytes()).hexdigest() != src["sha256"]:
                raise ValueError(f"{src['path']} changed since the value was recorded")
        return float(src["value"])
    if t == "absdiff":
        return abs(bound_value(src["a"], cache) - bound_value(src["b"], cache))
    if t != "data":
        raise ValueError(f"unknown source type {t}")
    p = ROOT / src["file"]
    obj = cache.setdefault(p, json.loads(p.read_text(encoding="utf-8")))
    if src.get("op") == "join_max":        # largest lookup value over the rows that satisfy 'where'
        vals = [resolve(obj, src["lookup"].replace("{key}", r[src["key"]])) for r in resolve(obj, src["rows"]) if r.get(src["where"])]
        return float(max(vals))
    if "fields" in src:
        vals = [float(resolve(obj, f)) for f in src["fields"]]
        return {"max": max, "min": min, "maxabs": lambda xs: max(abs(x) for x in xs)}[src["op"]](vals)
    return float(resolve(obj, src["field"]))


def main():
    hard = []
    texts = {f: f.read_text(encoding="utf-8") for f in files()}
    vis = {f: BL.strip_comments(s) for f, s in texts.items()}
    # 1 writing rules
    hits = [(f.relative_to(ROOT).as_posix(), m.group(0)) for f, s in vis.items() for pat in BANNED for m in re.finditer(pat, s, re.I)]
    review = [(f.relative_to(ROOT).as_posix(), m.group(0)) for f, s in vis.items() for pat in REVIEW for m in re.finditer(pat, s, re.I)]
    print(f"[1] banned words/constructions: {len(hits)}", hits[:20])
    print(f"    for review (rather than / em dashes): {len(review)}", review[:20])
    if hits: hard.append("writing rules")
    # 2 citations
    cited = set()
    for s in vis.values():
        for m in re.finditer(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}", s):
            cited |= {k.strip() for k in m.group(1).split(",") if k.strip()}
    bib = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", (ROOT / "refs.bib").read_text(encoding="utf-8")))
    print(f"[2] cited keys {len(cited)}, bib entries {len(bib)}; cited-not-in-bib {sorted(cited - bib)}; bib-not-cited {sorted(bib - cited)}")
    if cited - bib or bib - cited: hard.append("citations")
    # 3 placeholders
    tbd = sorted({m.group(1) for s in vis.values() for m in re.finditer(r"\\resultTBD\{([^}]*)\}", s)})
    print(f"[3] \\resultTBD IDs ({len(tbd)}):", ", ".join(tbd))
    # 4 numbers
    led = json.loads((ROOT / "data" / "claims_ledger.json").read_text(encoding="utf-8"))
    toks = BL.tex_tokens()
    missing = sorted(set(toks) - set(led))
    print(f"[4] printed numbers {len(toks)}; not in ledger: {missing}")
    if missing: hard.append("ledger coverage")
    checked = failed = 0; fails = []
    cache = {}
    pairs = [(t, e) for t, e in led.items()] + [(t, be) for t, e in led.items() for be in e.get("by_file", {}).values()]
    for t, e in pairs:
        if e.get("kind") != "manual" or not e.get("source", "").startswith("data/"):
            continue
        fld = e["field"]
        if any(x in fld for x in (" x ", "*", "(", ";", "derived")):
            continue
        src = ROOT / e["source"].split(" ")[0]
        obj = cache.setdefault(src, json.loads(src.read_text(encoding="utf-8")))
        try:
            v = resolve(obj, fld.split(" ")[0])
        except Exception as ex:  # noqa: BLE001
            failed += 1; fails.append((t, fld, f"path error {ex}")); continue
        n = t.lstrip("+-").replace(",", "")
        ok = isinstance(v, (int, float)) and num_matches(n, v, e.get("rounding"))
        checked += 1
        if not ok:
            failed += 1; fails.append((t, fld, v))
    print(f"    curated data entries machine-checked: {checked}; mismatches: {failed}", fails[:10])
    if failed: hard.append("ledger values")
    # 5 generated tables
    with tempfile.TemporaryDirectory() as td:
        env = dict(os.environ, TABLES_OUT=td)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_tables.py")], env=env, check=True, capture_output=True)
        diff = [p.name for p in Path(td).glob("*.tex") if not filecmp.cmp(p, ROOT / "tables" / p.name, shallow=False)]
        print(f"[5] generated tables regenerated: {sorted(p.name for p in Path(td).glob('*.tex'))}; differing: {diff}")
        if diff: hard.append("tables")
    # 6 figures
    figs = sorted({m.group(1) for s in vis.values() for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", s)})
    absent = [f for f in figs if not (ROOT / f).exists()]
    print(f"[6] figures {figs}; missing: {absent}")
    if absent: hard.append("figures")
    # 7 lists
    lists = [(f.relative_to(ROOT).as_posix(), s[:m.start()].count("\n") + 1, m.group(0)) for f, s in vis.items()
             for m in re.finditer(r"\\begin\{(?:itemize|enumerate|description|list|compactitem|inparaenum)\}|\\item\b", s)]
    inline = [(f.relative_to(ROOT).as_posix(), s[:m.start()].count("\n") + 1, m.group(0)) for f, s in vis.items()
              for m in re.finditer(r"(?<![\w~])\((?:[1-9]|i{1,3}|iv|vi?|[a-h])\)(?=\s)", s)]
    print(f"[7] list environments or \\item: {len(lists)}", lists[:20])
    print(f"    inline enumerations such as (1) or (a), for review: {len(inline)}", inline[:20])
    if lists: hard.append("lists")
    # 8 core fills: absent before the analysis lock
    fp, mp = ROOT / "fills" / "core_fills.tex", ROOT / "fills" / "fill_manifest.json"
    if not fp.exists():
        print("[8] core fills: none; every core slot prints as pending")
    else:
        ftxt = fp.read_text(encoding="utf-8"); ids = re.findall(r"\\setfill\{([^}]*)\}", ftxt)
        man = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
        sh = re.search(r"sha256 ([0-9a-f]{64})", ftxt)
        slots = set(tbd) | {m.group(1) for s in vis.values() for m in re.finditer(r"\\filledor\{([^}]*)\}", s)}
        unknown = [i for i in ids if i not in slots]
        bad = (not sh) or sh.group(1) != man.get("sha256") or sorted(ids) != sorted(man.get("fills", {}))
        print(f"[8] core fills: {len(ids)} IDs from sha256 {sh.group(1)[:12] if sh else None}; not a slot in the text: {unknown}; manifest mismatch: {bad}")
        if unknown or bad: hard.append("fills")
    ffp, fmp = ROOT / "fills" / "full_fills.tex", ROOT / "fills" / "full_manifest.json"   # remaining blocks (scripts/fill_full.py)
    if ffp.exists():
        ftxt = ffp.read_text(encoding="utf-8"); ids = re.findall(r"\\setfill\{([^}]*)\}", ftxt)
        man = json.loads(fmp.read_text(encoding="utf-8")) if fmp.exists() else {}
        sh = re.search(r"sha256 ([0-9a-f]{64})", ftxt)
        slots = set(tbd) | {m.group(1) for s in vis.values() for m in re.finditer(r"\\filledor\{([^}]*)\}", s)}
        unknown = [i for i in ids if i not in slots]
        bad = (not sh) or sh.group(1) != man.get("sha256") or sorted(ids) != sorted(man.get("fills", {}))
        print(f"[8] full fills: {len(ids)} IDs from sha256 {sh.group(1)[:12] if sh else None}; not a slot in the text: {unknown}; manifest mismatch: {bad}")
        if unknown or bad: hard.append("full fills")
    fep, fem = ROOT / "fills" / "exp_fills.tex", ROOT / "fills" / "exp_manifest.json"   # exploratory extension (scripts/fill_exp.py)
    if fep.exists():
        ftxt = fep.read_text(encoding="utf-8"); ids = re.findall(r"\\setfill\{([^}]*)\}", ftxt)
        man = json.loads(fem.read_text(encoding="utf-8")) if fem.exists() else {}
        sh = re.search(r"sha256 ([0-9a-f]{64})", ftxt)
        slots = set(tbd) | {m.group(1) for s in vis.values() for m in re.finditer(r"\\filledor\{([^}]*)\}", s)}
        unknown = [i for i in ids if i not in slots]
        bad = (not sh) or sh.group(1) != man.get("sha256") or sorted(ids) != sorted(man.get("fills", {}))
        print(f"[8] exploratory fills: {len(ids)} IDs from sha256 {sh.group(1)[:12] if sh else None}; not a slot in the text: {unknown}; manifest mismatch: {bad}")
        if unknown or bad: hard.append("exploratory fills")
        # v1.7.1: every (token, field) pair that scripts/fill_exp.py recorded for its fills, checked against its values file
        valp = ROOT / "data" / "exp5b_values.json"
        if valp.exists() and man.get("fills"):
            vals = json.loads(valp.read_text(encoding="utf-8")); nchk = 0; nbad = []
            for fid, fe in man["fills"].items():
                for r in fe.get("numbers", []):
                    nchk += 1
                    try:
                        v = resolve(vals, r["field"])
                    except Exception as ex:  # noqa: BLE001
                        nbad.append((fid, r["token"], r["field"], f"path error {ex}")); continue
                    n = r["token"].lstrip("+-").replace(",", "")
                    ok = num_matches(n, v, r.get("rounding"))
                    if not ok:
                        nbad.append((fid, r["token"], r["field"], v))
            print(f"    exploratory fill numbers checked against data/exp5b_values.json: {nchk}; mismatches: {len(nbad)}", nbad[:10])
            if nbad or not nchk: hard.append("exploratory fill numbers")
    # 9 bound phrases (v1.7.2): coverage of data/bounds_check.json and the direction of every printed bound
    import bounds_scan as BS
    bp = ROOT / "data" / "bounds_check.json"
    if not bp.exists():
        print("[9] bound phrases: data/bounds_check.json missing"); hard.append("bounds")
    else:
        BC = json.loads(bp.read_text(encoding="utf-8"))
        found = {(c["file"], c["match"], c["ordinal"]): c for c in BS.scan(ROOT) if c["class"] == "review"}
        ent = {(e["file"], e["match"], e["ordinal"]): e for e in BC["entries"]}
        absent = {k for k in ent if not (ROOT / k[0]).exists()}       # e.g. no cover letter next to a release copy
        uncovered = [k for k in found if k not in ent]
        stale = [k for k in ent if k not in found and k not in absent]
        vis_of, cache, bad, nchk, counts = {}, {}, [], 0, {}
        for k, e in ent.items():
            counts[e["verdict"]] = counts.get(e["verdict"], 0) + 1
            if k in absent:
                continue
            if e["verdict"] in ("exempt", "not a bound"):
                if not e.get("reason"):
                    bad.append((e["id"], "no reason"))
                continue
            if e["verdict"] not in ("holds", "fixed") or not e.get("checks"):
                bad.append((e["id"], "verdict " + e["verdict"] + " without checks")); continue
            vis = vis_of.setdefault(k[0], BL.strip_comments((ROOT / k[0]).read_text(encoding="utf-8")))
            for ch in e["checks"]:
                nchk += 1
                if ch.get("phrase") and " ".join(ch["phrase"].split()) not in " ".join(vis.split()):
                    bad.append((e["id"], "phrase missing", ch["phrase"])); continue
                try:
                    val = bound_value(ch["source"], cache)
                    b = bound_value(ch["bound_source"], cache) if "bound_source" in ch else float(ch["bound"])
                except Exception as ex:  # noqa: BLE001
                    bad.append((e["id"], f"source error {ex}")); continue
                d, st = ch["direction"], ch.get("strict", False)
                ok = {"upper": (val < b) if st else (val <= b), "lower": (val > b) if st else (val >= b), "equal": val == b}[d]
                if not ok:
                    bad.append((e["id"], ch.get("what", ""), val, d, b))
        print(f"[9] bound phrases (scripts/bounds_scan.py): {len(found)} to classify; entries {len(ent)} {dict(sorted(counts.items()))}"
              f"{f', {len(absent)} for absent files' if absent else ''}; not in data/bounds_check.json: {uncovered[:10]}; stale entries: {stale[:10]}; "
              f"directional checks {nchk}, failures: {bad[:10]}")
        if uncovered or stale or bad: hard.append("bounds")
    print("RESULT:", "PASS" if not hard else "FAIL: " + ", ".join(hard))
    return 1 if hard else 0

if __name__ == "__main__":
    sys.exit(main())
