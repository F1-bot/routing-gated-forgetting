"""Bound-phrase scanner (paper v1.7.2), shared by scripts/check_paper.py (check 9) and data/bounds_check.json.

It finds the phrases that state an upper or a lower bound next to a number: word forms (at most, within, below, above,
exceeds, ...), symbol forms (<, >, \\le, \\ge, ...) and number-first forms (5 or less). classify() marks prepositions
(over 20 draws) and label digits (base 2, step 8); every other match is a "review" match and needs an entry in
data/bounds_check.json, which records whether the bound holds against its source value, was corrected, is exempt
(a registered rule, a theorem or notation, a frozen result) or is no bound (a comparison stated with its values).
Scope: main.tex and every file it reaches by \\input (build_ledger.included_files), fills/core_fills.tex, and the
cover letter (../cover_letter/cover_letter.tex and cover_fill.tex) when present."""
import os
import re
from pathlib import Path

import build_ledger as BL

PAT_W = re.compile('\\b(?P<w>within|at most|below|less than|lower than|smaller than|under|up to|no more than|not more than|does not exceed|do not exceed|did not exceed|not exceeding|no larger than|no greater than|fewer than|or less|or fewer|at least|above|more than|over|exceeds?|exceeded|exceeding|greater than|larger than|higher than|or more|no less than|not less than)\\b(?P<gap>[^.;:!?]{0,30}?)(?P<n>(?:\\$?\\s*[-−+]?\\s*\\d[\\d,{}]*(?:\\.\\d+)?(?:\\s*\\\\?%|\\s*\\\\times\\s*10\\^\\{?[-−]?\\d+\\}?)?\\$?|one|two|three|four|five|six|seven|eight|nine|ten|twice|half))', re.I)
PAT_S = re.compile('(?P<w>\\\\leq?\\b|\\\\geq?\\b|\\\\leqslant|\\\\geqslant|\\\\lesssim|\\\\gtrsim|(?<![<>\\\\])[<>](?![<>]))(?P<gap>\\s{0,3})(?P<n>[-−+]?\\s*\\d[\\d.,]*(?:\\s*\\\\times\\s*10\\^\\{?[-−]?\\d+\\}?)?)')
PAT_AFTER = re.compile('(\\d[\\d.,]*\\s*(?:\\\\%|%|nats|GPU-hours|MiB|GiB|s|h|Wh)?)\\s+(or less|or fewer|or more|at most|at the most|and below|and above|or lower|or higher)\\b', re.I)


def classify(c):
    w = c["w"].lower(); gap_ctx = c["ctx"]
    m = re.search(re.escape(c["w"]) + r"(?P<gap>[^.;:!?]{0,30}?)" + re.escape(c["n"]), gap_ctx)
    gap = m.group("gap") if m else ""
    if w in ("over", "under") and gap.strip(" $~") != "": return "non-bound: preposition"
    if w in ("over",) and re.match(r"\s*\$?\d[\d,]*\$?\s+(draws|runs|windows|steps|tokens|documents|corpora|seeds|bases|cells|subsets|pairs|layers|experts|modules|bins|batches|units|samples|attempts|jobs|repeats|resamples|evaluations)\b", gap_ctx[gap_ctx.find(c["w"]) + len(c["w"]):]): return "non-bound: preposition"
    pre = gap_ctx[:gap_ctx.find(c["n"], gap_ctx.find(c["w"]) + len(c["w"]))] if c["n"] in gap_ctx else ""
    if re.search(r"(rule|\bE|\bB|\bC|\bD|\bI|\bR|base~?|step|seed|Section~?\\ref\{|Table~?|Appendix~?)\s*~?\$?$", pre): return "non-bound: label digit"
    if w in ("under",) and c["n"] in ("1", "2", "1,"): return "non-bound: label digit"
    return "review"


def scan_text(rel, raw):
    """all matches in one file, in reading order; ordinal counts identical match strings within the file"""
    txt = BL.strip_comments(raw)
    out = []
    for pat, kind in ((PAT_W, "word"), (PAT_S, "symbol")):
        for m in pat.finditer(txt):
            c = {"file": rel, "line": txt[:m.start()].count("\n") + 1, "pos": m.start(), "kind": kind, "w": m.group("w"),
                 "n": m.group("n").strip(), "ctx": txt[max(0, m.start() - 110):m.end() + 60].replace("\n", " "),
                 "match": " ".join(m.group(0).split())}
            c["class"] = classify(c)
            out.append(c)
    for m in PAT_AFTER.finditer(txt):
        out.append({"file": rel, "line": txt[:m.start()].count("\n") + 1, "pos": m.start(), "kind": "number-first", "w": m.group(2),
                    "n": m.group(1).strip(), "ctx": txt[max(0, m.start() - 110):m.end() + 60].replace("\n", " "),
                    "match": " ".join(m.group(0).split()), "class": "review"})
    out.sort(key=lambda c: (c["pos"], c["kind"]))
    seen = {}
    for c in out:
        seen[c["match"]] = seen.get(c["match"], 0) + 1
        c["ordinal"] = seen[c["match"]]
    return out


def scope(root):
    root = Path(root).resolve()
    fs = [(f.resolve().relative_to(root).as_posix(), f) for f in BL.included_files()]
    have = {f.resolve() for _, f in fs}
    for f in (root / "fills" / "core_fills.tex", root.parent / "cover_letter" / "cover_letter.tex", root.parent / "cover_letter" / "cover_fill.tex"):
        if f.exists() and f.resolve() not in have:
            fs.append((Path(os.path.relpath(f, root)).as_posix(), f))
    return fs


def scan(root):
    return [c for rel, f in scope(root) for c in scan_text(rel, f.read_text(encoding="utf-8"))]
