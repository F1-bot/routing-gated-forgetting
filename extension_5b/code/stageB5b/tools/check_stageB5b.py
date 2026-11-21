"""Completeness + recipe check of the 5B-base stage-B repeat (stdlib only).
Expected: for moe_100m and nestor_100m, 5 'before' keys (4 target test sets + dclm) and 8 'after' keys (4 corpora x
{target, dclm}) = 26; every 'before' record names the pinned base; every train used the registered configuration
(moe micro=2 accum=32 ckpt=False; nestor micro=4 accum=16 ckpt=True; steps=96 warmup=10 seq=4096) with no OOM fallback
or failure in logs/continual_driver.log. Exit 0 ok, 1 otherwise."""
import argparse, json, os, re, sys
ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--pins", required=True)
a = ap.parse_args()
pins = json.load(open(a.pins, encoding="utf-8-sig"))["pins"]
R = {}
for l in open(os.path.join(a.root, "results", "continual.jsonl"), encoding="utf-8"):
    if l.strip():
        r = json.loads(l); R[r["key"]] = r
MODELS = {"moe_100m": "micro=2 accum=32 ckpt=False", "nestor_100m": "micro=4 accum=16 ckpt=True"}
CORPORA = ["pg19", "owm", "algstack", "fw2de"]
problems, n = [], 0
for exp in MODELS:
    pin = os.path.normcase(os.path.abspath(pins[exp]["path"]))
    for tag in CORPORA + ["dclm"]:
        k = f"B|{exp}|before|{tag}"
        if k not in R: problems.append(f"missing {k}"); continue
        n += 1
        if os.path.normcase(os.path.abspath(R[k]["base_ckpt"])) != pin: problems.append(f"{k}: base {R[k]['base_ckpt']} != pin")
        if R[k]["tokens"] < 2_000_000: problems.append(f"{k}: tokens {R[k]['tokens']}")
    for c in CORPORA:
        for s in ("target", "dclm"):
            k = f"B|{exp}|after|{c}|{s}"
            if k not in R: problems.append(f"missing {k}"); continue
            n += 1
            if R[k]["tokens"] < 2_000_000: problems.append(f"{k}: tokens {R[k]['tokens']}")
other = [k for k in R if k.startswith("B|") and k.split("|")[1] not in MODELS]
if other: problems.append(f"unexpected keys {other[:4]}")
drv = open(os.path.join(a.root, "logs", "continual_driver.log"), encoding="utf-8", errors="replace").read().splitlines()
for exp, conf in MODELS.items():
    for c in CORPORA:
        tl = [l for l in drv if f"train {exp}_adapt_{c}:" in l]
        if not tl: problems.append(f"no train line for {exp} {c}"); continue
        if not all(f"steps=96 warmup=10 seq=4096 {conf}" in l for l in tl) or len(tl) != 1:
            problems.append(f"{exp} {c}: train lines {tl}")
bad = [l for l in drv if ("OOM" in l or "FAILED" in l)]
if bad: problems.append(f"driver log: {bad[:4]}")
print(json.dumps({"keys_found": n, "keys_expected": 26, "problems": problems}, indent=1))
sys.exit(0 if (n == 26 and not problems) else 1)
