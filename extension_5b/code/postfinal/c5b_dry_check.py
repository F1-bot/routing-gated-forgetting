"""Dry check before stage C from the 5B bases (no training, no GPU): the isolated copy's run_continual resolves the pin
to the stage-2 final export, skips every other model, and puts every planned run root and run log under the isolated
paths (/rgf/outputs_c5b, /rgf/results/logs/stageC5b), none of which exists yet.

  python3 /rgf/state/c5b_dry_check.py PINS.json {moe|nestor}      exit 0 = ok
"""
import math
import os
import sys

os.environ["NESTOR_CKPT_PINS"] = sys.argv[1]
sys.path.insert(0, "/rgf/code/rgf_code_c5b")
import run_continual as rc  # noqa: E402  (chdir to the copy at import)
from nestor.continual.extension import ROPE_BASE, extension_flop_ratio  # noqa: E402

ok = os.path.realpath(rc.__file__) == "/rgf/code/rgf_code_c5b/run_continual.py" and os.getcwd() == "/rgf/code/rgf_code_c5b"
exp = "moe_100m" if sys.argv[2] == "moe" else "nestor_100m"
ck = rc.pretrained(exp)
print("[dry] run_continual", rc.__file__, "cwd", os.getcwd(), "pin", exp, "->", ck)
ok = ok and ck == f"/rgf/results/export/{exp}_lt5b_final_slim.pt"
other = "nestor_100m" if exp == "moe_100m" else "moe_100m"
ok = ok and rc.pretrained(other) is None and rc.pretrained("dense_100m") is None
settings = ["equal_tokens"] + (["equal_flops_new"] if exp == "nestor_100m" else [])
for S in (8192, 16384):
    for st in settings:
        micro = max(1, 8 * 4096 // S)                 # run_continual.train with PRE_MICRO = 8 (ctxext --micro4k 8)
        name = f"{exp}_ext{S}_{st}_m{micro}"
        root = os.path.realpath(os.path.join(rc.HERE, "outputs", "continual", name))
        logf = os.path.realpath(os.path.join(rc.HERE, "logs", f"cont_{name}.log"))
        steps = math.ceil(48 / (extension_flop_ratio(exp, S) if st != "equal_tokens" else 1.0))
        good = (root.startswith("/rgf/outputs_c5b/") and not os.path.exists(root)
                and logf.startswith("/rgf/results/logs/stageC5b/") and not os.path.exists(logf))
        print("[dry]", S, st, "steps", steps, "rope", ROPE_BASE[S], "root", root, "log", logf, "ok" if good else "BAD")
        ok = ok and good
drv = os.path.realpath(os.path.join(rc.HERE, "logs", "continual_driver.log"))
res = os.path.realpath(os.path.join(rc.HERE, "results"))
print("[dry] driver log", drv, "| results dir", res)
ok = ok and drv.startswith("/rgf/results/logs/stageC5b/") and res == "/rgf/code/rgf_code_c5b/results"
print("[dry]", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
