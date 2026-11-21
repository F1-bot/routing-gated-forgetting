"""Assemble the per-window evaluations of one group and check them against the recorded values (exploratory MI300X
extension, outside the registered study).

  python tools_mi300x/check_windows.py --group {stage2,longctx_stage1,longctx_c5b,pre} [--tol 1e-6]

Inputs: results/windows/parts/<group>__*.json written by tools_mi300x/eval_windows.py (/rgf/state/run_windows.sh).
Outputs: results/windows/windows_<group>.jsonl (the part files, one line each, sorted by name) and
results/windows/acceptance_<group>.json. Reference values:
  stage2          results/evals_stage2.jsonl, same checkpoint path and set (eval_ckpt.py through eval_run.py); the
                  evaluated file's sha256 must equal its results/SHA256SUMS entry;
  longctx_stage1  results/stageC_mi300x_{moe,nestor}.jsonl, stage 'extension', same model, S and setting (eval_ckpt.py
                  on the full model_final.pt inside run_continual.stage_c); the slim export's sidecar must name that
                  checkpoint as its source, report it tensor-identical and carry the evaluated file's sha256;
  longctx_c5b     results/stageC5b_mi300x_{moe,nestor}.jsonl, in the same way.
The chunked-head values (*_chunked.jsonl) are listed for information. A row passes when |mean of the per-window CE -
recorded ce| <= tol, the window and token counts are the recorded ones and the provenance checks hold.
Exit 0 only if every expected row is present and passes.
"""
from __future__ import annotations

import argparse, glob, json, math, os, sys, time

RES = "/rgf/results"
WIN = os.path.join(RES, "windows")


def jl(p: str) -> list[dict]:
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def sums() -> dict[str, str]:
    d = {}
    for l in open(os.path.join(RES, "SHA256SUMS"), encoding="utf-8"):
        h, _, f = l.rstrip("\n").partition("  ")
        d[os.path.normpath(os.path.join(RES, f))] = h
    return d


def check_group(group: str, tol: float) -> dict:
    parts = sorted(glob.glob(os.path.join(WIN, "parts", f"{group}__*.json")))
    rows, lines, seen = [], [], set()
    chunk: dict = {}
    if group == "stage2":
        ref = {(r["checkpoint"], r["set"]): r for r in jl(os.path.join(RES, "evals_stage2.jsonl"))}
        S = sums()
    else:
        prefix = "stageC_mi300x" if group == "longctx_stage1" else "stageC5b_mi300x"
        ref = {}
        for m in ("moe", "nestor"):
            for r in jl(os.path.join(RES, f"{prefix}_{m}.jsonl")):
                if r.get("stage") == "extension":
                    ref[(r["model"], int(r["S"]), r["setting"])] = r
            for r in jl(os.path.join(RES, f"{prefix}_{m}_chunked.jsonl")):
                chunk[(r["experiment"], int(r["S"]), r["setting"])] = r
    for p in parts:
        line = open(p, encoding="utf-8").read().strip()
        d = json.loads(line)
        lines.append(line)
        n = d["windows_evaluated"]
        mean = math.fsum(d["window_ce"]) / n
        row = {"part": os.path.basename(p), "experiment": d["experiment"], "checkpoint": d["checkpoint"],
               "step": d["step"], "windows": n, "tokens": d["tokens"], "ce_sum_based": d["ce"], "ce_window_mean": mean,
               "window_ce_min": min(d["window_ce"]), "window_ce_max": max(d["window_ce"]),
               "seconds": d["seconds"], "utc": d["utc"], "checkpoint_sha256": d["checkpoint_sha256"]}
        prov = True
        if group == "stage2":
            key = (d["checkpoint"], d["set"])
            r = ref.get(key)
            row.update(model=d.get("model"), set=d["set"])
            row["sha256_matches_SHA256SUMS"] = S.get(os.path.normpath(d["checkpoint"])) == d["checkpoint_sha256"]
            prov = row["sha256_matches_SHA256SUMS"]
            if r:
                row["step_recorded"] = r.get("step")
                prov = prov and d["step"] == r.get("step")
        else:
            key = (d["experiment"], int(d["block"]), d["setting"])
            r = ref.get(key)
            row.update(model=d["experiment"], S=int(d["block"]), setting=d["setting"],
                       rope_base=d["env"].get("DCLM_ROPE_BASE"))
            side = d["checkpoint"] + ".json"
            sc = json.load(open(side, encoding="utf-8")) if os.path.exists(side) else {}
            row["export_sidecar"] = {"src": sc.get("src"), "identical": sc.get("identical"),
                                     "dst_sha256_matches": sc.get("dst_sha256") == d["checkpoint_sha256"]}
            c = chunk.get(key)
            if c:
                row["ce_chunked_recorded"] = c["ce"]
                row["abs_diff_vs_chunked"] = abs(mean - c["ce"])
            prov = sc.get("identical") is True and row["export_sidecar"]["dst_sha256_matches"]
            if r:
                row["ckpt_recorded"] = r.get("ckpt")
                row["steps_recorded"] = r.get("steps")
                row["export_src_is_recorded_ckpt"] = sc.get("src") == r.get("ckpt")
                prov = prov and row["export_src_is_recorded_ckpt"] and d["step"] == r.get("steps")
        seen.add(key)
        if r is None:
            row.update(ce_recorded=None, abs_diff=None, passed=False, note="no recorded value for this evaluation")
        else:
            diff = abs(mean - r["ce"])
            counts = n == r["windows"] and d["tokens"] == r["tokens"]
            row.update(ce_recorded=r["ce"], abs_diff=diff, abs_diff_sum_based=abs(d["ce"] - r["ce"]),
                       counts_match=counts, provenance_ok=bool(prov), passed=bool(diff <= tol and counts and prov))
        rows.append(row)
    missing = sorted("|".join(map(str, k)) for k in set(ref) - seen)
    with open(os.path.join(WIN, f"windows_{group}.jsonl.tmp"), "w", encoding="utf-8") as fh:
        for l in lines:
            fh.write(l + "\n")
    os.replace(os.path.join(WIN, f"windows_{group}.jsonl.tmp"), os.path.join(WIN, f"windows_{group}.jsonl"))
    out = {"group": group, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tol": tol,
           "n_expected": len(ref), "n_present": len(rows), "n_passed": sum(r["passed"] for r in rows),
           "missing": missing, "max_abs_diff": max((r["abs_diff"] for r in rows if r["abs_diff"] is not None), default=None),
           "all_pass": bool(rows) and not missing and all(r["passed"] for r in rows), "rows": rows}
    with open(os.path.join(WIN, f"acceptance_{group}.json.tmp"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    os.replace(os.path.join(WIN, f"acceptance_{group}.json.tmp"), os.path.join(WIN, f"acceptance_{group}.json"))
    print(f"[check] {group}: {out['n_passed']}/{out['n_expected']} pass, present {out['n_present']}, missing {missing}, "
          f"max |d| {out['max_abs_diff']}", flush=True)
    for r in rows:
        tag = r.get("set") or f"S={r.get('S')} {r.get('setting')}"
        print(f"[check]   {r['part']}: {tag} mean={r['ce_window_mean']:.9f} rec={r['ce_recorded']} |d|={r['abs_diff']} "
              f"pass={r['passed']}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=["stage2", "longctx_stage1", "longctx_c5b", "pre"])
    ap.add_argument("--tol", type=float, default=1e-6)
    a = ap.parse_args()
    groups = ["stage2", "longctx_stage1"] if a.group == "pre" else [a.group]
    results = [check_group(g, a.tol) for g in groups]
    return 0 if all(r["all_pass"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
