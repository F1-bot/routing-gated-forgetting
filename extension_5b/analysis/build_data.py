"""Data file of the exploratory 5B-token extension: results/mi300x_extension_data.json from the published result files.
Usage: python build_data.py [--root EXTENSION_FOLDER] [--out FILE]   (needs numpy)."""

import glob, json, os, re, statistics as st, numpy as np
B, SEED = 4000, 20261114
def paired_ci(a, b, rng):
    sa, ta = np.asarray(a["window_ce_sum"], float), np.asarray(a["window_tokens"], float)
    sb, tb = np.asarray(b["window_ce_sum"], float), np.asarray(b["window_tokens"], float)
    assert len(sa) == len(sb) and np.array_equal(ta, tb)
    n = len(sa); idx = rng.integers(0, n, size=(B, n))
    d = sb[idx].sum(1) / tb[idx].sum(1) - sa[idx].sum(1) / ta[idx].sum(1)
    pt = sb.sum() / tb.sum() - sa.sum() / ta.sum()
    lo, hi = np.percentile(d, [2.5, 97.5])
    return [float(pt), float(lo), float(hi)], n
def jl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
def build(paths, out):
    rng = np.random.default_rng(SEED)
    D = {"label": "EXPLORATORY extension outside the registered study (MI300X 5B-token budget); single runs per cell",
         "ci_method": f"paired window bootstrap, {B} resamples, seed {SEED}, 95% percentile; CE = sum(window CE sums)/sum(tokens)",
         "sources": paths}
    # stage 2: held-out milestones
    W2 = jl(paths["windows_stage2"]); idx = {(w["model"], w["step"], w["set"]): w for w in W2}
    D["stage2_heldout"] = {}
    for s_ in ("val09", "val10"):
        for step in (1908, 3816, 7632, 11448, 19080):
            a, b = idx[("moe", step, s_)], idx[("nestor", step, s_)]
            ci, n = paired_ci(a, b, rng)
            D["stage2_heldout"][f"{s_}_{step}"] = {"tokens_B": round(step * 262144 / 1e9, 4), "moe": a["ce"], "nestor": b["ce"],
                                                    "nestor_minus_moe": ci, "windows": n, "tokens": a["tokens"]}
    # stage 2: training-loss gap, 1000-step windows
    pat = re.compile(r"Step (\d+) \| train/loss: ([\d.]+)")
    TL = {m: {int(s): float(l) for s, l in pat.findall(open(paths[f"train_log_{m}"], encoding="utf-8", errors="replace").read())} for m in ("moe", "nestor")}
    D["stage2_trainloss_gap"] = []
    for lo in range(0, 19080, 1000):
        ks = [k for k in TL["nestor"] if lo < k <= lo + 1000 and k in TL["moe"]]
        if len(ks) >= 50:
            d = [TL["nestor"][k] - TL["moe"][k] for k in ks]
            D["stage2_trainloss_gap"].append({"steps": [lo + 1, lo + 1000], "mid_tokens_B": round((lo + 500) * 262144 / 1e9, 4),
                                              "mean_gap": st.mean(d), "sd": st.stdev(d), "n_logged": len(ks)})
    D["stage2_final_train_loss"] = {m: TL[m][max(TL[m])] for m in ("moe", "nestor")}
    # registered 0.5B end-of-schedule held-out values
    ref = json.load(open(paths["reference_values"], encoding="utf-8"))["eval_4k_fp32"]
    D["registered_0p5B_heldout"] = {"nestor": ref["nestor"]["local"], "moe_b1": ref["moe_b1"]["local"], "moe_b2": ref["moe_b2"]["h100"],
                                    "note": "fully decayed 0.5B-token runs of the registered study (separate schedule)"}
    # long context: stage 1 (0.5B bases) and stage C5b (5B bases)
    def longctx(wpath, rows_paths, tag):
        out = {}
        rows = [r for p in rows_paths for r in jl(p)]
        ce = {((r.get("model") or r.get("experiment")), int(r["S"]), r["setting"]): r["ce"] for r in rows}
        W = {(w.get("experiment") or w.get("model"), int(w.get("S") or w.get("block")), w.get("setting")): w for w in jl(wpath)} if wpath and os.path.exists(wpath) else {}
        for S in (8192, 16384):
            for setting in ("equal_tokens", "equal_flops_new"):
                m, n_ = ("moe_100m", S, "equal_tokens"), ("nestor_100m", S, setting)
                e = {"moe": ce.get(m), "nestor": ce.get(n_), "nestor_minus_moe_point": (ce[n_] - ce[m]) if (m in ce and n_ in ce) else None}
                if m in W and n_ in W:
                    e["nestor_minus_moe"], e["windows"] = paired_ci(W[m], W[n_], rng)
                else:
                    e["nestor_minus_moe"], e["windows"] = None, None
                out[f"{S}_{setting}"] = e
        return out
    D["stage1_longctx_from_0p5B"] = longctx(paths["windows_longctx_stage1"], paths["stageC_rows_0p5B"], "0p5B")
    D["stageC5b_longctx_from_5B"] = longctx(paths.get("windows_longctx_c5b"), paths["stageC_rows_5B"], "5B")
    # stage B (forgetting/gain)
    D["stageB_5B"] = json.load(open(paths["stageB5b_window_ci"], encoding="utf-8"))
    json.dump(D, open(out, "w", encoding="utf-8"), indent=1)
    return D


if __name__ == "__main__":
    # Standalone entry point for the published repository: the inputs of the original run, read from their published
    # copies. The paths are relative to the extension_5b/ folder and are written into the field "sources" as they are.
    import argparse
    ap = argparse.ArgumentParser(description="Rebuild results/mi300x_extension_data.json from the published result files.")
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), help="the extension_5b/ folder")
    ap.add_argument("--out", default=os.path.join("results", "mi300x_extension_data.json"), help="output file, relative to --root")
    a = ap.parse_args()
    os.chdir(a.root)
    paths = {
        "windows_stage2": "results/mi300x/windows/windows_stage2.jsonl",
        "windows_longctx_stage1": "results/mi300x/windows/windows_longctx_stage1.jsonl",
        "windows_longctx_c5b": "results/mi300x/windows/windows_longctx_c5b.jsonl",
        "train_log_moe": "results/mi300x/logs/stage2_moe_lt5b.train.log",
        "train_log_nestor": "results/mi300x/logs/stage2_nestor_lt5b.train.log",
        "reference_values": "code/bundle/ref/reference_values.json",
        "stageC_rows_0p5B": ["results/mi300x/stageC_mi300x_moe.jsonl", "results/mi300x/stageC_mi300x_nestor.jsonl"],
        "stageC_rows_5B": ["results/mi300x/stageC5b_mi300x_moe.jsonl", "results/mi300x/stageC5b_mi300x_nestor.jsonl"],
        "stageB5b_window_ci": "results/stageB5b/stageB5b_window_ci.json",
    }
    build(paths, a.out)
