"""Window-bootstrap 95% CIs for the 5B-base stage-B repeat: the counterpart of results/stageB_window_ci.json.

Method = the producer of the registered record (results/stageB_window_ci.json, reproduced
by paper/v1/scripts/fig_repro_ci.py): token-weighted CE per set from the 500 even 4096-token windows; forgetting =
CE_after(dclm09) - CE_before(dclm09), gain = CE_before(target) - CE_after(target); 4000 percentile-bootstrap resamples,
numpy default_rng(20261114), draw order idx_d (500 DCLM windows, shared by all corpora and models), then idx_t[c] for
pg19, owm, algstack, fw2de. The draws do not depend on the models, so the 5B resamples are the very index arrays used for
the registered 0.5B record (paired by window across models AND across the two base budgets).
  --check-registered: recompute the registered record from <project>/stageB_windows and require every value within 1e-12.
Adds (new keys, structure of the record otherwise unchanged): pct_of_moe (100*(F_N-F_M)/F_M, same resamples), windows
identity vs the registered window files, and cross_budget (5B minus 0.5B values on the same resamples)."""
import argparse, datetime, json, os, sys
import numpy as np

COR = ["pg19", "owm", "algstack", "fw2de"]
B, SEED = 4000, 20261114

def load(sbw, e, tag, s):
    z = np.load(os.path.join(sbw, e, tag, f"ckpt__{s}.npz"))
    return z["ce_sum"].astype(np.float64), z["n_tok"].astype(np.float64), z["hash"], z["starts"]

def ce(cs, nt, idx=None):
    if idx is None:
        return cs.sum() / nt.sum()
    return cs[idx].sum(1) / nt[idx].sum(1)

def ci(bs):
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return [float(lo), float(hi)]

def draws():
    rng = np.random.default_rng(SEED)
    idx_d = rng.integers(0, 500, size=(B, 500))
    idx_t = {c: rng.integers(0, 500, size=(B, 500)) for c in COR}
    return idx_d, idx_t

def compute(sbw, exps, idx_d, idx_t):
    D, href = {}, {}
    for e in exps:
        for c in COR:
            for kind, tag in (("before", "base"), ("after", f"adapt_{c}")):
                for s in ("dclm09", c):
                    cs, nt, h, st = load(sbw, e, tag, s)
                    D[(e, kind, c, s)] = (cs, nt)
                    href.setdefault(s, (h, st))
                    assert np.array_equal(href[s][0], h) and np.array_equal(href[s][1], st), (e, tag, s)
    res = {}
    for e in exps:
        F, G = {}, {}
        for c in COR:
            a, b = D[(e, "after", c, "dclm09")], D[(e, "before", c, "dclm09")]
            F[c] = (ce(*a) - ce(*b), ce(*a, idx_d) - ce(*b, idx_d))
            a, b = D[(e, "before", c, c)], D[(e, "after", c, c)]
            G[c] = (ce(*a) - ce(*b), ce(*a, idx_t[c]) - ce(*b, idx_t[c]))
        fm = (np.mean([F[c][0] for c in COR]), np.mean([F[c][1] for c in COR], axis=0))
        gm = (np.mean([G[c][0] for c in COR]), np.mean([G[c][1] for c in COR], axis=0))
        res[e] = (F, G, fm, gm)
    return res, href

def record(res, exps, others, source):
    out = {"created": datetime.datetime.now().isoformat(timespec="seconds"), "source": source,
           "method": "token-weighted CE per set; forgetting = CE_after(dclm09) - CE_before(dclm09); gain = CE_before(target) - CE_after(target); 95% percentile CIs from 4000 window-bootstrap resamples (seed 20261114), DCLM windows resampled jointly across corpora and models (paired); window-sampling uncertainty only, single runs, no seed replication",
           "per_model": {}, "differences_vs_moe": {}}
    for e in exps:
        F, G, fm, gm = res[e]
        out["per_model"][e] = {"mean_forgetting": [float(fm[0])] + ci(fm[1]), "mean_gain": [float(gm[0])] + ci(gm[1]),
                               "forgetting": {c: [float(F[c][0])] + ci(F[c][1]) for c in COR},
                               "gain": {c: [float(G[c][0])] + ci(G[c][1]) for c in COR}}
    m = res["moe_100m"]
    for a in others:
        dF = (res[a][2][0] - m[2][0], res[a][2][1] - m[2][1])
        dG = (res[a][3][0] - m[3][0], res[a][3][1] - m[3][1])
        out["differences_vs_moe"][a] = {"mean_forgetting": [float(dF[0])] + ci(dF[1]),
                                        "mean_forgetting_pct": float(100 * dF[0] / m[2][0]),
                                        "mean_gain": [float(dG[0])] + ci(dG[1]),
                                        "forgetting": {c: [float(res[a][0][c][0] - m[0][c][0])] + ci(res[a][0][c][1] - m[0][c][1]) for c in COR}}
    out["paper_table6_5B"] = {"mean_forgetting": {"nestor": 0.254, "moe": 0.261, "dense": 0.316},
                              "mean_gain": {"nestor": 0.732, "moe": 0.734, "dense": 0.735}}
    return out

def pct(num, den):
    return [float(100 * (num[0] - den[0]) / den[0])] + ci(100 * (num[1] - den[1]) / den[1])

def gain_pct(num, den):
    return [float(100 * (num[0] - den[0]) / den[0])] + ci(100 * (num[1] - den[1]) / den[1])

def compare(rec, ref, tol=1e-12):
    n, bad = 0, []
    def walk(x, y, path):
        nonlocal n
        if isinstance(y, dict):
            for k in y:
                walk(x[k], y[k], path + "." + k)
        elif isinstance(y, list):
            for i, (p, q) in enumerate(zip(x, y)):
                n += 1
                if abs(p - q) > tol: bad.append((path, i, p, q))
        elif isinstance(y, float):
            n += 1
            if abs(x - y) > 1e-9: bad.append((path, x, y))
    walk(rec["per_model"], ref["per_model"], "per_model")
    walk(rec["differences_vs_moe"], ref["differences_vs_moe"], "differences_vs_moe")
    return n, bad

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=r".")
    ap.add_argument("--windows5b", default="extension_5b/results/stageB5b/stageB_windows")
    ap.add_argument("--out", default="")
    ap.add_argument("--check-registered", action="store_true")
    a = ap.parse_args()
    idx_d, idx_t = draws()
    reg_sbw = os.path.join(a.project, "stageB_windows")
    reg_rec = json.load(open(os.path.join(a.project, "results", "stageB_window_ci.json"), encoding="utf-8"))
    res05, href05 = compute(reg_sbw, ["dense_100m", "moe_100m", "nestor_100m"], idx_d, idx_t)
    rec05 = record(res05, ["dense_100m", "moe_100m", "nestor_100m"], ("dense_100m", "nestor_100m"), reg_rec["source"])
    n, bad = compare(rec05, reg_rec)
    print(f"registered record recomputed: {n} values compared, {len(bad)} differ (tol 1e-12)")
    if bad:
        print(bad[:5]); sys.exit(3)
    if a.check_registered:
        sys.exit(0)
    exps = ["moe_100m", "nestor_100m"]
    res5, href5 = compute(a.windows5b, exps, idx_d, idx_t)
    same_windows = {s: bool(np.array_equal(href5[s][0], href05[s][0]) and np.array_equal(href5[s][1], href05[s][1])) for s in href5}
    assert all(same_windows.values()), same_windows
    rec5 = record(res5, exps, ("nestor_100m",),
                  a.windows5b.replace("\\", "/") + "/<exp>/{base,adapt_<corpus>}/ckpt__{dclm09,<corpus>}.npz (500 even windows of 4096 tokens; target sets = evaluation half of each target test bin); bases = MI300X 5B-token final exports (moe_100m_lt5b_final_slim.pt, nestor_100m_lt5b_final_slim.pt)")
    m5, n5 = res5["moe_100m"], res5["nestor_100m"]
    m05, n05 = res05["moe_100m"], res05["nestor_100m"]
    rec5["pct_of_moe"] = {"note": "100*(X_NESTOR - X_MoE)/X_MoE, [point, lo95, hi95], same paired resamples (ratio of means for the four-corpus mean, as fig_repro_ci.py)",
                          "forgetting": {"mean": pct(n5[2], m5[2]), **{c: pct(n5[0][c], m5[0][c]) for c in COR}},
                          "gain": {"mean": gain_pct(n5[3], m5[3]), **{c: gain_pct(n5[1][c], m5[1][c]) for c in COR}}}
    rec5["windows"] = {"identical_to_registered_0p5B": same_windows, "n_windows": 500, "block": 4096,
                       "dclm09": "data/dclm/dclm_val.bin, 2,048,000 tokens, even", "targets": "evaluation half (span 0.5-1; pg19 split at a document boundary) of data/domain/<c>_test.bin, 2,048,000 tokens, even"}
    def d(x, y):  # 5B minus 0.5B on the same resamples
        return [float(x[0] - y[0])] + ci(x[1] - y[1])
    cb = {"note": "5B-base value minus 0.5B-base value, [point, lo95, hi95]; same windows and the same 4000 resamples for both budgets (paired); window-sampling uncertainty only",
          "per_model": {}, "nestor_minus_moe": {}}
    for e, r5, r05 in (("moe_100m", m5, m05), ("nestor_100m", n5, n05)):
        cb["per_model"][e] = {"mean_forgetting": d(r5[2], r05[2]), "mean_gain": d(r5[3], r05[3]),
                              "forgetting": {c: d(r5[0][c], r05[0][c]) for c in COR}, "gain": {c: d(r5[1][c], r05[1][c]) for c in COR}}
    diff5 = (n5[2][0] - m5[2][0], n5[2][1] - m5[2][1]); diff05 = (n05[2][0] - m05[2][0], n05[2][1] - m05[2][1])
    cb["nestor_minus_moe"]["mean_forgetting"] = d(diff5, diff05)
    cb["nestor_minus_moe"]["forgetting"] = {c: d((n5[0][c][0] - m5[0][c][0], n5[0][c][1] - m5[0][c][1]),
                                                 (n05[0][c][0] - m05[0][c][0], n05[0][c][1] - m05[0][c][1])) for c in COR}
    p5 = (100 * diff5[0] / m5[2][0], 100 * diff5[1] / m5[2][1]); p05 = (100 * diff05[0] / m05[2][0], 100 * diff05[1] / m05[2][1])
    cb["nestor_minus_moe"]["mean_forgetting_pct_points"] = d(p5, p05)
    gd5 = (n5[3][0] - m5[3][0], n5[3][1] - m5[3][1]); gd05 = (n05[3][0] - m05[3][0], n05[3][1] - m05[3][1])
    cb["nestor_minus_moe"]["mean_gain"] = d(gd5, gd05)
    rec5["cross_budget_vs_0p5B"] = cb
    def gdiff(n_, m_):
        return {"mean": [float(n_[3][0] - m_[3][0])] + ci(n_[3][1] - m_[3][1]),
                **{c: [float(n_[1][c][0] - m_[1][c][0])] + ci(n_[1][c][1] - m_[1][c][1]) for c in COR}}
    rec5["gain_differences_vs_moe"] = {"note": "gain_NESTOR - gain_MoE per corpus and four-corpus mean, [point, lo95, hi95], same resamples",
                                       "nestor_100m": gdiff(n5, m5)}
    rec5["registered_0p5B_extras"] = {
        "source": "recomputed from the registered window files stageB_windows (registered record reproduced: %d values within 1e-12)" % n,
        "pct_of_moe": {"forgetting": {"mean": pct(n05[2], m05[2]), **{c: pct(n05[0][c], m05[0][c]) for c in COR}},
                       "gain": {"mean": gain_pct(n05[3], m05[3]), **{c: gain_pct(n05[1][c], m05[1][c]) for c in COR}}},
        "gain_differences_vs_moe": {"nestor_100m": gdiff(n05, m05)}}
    out = a.out or os.path.join(a.project, "results", "stageB5b_window_ci.json")
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(rec5, fh, indent=1)
    os.replace(tmp, out)
    print(f"written {out}")
