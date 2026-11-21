"""fill_exp.py -- fills of the exploratory extension to the 5B-token budget (paper v1.7.0; v1.1 for paper v1.7.1).

The extension lies outside the registered study: one MoE and one NESTOR model pretrained on 5B DCLM tokens on a rented
AMD Instinct MI300X, context extension from the registered 0.5B-token bases and from the 5B-token bases on the same
accelerator, and stage B repeated from the 5B-token bases on the local GPU. Every number of its text is a fill of this
script, so that a new version of the extension's data file changes the text, the tables and the ledger together.

Inputs (paper root):
  data/mi300x_extension_data.json  the extension's data file (v1; v2 adds the intervals of the context-extension rows
                                   from the 5B-token bases), built by the extension's build_data.py
  data/exp5b_facts.json            curated facts that the data file does not hold, each with its source
  data/stageB5b_continual.jsonl    full evaluations of stage B from the 5B-token bases (run_continual.py records)
  data/reproduction_stageA.json, data/stageB_window_ci.json, data/stageC_results.json
                                   registered values, read for cross-checks only (no registered value is printed here)
Outputs:
  fills/exp_fills.tex       one \setfill{ID}{text} per slot (macros.tex loads it if it exists)
  fills/exp_manifest.json   every filled ID with its text, fields and the data version
  data/exp5b_values.json    every value that the fills and tables print, at full precision
  tables/exp5b_heldout.tex, tables/exp5b_ctx.tex, tables/exp5b_stageB.tex   generated tables of Appendix J
  scripts/placeholders_exp.json   slot descriptions for write_ledger_md.py
  scripts/ledger_manual.json      with --ledger: one 'token@fills/exp_fills.tex' entry per printed number
--integrate (once, idempotent): the text changes of v1.7.0, the new section and appendix files, and the hooks in
macros.tex, build_ledger.py, check_paper.py and write_ledger_md.py.
--integrate-v171 (once, idempotent): the text changes of v1.7.1 in the section files, the two abstract texts of
scripts/final_texts_core.json and the header of the claims ledger.
--check: rebuilds every output in memory and reports whether the files on disk are identical (exit 1 if not).

v1.1 (paper v1.7.1, review of v1.7.0): single-seed qualifier in ABS.exp; EXP.traj gives the two differences from the
preprint's three-decimal losses; EXP.stageB gives the between-seed scale of the registered MoE bases (facts
'between_seed_moe_0p5B'); the C3 group means printed in sections/07_discussion.tex come from the facts ('c3_nestor_0p5B')
and get ledger entries (SECTION_TOKENS); wording of EXP.ctx, EXP.fig.budget, EXP.devA and EXP.app.dev; the reproduction checks of
EXP.setup and EXP.ctx as largest differences, because their maxima lie above the printed roundings; the manifest
records every (token, field) pair of each fill, and check_paper.py verifies them against data/exp5b_values.json.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # works with PYTHONSAFEPATH=1
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

VERSION = "fill_exp.py v1.1 (paper v1.7.1)"
OUT = {"fills": "fills/exp_fills.tex", "manifest": "fills/exp_manifest.json", "values": "data/exp5b_values.json",
       "placeholders": "scripts/placeholders_exp.json", "held": "tables/exp5b_heldout.tex", "ctx": "tables/exp5b_ctx.tex",
       "stageB": "tables/exp5b_stageB.tex"}
SRC = {"data": "data/mi300x_extension_data.json", "facts": "data/exp5b_facts.json", "full_eval": "data/stageB5b_continual.jsonl",
       "stageA": "data/reproduction_stageA.json", "stageB": "data/stageB_window_ci.json", "stageC": "data/stageC_results.json"}
STEPS = (1908, 3816, 7632, 11448, 19080)
CORPORA = (("pg19", "Books"), ("owm", "Mathematics"), ("algstack", "Code"), ("fw2de", "German"))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_atomic(path, text):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def jl(p):
    with open(p, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


# ----------------------------------------------------------------------------- values
def values(root):
    """every printed value, at full precision, from the inputs; cross-checks against the registered files"""
    D = json.loads((root / SRC["data"]).read_text(encoding="utf-8"))
    F = json.loads((root / SRC["facts"]).read_text(encoding="utf-8"))
    SBR = json.loads((root / SRC["stageB"]).read_text(encoding="utf-8"))
    SCR = json.loads((root / SRC["stageC"]).read_text(encoding="utf-8"))
    V = {"label": "values printed by scripts/fill_exp.py (exploratory extension to the 5B-token budget, outside the registered study)",
         "sources": {k: {"path": v, "sha256": sha256(root / v)} for k, v in SRC.items() if (root / v).exists()}}
    # data version: v2 holds intervals for the context-extension rows from the 5B-token bases
    c5 = D["stageC5b_longctx_from_5B"]
    V["data_version"] = "v2" if all(c5[k].get("nestor_minus_moe") for k in c5) else "v1"
    # platform check, budget rule, run times, cost
    V["s0"] = {k: F["stage0"][k] for k in ("max_eval_abs_diff", "max_train_abs_diff", "eval_rows", "train_rows")}
    V["decision"] = {k: F["decision"][k] for k in ("budget_h", "margin", "s_moe", "s_nestor", "s_moe_concurrent", "s_nestor_concurrent",
                                                  "W_seq_5B_h", "W_con_5B_h", "steps", "warmup", "remeasure_min")}
    assert F["decision"]["mode"] == "sequential" and F["decision"]["target"] == "5B"
    assert not (V["decision"]["W_con_5B_h"] < V["decision"]["margin"] * V["decision"]["W_seq_5B_h"]), "rule would choose concurrent"
    P = F["pretraining"]
    V["pre"] = {"moe_wall_h": P["moe_wall_h"], "nestor_wall_h": P["nestor_wall_h"], "moe_sps": P["moe_sec_per_step_median"],
                "nestor_sps": P["nestor_sec_per_step_median"], "sps_ratio": P["nestor_sec_per_step_median"] / P["moe_sec_per_step_median"],
                "tokens_per_step": P["tokens_per_step"], "final_train_loss": D["stage2_final_train_loss"],
                "accelerator_memory_GB": F["accelerator"]["memory_GB"]}
    V["cost"] = dict(F["cost"]); V["cost"]["local_gpu_h"] = F["stageB"]["gpu_span_h"]
    V["cost"].pop("source", None)
    # stage 2: held-out milestones and the training-loss gap
    H = D["stage2_heldout"]
    V["held"] = {s: {str(st): {"tokens_B": H[f"{s}_{st}"]["tokens_B"], "moe": H[f"{s}_{st}"]["moe"], "nestor": H[f"{s}_{st}"]["nestor"],
                               "d": H[f"{s}_{st}"]["nestor_minus_moe"], "windows": H[f"{s}_{st}"]["windows"]} for st in STEPS} for s in ("val09", "val10")}
    for s in ("val09", "val10"):
        for st in STEPS:
            e = V["held"][s][str(st)]
            assert abs(e["d"][0] - (e["nestor"] - e["moe"])) < 1e-9 and e["d"][1] <= e["d"][0] <= e["d"][2]
    G = D["stage2_trainloss_gap"]
    pos = [w for w in G if w["mean_gap"] > 0]; neg = [w for w in G if w["mean_gap"] < 0]
    last_pos = max(w["steps"][1] for w in pos); first_neg = min(w["steps"][0] for w in neg)
    assert first_neg == last_pos + 1 and all(w["mean_gap"] < 0 for w in G if w["steps"][0] >= first_neg) and all(w["mean_gap"] > 0 for w in G if w["steps"][1] <= last_pos)
    V["gap"] = {"last_positive_step": last_pos, "last_positive_tokens_B": last_pos * P["tokens_per_step"] / 1e9, "window_steps": 1000,
                "windows": [{"mid_tokens_B": w["mid_tokens_B"], "mean_gap": w["mean_gap"]} for w in G]}
    # registered 0.5B held-out (cross-check only)
    R = D["registered_0p5B_heldout"]
    V["reg_held_0p5B"] = {"nestor_minus_moe_b1": R["nestor"]["val09"] - R["moe_b1"]["val09"], "nestor_minus_moe_b2": R["nestor"]["val09"] - R["moe_b2"]["val09"]}
    # context extension
    def ctx(block):
        out = {}
        for S in ("8192", "16384"):
            et, ef = block[f"{S}_equal_tokens"], block[f"{S}_equal_flops_new"]
            out[S] = {"moe": et["moe"], "nestor_tok": et["nestor"], "nestor_flops": ef["nestor"],
                      "d_tok": et["nestor_minus_moe"] or [et["nestor_minus_moe_point"], None, None],
                      "d_flops": ef["nestor_minus_moe"] or [ef["nestor_minus_moe_point"], None, None]}
            for k, e in (("d_tok", et), ("d_flops", ef)):
                assert abs(out[S][k][0] - (e["nestor"] - e["moe"])) < 1e-9
        return out
    V["ctx"] = {"from_0p5B": ctx(D["stage1_longctx_from_0p5B"]), "from_5B": ctx(c5),
                "steps": F["context_extension"]["steps_equal_tokens"], "steps_flops": F["context_extension"]["steps_equal_flops"],
                "r_S": F["context_extension"]["r_S"], "protected_files": F["context_extension"]["protected_files_unchanged"]}
    reg = {int(r["S"]): r["ce_chunked_eval"] for r in SCR["rows"] if r["model"] == "moe_100m"}
    V["ctx"]["moe_repro_max_abs_diff"] = max(abs(V["ctx"]["from_0p5B"][str(S)]["moe"] - reg[S]) for S in (8192, 16384))
    assert V["ctx"]["moe_repro_max_abs_diff"] < 1e-3
    for S, n in F["context_extension"]["steps_equal_flops"].items():
        assert n == math.ceil(F["context_extension"]["steps_equal_tokens"] / F["context_extension"]["r_S"][S])
    # stage B from the 5B-token bases (window values, registered convention) and the full evaluations
    B = D["stageB_5B"]
    assert all(B["windows"]["identical_to_registered_0p5B"].values())
    reg_pct = SBR["differences_vs_moe"]["nestor_100m"]["mean_forgetting_pct"]
    assert abs(B["registered_0p5B_extras"]["pct_of_moe"]["forgetting"]["mean"][0] - reg_pct) < 1e-9
    PM = B["per_model"]
    V["sb"] = {"F_moe": PM["moe_100m"]["mean_forgetting"], "F_nestor": PM["nestor_100m"]["mean_forgetting"],
               "G_moe": PM["moe_100m"]["mean_gain"], "G_nestor": PM["nestor_100m"]["mean_gain"],
               "dF": B["differences_vs_moe"]["nestor_100m"]["mean_forgetting"],
               "pctF": B["pct_of_moe"]["forgetting"], "pctG": B["pct_of_moe"]["gain"],
               "pctF_0p5B": B["registered_0p5B_extras"]["pct_of_moe"]["forgetting"],
               "pctG_0p5B": B["registered_0p5B_extras"]["pct_of_moe"]["gain"],
               "cross_pp": B["cross_budget_vs_0p5B"]["nestor_minus_moe"]["mean_forgetting_pct_points"],
               "corpus": {c: {"F_moe": PM["moe_100m"]["forgetting"][c], "F_nestor": PM["nestor_100m"]["forgetting"][c],
                              "G_moe": PM["moe_100m"]["gain"][c], "G_nestor": PM["nestor_100m"]["gain"][c]} for c, _ in CORPORA},
               "windows": B["windows"]["n_windows"]}
    cb = B["cross_budget_vs_0p5B"]["per_model"]
    for m in ("moe_100m", "nestor_100m"):
        assert cb[m]["mean_forgetting"][1] > 0 and cb[m]["mean_gain"][2] < 0, "both models forget more and gain less from 5B bases"
    assert all(V["sb"]["pctF"][c][1] > 0 for c, _ in CORPORA), "NESTOR forgets more on every corpus at 5B"
    assert V["sb"]["pctF_0p5B"]["owm"][2] < 0, "NESTOR forgot less on mathematics from the 0.5B-token bases"
    # full evaluations of run_continual (first 2,000,000 tokens of each test bin): gains
    rec = {r["key"]: r for r in jl(root / SRC["full_eval"])}
    def full_gain(m):
        gs = [rec[f"B|{m}|before|{c}"]["ce"] - rec[f"B|{m}|after|{c}|target"]["ce"] for c, _ in CORPORA]
        return sum(gs) / len(gs)
    gm, gn = full_gain("moe_100m"), full_gain("nestor_100m")
    V["sb"]["full_gain"] = {"moe": gm, "nestor": gn, "d": gn - gm, "pct": 100 * (gn - gm) / gm}
    V["stageB"] = {k: F["stageB"][k] for k in ("runs", "config_fields_differing", "registered_files_snapshot", "registered_values_reproduced",
                                              "reproduction_tolerance", "idle_rule_memory_MiB", "idle_rule_power_W")}
    # preprint values (quoted from its full text; data/exp5b_facts.json "preprint"), compared with the extension
    PP = F["preprint"]
    SAR = json.loads((root / SRC["stageA"]).read_text(encoding="utf-8"))
    for k in ("dense", "moe", "nestor"):
        assert abs(PP["heldout_4k_5B_100M"][k] - SAR["paper_table3_5B_tokens_heldout"][k]) < 5e-4, "preprint Table 3 values"
    t6 = PP["table6_mean_forgetting"]
    assert t6 == {k: B["paper_table6_5B"]["mean_forgetting"][k] for k in ("nestor", "moe")}, "preprint Table 6 values"
    h5 = V["held"]["val09"]["19080"]
    V["preprint"] = {"heldout": PP["heldout_4k_5B_100M"], "ctx": PP["ctx_100M"], "ctx_steps": PP["ctx_steps_equal_tokens"],
                     "adapt": PP["adapt"], "table6": t6}
    V["pre5"] = {"d_moe": h5["moe"] - PP["heldout_4k_5B_100M"]["moe"], "d_nestor": h5["nestor"] - PP["heldout_4k_5B_100M"]["nestor"],
                 "preprint_gap": PP["heldout_4k_5B_100M"]["nestor"] - PP["heldout_4k_5B_100M"]["moe"]}
    V["pre5"]["max_abs"] = max(abs(V["pre5"]["d_moe"]), abs(V["pre5"]["d_nestor"]))
    V["pre5"]["abs_d_moe"], V["pre5"]["abs_d_nestor"] = abs(V["pre5"]["d_moe"]), abs(V["pre5"]["d_nestor"])  # v1.1: printed to four decimals
    assert float(f"{V['s0']['max_train_abs_diff']:.4f}") >= V["s0"]["max_train_abs_diff"], "v1.1: the printed bound lies below its maximum"
    V["ctx"]["preprint_d"] = {S: {"tok": PP["ctx_100M"][S]["nestor_tok"] - PP["ctx_100M"][S]["moe"],
                                  "flops_new": PP["ctx_100M"][S]["nestor_flops_new"] - PP["ctx_100M"][S]["moe"],
                                  "flops_repeated": PP["ctx_100M"][S]["nestor_flops_repeated"] - PP["ctx_100M"][S]["moe"]} for S in ("8192", "16384")}
    for S in ("8192", "16384"):
        for k in ("tok", "flops_new"):
            assert V["ctx"]["preprint_d"][S][k] < 0 and V["ctx"]["from_5B"][S]["d_tok" if k == "tok" else "d_flops"][0] < 0, "signs agree"
    V["sb"]["preprint_pct"] = 100 * (t6["nestor"] - t6["moe"]) / t6["moe"]
    # v1.1: between-seed scale of stage-B forgetting: the registered MoE bases 1 and 2 (pretraining seeds 42 and 43) after the
    # same full adaptation (data seed 101, 0.5B-token bases; descriptive), base 2 relative to base 1
    BS = F["between_seed_moe_0p5B"]
    dom = ("books", "code", "german", "math")
    assert all(BS[b][d]["rid"].endswith("_s101") for b in ("base1", "base2") for d in dom), "data seed 101"
    f1 = {d: BS["base1"][d]["F"] for d in dom}; f2 = {d: BS["base2"][d]["F"] for d in dom}
    m1, m2 = sum(f1.values()) / len(dom), sum(f2.values()) / len(dom)
    pct = {d: 100 * (f2[d] - f1[d]) / f1[d] for d in dom}
    V["bseed"] = {"mean_b1": m1, "mean_b2": m2, "pct_mean": 100 * (m2 - m1) / m1, "pct_mean_abs": abs(100 * (m2 - m1) / m1), "pct": pct,
                  "pct_min": min(pct.values()), "pct_max": max(pct.values())}
    # text: the pair's four-corpus mean difference exceeds this between-seed difference, and the single-corpus between-seed
    # range reaches the size of the pair's German and mathematics differences
    assert V["bseed"]["pct_mean_abs"] < V["sb"]["pctF"]["mean"][0]
    assert max(abs(x) for x in pct.values()) >= min(V["sb"]["pctF"]["fw2de"][0], V["sb"]["pctF"]["owm"][0])
    assert V["bseed"]["pct_min"] < 0 < V["bseed"]["pct_max"]
    # v1.1: C3 group means of the 0.5B-token NESTOR base that the Discussion prints (Table 27 gives the same values)
    C = F["c3_nestor_0p5B"]
    V["c3n"] = {k: C[k] for k in ("shared_group", "column_private", "shared_experts", "embed_head")}
    V["c3n"]["moe_routed"] = dict(C["moe_routed"])
    assert V["c3n"]["shared_group"] > V["c3n"]["column_private"], "text: the shared group removed more of the forgetting"
    return V


# ----------------------------------------------------------------------------- template engine: «path|spec» with recorded fields
import re  # noqa: E402

CONSTANTS = {  # numbers of the template text (method constants and notation), not values of the data file
    "0.5": "token budget of the registered bases (0.5B)", "1.5": "token budget of base 3 (1.5B)", "5": "token budget 5B, or a count",
    "1": "a base number, a record label (X-1) or a count", "2": "a base number, a step or a budget (2B)", "3": "a base number or a budget (3B)",
    "4": "context length 4k", "10": "a step of the MoE training-path check", "12": "the last step of the NESTOR training-path check",
    "20": "a step of the MoE training-path check", "16": "memory of the local GPU (16 GB)", "32": "context length 32k of the preprint",
    "42": "seed of the exploratory pair", "48": "steps of the stage-C recipe at equal tokens", "95": "confidence level of the intervals (95%)",
    "96": "adaptation steps of stage B", "100": "model scale (100M)", "200": "documents of the long-context evaluation",
    "500": "model scale of the preprint (500M)", "4096": "window length (4,096 tokens)", "8192": "context length S = 8,192",
    "16384": "context length S = 16,384", "1048576": "tokens per step of the stage-C recipe (1,048,576)",
    "4080": "model name of the local GPU (RTX 4080 SUPER)", "101": "data seed of the registered full adaptations (101)",
}
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
SECTION_TOKENS = {  # v1.1: numbers of section files (not of the fills) whose values this script writes; check_paper.py verifies them
    "0.842@sections/07_discussion.tex": ("c3n.shared_group", "C3 of the 0.5B-token NESTOR base: share of the forgetting removed by "
                                         "reverting the shared group (Table 27)"),
    "0.489@sections/07_discussion.tex": ("c3n.column_private", "C3 of the 0.5B-token NESTOR base: share of the forgetting removed by "
                                         "reverting the column-private group (Table 27)")}


class Tpl:
    PAT = re.compile(r"«([^|»]+)\|([^»]+)»")

    def __init__(self, V):
        self.V, self.nums, self.fields = V, {}, {}

    def get(self, path):
        o = self.V
        for part in re.findall(r"\[\d+\]|[^.\[\]]+", path):
            o = o[int(part[1:-1])] if part.startswith("[") else o[part]
        return o

    def _rec(self, fid, s, path):
        self.nums.setdefault(fid, []).append({"token": s, "field": path})
        self.fields.setdefault(fid, [])
        if path not in self.fields[fid]:
            self.fields[fid].append(path)

    @staticmethod
    def fmt(v, spec):
        if v is None:
            raise ValueError("value missing")
        if spec == "i":
            return f"{int(round(v)):,}"
        if spec == "w":                       # counts below ten in words (no number token in the text)
            n = int(round(v))
            return WORDS[n] if 0 <= n < 10 else f"{n:,}"
        if spec.startswith("e"):
            m, e = f"{v:.{int(spec[1:])}e}".split("e")
            return f"{m}\\times10^{{{int(e)}}}"
        sign = spec.startswith("s")
        nd = int(spec.lstrip("sfp"))
        return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"

    def sub(self, fid, text):
        def rep(m):
            path, spec = m.group(1), m.group(2)
            if spec.startswith("ci"):
                v = self.get(path); nd = int(spec[2:])
                lo, hi = self.fmt(v[1], f"f{nd}"), self.fmt(v[2], f"f{nd}")
                self._rec(fid, lo, path + "[1]"); self._rec(fid, hi, path + "[2]")
                return f"[{lo}, {hi}]"
            s = self.fmt(self.get(path), spec)
            self.fields.setdefault(fid, [])
            if spec == "w" and s in WORDS:
                if path not in self.fields[fid]:
                    self.fields[fid].append(path)
                return s
            self._rec(fid, s.replace("\\times10^{", "e").rstrip("}"), path)
            return s
        out = self.PAT.sub(rep, text)
        if "«" in out or "»" in out:
            raise SystemExit(f"[fill_exp] {fid}: unresolved template marker in {out[:120]!r}")
        return out


def has_ci(v):
    return v is not None and len(v) == 3 and v[1] is not None and v[2] is not None


# ----------------------------------------------------------------------------- slot texts
def slot_texts(V):
    """ID -> template; numbers as «path|spec» (f4 plain, s4 signed, p1 plain, i integer with commas, w words below ten,
    e1 scientific, ci4 interval)"""
    v2 = all(has_ci(V["ctx"]["from_5B"][S][k]) for S in ("8192", "16384") for k in ("d_tok", "d_flops"))
    T = {}
    T["ABS.exp"] = (r"Exploratory single-seed 5B-token runs gave routed-attention \nestor{} lower held-out loss than MoE but «sb.pctF.mean[0]|p1»\% more forgetting.")
    T["EXP.status"] = (r"This subsection reports work outside the registered study, planned and carried out after the registered analyses: "
                       r"no registered test, gate, label, decision or value depends on it. Every cell is a single run, so its 95\% intervals, "
                       r"from paired window-bootstrap resamples as in Section~\ref{sec:reproduction}, cover window sampling only.")
    T["EXP.setup"] = (r"We pretrained one MoE and one \nestor{} model of the 100M scale with the preprint's recipe at its full budget of 5B DCLM "
                      r"tokens: «decision.steps|i» steps of «pre.tokens_per_step|i» tokens with a warm-up of «decision.warmup|i» steps and cosine "
                      r"decay, seed 42 and the same batches in the same order for both models. The two ran one after the other on one AMD "
                      r"Instinct MI300X accelerator of the AMD Developer Cloud with «pre.accelerator_memory_GB|i»\,GB of memory, and no dense model "
                      r"was trained. On this "
                      r"platform the held-out losses of the registered 0.5B-token bases reproduced their recorded values "
                      r"(largest difference $«s0.max_eval_abs_diff|e1»$ nats), and the training losses of short reference runs matched the recorded ones within "
                      r"«s0.max_train_abs_diff|f4» nats (Appendix~\ref{app:exp5b}).")
    T["EXP.traj"] = (r"Figure~\ref{fig:exp5btraj} follows the pair through pretraining, and Table~\ref{tab:exp5bheld} gives the held-out losses at "
                     r"its checkpoints; these lie on one 5B-token cosine schedule, so only the last one has a fully decayed learning rate. On val09, "
                     r"\nestor{} minus MoE was $«held.val09.1908.d[0]|s4»$ nats $«held.val09.1908.d|ci4»$ after 0.5B tokens, "
                     r"$«held.val09.3816.d[0]|s4»$ after 1B, $«held.val09.11448.d[0]|s4»$ after 3B, its lowest value, and "
                     r"$«held.val09.19080.d[0]|s4»$ $«held.val09.19080.d|ci4»$ after 5B tokens; on val10 it was "
                     r"$«held.val10.19080.d[0]|s4»$ $«held.val10.19080.d|ci4»$ after 5B tokens. At the preprint's budget the pair agrees with the "
                     r"preprint's 100M models: after 5B tokens the val09 losses differ by «pre5.abs_d_moe|f4» nats (MoE) and «pre5.abs_d_nestor|f4» nats "
                     r"(\nestor{}) from the losses that the preprint reports for them to three decimals (Table~\ref{tab:stageA}), and \nestor{} ends "
                     r"below the MoE model by about the same margin; the "
                     r"held-out sets and the evaluation code differ, so this is agreement, not identity. The training-loss "
                     r"difference of the pair, averaged over windows of «gap.window_steps|i» steps, was positive in every window up to step "
                     r"«gap.last_positive_step|i» («gap.last_positive_tokens_B|f2»B tokens) and negative in every later window.")
    five = (r"From the 5B-token bases it was $«ctx.from_5B.8192.d_tok[0]|s4»$ $«ctx.from_5B.8192.d_tok|ci4»$ and "
            r"$«ctx.from_5B.16384.d_tok[0]|s4»$ $«ctx.from_5B.16384.d_tok|ci4»$ at equal tokens and $«ctx.from_5B.8192.d_flops[0]|s4»$ "
            r"$«ctx.from_5B.8192.d_flops|ci4»$ and $«ctx.from_5B.16384.d_flops[0]|s4»$ $«ctx.from_5B.16384.d_flops|ci4»$ at equal FLOPs")
    if not v2:
        five = (r"From the 5B-token bases it was $«ctx.from_5B.8192.d_tok[0]|s4»$ and $«ctx.from_5B.16384.d_tok[0]|s4»$ at equal tokens "
                r"and $«ctx.from_5B.8192.d_flops[0]|s4»$ and $«ctx.from_5B.16384.d_flops[0]|s4»$ at equal FLOPs, without intervals "
                r"(Appendix~\ref{app:exp5b})")
    T["EXP.ctx"] = (r"On the MI300X the stage-C recipe of Section~\ref{sec:reproduction} ran for \nestor{} at both lengths, at equal tokens and at "
                    r"equal FLOPs, where every attempt on the 16\,GB GPU had run out of memory; at equal FLOPs \nestor{} ran "
                    r"«ctx.steps_flops.8192|i» steps at $S=8{,}192$ and «ctx.steps_flops.16384|i» at $S=16{,}384$ "
                    r"(Table~\ref{tab:exp5bctx}). The MoE extensions of base~1 on this platform reproduced the values of Table~\ref{tab:stageC} "
                    r"(largest difference $«ctx.moe_repro_max_abs_diff|e1»$ nats). From the registered 0.5B-token bases, \nestor{} minus MoE was "
                    r"$«ctx.from_0p5B.8192.d_tok[0]|s4»$ nats $«ctx.from_0p5B.8192.d_tok|ci4»$ at $S=8{,}192$ and "
                    r"$«ctx.from_0p5B.16384.d_tok[0]|s4»$ $«ctx.from_0p5B.16384.d_tok|ci4»$ at $S=16{,}384$ at equal tokens, and "
                    r"$«ctx.from_0p5B.8192.d_flops[0]|s4»$ $«ctx.from_0p5B.8192.d_flops|ci4»$ and $«ctx.from_0p5B.16384.d_flops[0]|s4»$ "
                    r"$«ctx.from_0p5B.16384.d_flops|ci4»$ at equal FLOPs. " + five + r", so the extension keeps the sign of the difference "
                    r"between the bases. For its 100M models, extended for «preprint.ctx_steps|i» steps at equal tokens, the rounded values of the preprint give \nestor{} "
                    r"minus MoE of $«ctx.preprint_d.8192.tok|s3»$ nats at $S=8{,}192$ and $«ctx.preprint_d.16384.tok|s3»$ at $S=16{,}384$, and "
                    r"$«ctx.preprint_d.8192.flops_new|s3»$ and $«ctx.preprint_d.16384.flops_new|s3»$ at equal FLOPs with new documents "
                    r"\citep[Table~8]{chu2026nested}; the signs agree with ours from the 5B-token bases and the sizes are similar, but the extension "
                    r"length and the evaluation sets differ, so only signs and sizes are compared.")
    T["EXP.stageB"] = (r"Stage B was repeated from the two 5B-token bases on the 16\,GB GPU with the registered recipe, evaluation windows and "
                       r"resamples (Figure~\ref{fig:exp5bbudget}c and Table~\ref{tab:exp5bstageB}). Mean forgetting was «sb.F_moe[0]|f4» nats "
                       r"$«sb.F_moe|ci4»$ for the MoE model and «sb.F_nestor[0]|f4» $«sb.F_nestor|ci4»$ for \nestor{}: \nestor{} forgot "
                       r"$«sb.dF[0]|s4»$ nats $«sb.dF|ci4»$ more, $«sb.pctF.mean[0]|s1»\%$ $«sb.pctF.mean|ci1»$ of the MoE value, and this "
                       r"excess exceeds that from the 0.5B-token bases by «sb.cross_pp[0]|f1» percentage points $«sb.cross_pp|ci1»$ on the same "
                       r"windows. \nestor{} forgot more than the MoE model on all four corpora, including mathematics, where it had forgotten less "
                       r"from the 0.5B-token bases. For scale, the two registered MoE bases, which differ in pretraining seed, differed after the same full adaptation (data seed 101, 0.5B-token bases; descriptive) by «bseed.pct_mean_abs|f1»\% in four-corpus mean forgetting and by $«bseed.pct_min|s1»\%$ to $«bseed.pct_max|s1»\%$ on single corpora. Single-corpus differences of the size seen here for German and mathematics can therefore arise between two seeds of one architecture, whereas the four-corpus mean difference is larger than this one between-seed difference. Both models forgot more and gained less from the 5B-token bases than from the 0.5B-token bases, "
                       r"and their gains were close: \nestor{} gained $«sb.pctG.mean[0]|s1»\%$ $«sb.pctG.mean|ci1»$ more than the MoE model on "
                       r"the evaluation halves of the target test sets and «sb.full_gain.pct_abs|f1»\% less on the first two million tokens of "
                       r"each test set, which the adaptation driver evaluates. From bases on which it has the lower held-out loss, and at a nearly "
                       r"equal gain, \nestor{} thus forgot more of the pretraining corpus than the MoE model after the same adaptation. The preprint "
                       r"reports $«sb.preprint_pct|s1»\%$ \citep[Table~6]{chu2026nested}, but for 500M-scale models adapted for «preprint.adapt.steps|i» "
                       r"steps of «preprint.adapt.tokens_per_step|i» tokens at 32k context, against our 100M-scale models adapted for 96 steps of "
                       r"«pre.tokens_per_step|i» tokens at 4k context.")
    T["EXP.scope"] = (r"The extension has one seed per architecture, no dense model and no comparison at matched base loss, and its adaptations "
                      r"keep the 100M scale, the 96 steps and the 4k context of stage B, so the 500M-scale, 32k-context adaptation regime of "
                      r"the preprint is still untested. Its cost and its departures from the plan are recorded in Appendix~\ref{app:prereg} "
                      r"(X-1) and Appendix~\ref{app:exp5b}.")
    T["EXP.fig.traj"] = (r"Pretraining of the exploratory MoE and \nestor{} pair over the preprint's 5B-token schedule (one cosine schedule, seed "
                         r"42 and the same batches for both models; single runs). (a)~Held-out cross-entropy of \nestor{} minus that of the MoE "
                         r"model at the checkpoints after 0.5B, 1B, 2B, 3B and 5B tokens, on val09 (filled; the 95\% window-bootstrap intervals "
                         r"lie within the markers) and val10 (open); only the last checkpoint has a fully decayed learning rate. Diamonds mark the "
                         r"registered 0.5B-token runs, whose own schedule had fully decayed at 0.5B tokens, against MoE bases~1 and~2, and the "
                         r"triangle the difference that the preprint reports at 5B tokens (Table~\ref{tab:stageA}). (b)~Training-loss difference "
                         r"of the pair, \nestor{} minus MoE, as means over windows of 1,000 steps.")
    T["EXP.fig.budget"] = (r"Differences between \nestor{} and the MoE model from bases pretrained on 0.5B tokens (open markers: the registered "
                           r"bases of Section~\ref{sec:reproduction}) and on 5B tokens (filled markers: the exploratory pair). (a)~Held-out "
                           r"cross-entropy on val09 at the end of pretraining, at 0.5B tokens against MoE bases~1 and~2. (b)~Held-out "
                           r"cross-entropy after context extension to 8,192 and 16,384 tokens, at equal tokens (circles) and equal FLOPs "
                           r"(diamonds)" + ("" if v2 else r"; the extensions from the 5B-token bases have no interval (Appendix~\ref{app:exp5b})")
                           + r"; all runs of this panel belong to the extension. (c)~Forgetting on DCLM after the adaptations of stage B, relative to the MoE model, for the four-corpus mean "
                           r"and per corpus. Bars are 95\% paired window-bootstrap intervals (window sampling only; single runs); below zero, "
                           r"\nestor{} has the lower loss or forgets less.")
    T["EXP.edge"] = (r"On the accelerator of Section~\ref{sec:exp5b}, which has more memory, the same extensions ran, so the limit is the memory "
                     r"of the device; on that accelerator a \nestor{} pretraining step took «pre.sps_ratio|f2» times as long as an MoE step.")
    T["EXP.devA"] = (r"The registration covers bases pretrained on 0.5B tokens, 1.5B for base~3, and registers no run at the preprint's budget "
                     r"of 5B tokens. After the registered analyses, one MoE and one \nestor{} model were pretrained on 5B tokens, the "
                     r"registered 0.5B-token bases and the new ones were extended in context, and stage B was repeated from the new bases "
                     r"(Section~\ref{sec:exp5b} and Appendix~\ref{app:exp5b}), because the reproduction at 0.5B tokens could not separate a "
                     r"slow start of \nestor{} from a reproduction problem. No registered test, gate, label, decision or value changes, and "
                     r"every result of the extension is labelled exploratory. The extension used «cost.billed_h|f2» hours of one MI300X, "
                     r"counted to the end of its GPU work, at a list price of about USD «cost.rate_usd_per_h|f2» per hour, about USD «cost.usd|f0» "
                     r"for these hours, which compute credits of the AMD Developer Cloud covered; hours of the rental after the GPU work are not "
                     r"counted here. The extension also used «cost.local_gpu_h|f2» hours of the local GPU, and all these hours lie outside the "
                     r"registered budget (Appendix~\ref{app:power}).")
    T["EXP.app.intro"] = (r"This appendix documents the extension of Section~\ref{sec:exp5b}, which lies outside the registered study (record X-1 "
                          r"in Appendix~\ref{app:prereg}); none of its values enters a registered test, label or decision. Every number of "
                          r"its text and tables is written by one script from the extension's data file and from facts taken from its run "
                          r"records, and its data files, results and scripts are released in the repository of this study (Data availability "
                          r"statement).")
    T["EXP.app.platform"] = (r"Before any pretraining step, the platform check recomputed «s0.eval_rows|w» held-out evaluations of the registered "
                             r"0.5B-token bases, \nestor{} and MoE bases~1 and~2 on val09 and val10, and compared «s0.train_rows|i» training "
                             r"losses of short reference runs, the MoE model at steps 10 and 20 and \nestor{} at steps 2 to 12, with the "
                             r"recorded values; Section~\ref{sec:exp5b} gives the largest differences. The plan also listed optional rows for the "
                             r"dense model, MoE base~3 and a second configuration of \nestor{}, which were not run.")
    T["EXP.app.budget"] = (r"The plan fixed the token budget by a rule before any pretraining step: of the budgets of 5B, 3B and 2B tokens, with "
                           r"step counts scaled from the preprint's schedule, the largest whose projected wall time fitted «decision.budget_h|i» "
                           r"hours of accelerator time, with the two models trained one after the other unless training them together shortened "
                           r"the projection by more than 5\%. Measured alone, a step took «decision.s_moe|f2» s for the MoE model and "
                           r"«decision.s_nestor|f2» s for \nestor{}, and with both on the accelerator «decision.s_moe_concurrent|f2» s and "
                           r"«decision.s_nestor_concurrent|f2» s; the projections for 5B tokens were «decision.W_seq_5B_h|f2» hours one after "
                           r"the other and «decision.W_con_5B_h|f2» hours together, so the rule chose 5B tokens, trained one after the other.")
    T["EXP.app.pretrain"] = (r"The MoE model trained for «pre.moe_wall_h|f2» hours and \nestor{} for «pre.nestor_wall_h|f2» hours, at median logged "
                             r"times of «pre.moe_sps|f2» and «pre.nestor_sps|f2» s per step, and their last logged training losses were "
                             r"«pre.final_train_loss.moe|f4» and «pre.final_train_loss.nestor|f4» nats. The held-out evaluations use the "
                             r"evaluator, the fp32 precision and the 4,096-token windows of Section~\ref{sec:reproduction}, the same windows for "
                             r"both models, «held.val09.19080.windows|i» on val09 and «held.val10.19080.windows|i» on val10 (Table~\ref{tab:exp5bheld}).")
    T["EXP.app.ctx"] = (r"The extensions used the driver and recipe of stage C in a separate copy of the code with its own output folders, and a "
                        r"manifest of the «ctx.protected_files|i» files of the earlier runs, hashed before and after, showed no change. At equal "
                        r"FLOPs, \nestor{} ran the number of steps whose training FLOPs match the 48 steps of the MoE model, from the ratio of "
                        r"their costs per token, «ctx.r_S.8192|f3» at $S=8{,}192$ and «ctx.r_S.16384|f3» at $S=16{,}384$. Every model was "
                        r"evaluated on the first $S$ tokens of the same 200 documents, so the intervals of Section~\ref{sec:exp5b} come from "
                        r"paired resamples of documents (Table~\ref{tab:exp5bctx}).")
    T["EXP.app.stageB"] = (r"The «stageB.runs|w» adaptations ran on the local RTX 4080 SUPER in a separate working copy. Their trainer configurations "
                           r"equal those of the registered runs except for «stageB.config_fields_differing|w» fields that name the initial "
                           r"checkpoint, the data path and the output folder, and their code differs from the registered code in the interpreter "
                           r"path of the launcher (see below); a snapshot of the «stageB.registered_files_snapshot|i» files of the registered "
                           r"stage B, taken before and after the runs, showed no change. The evaluation windows are those of the registered stage "
                           r"B, and the analysis script first recomputed the «stageB.registered_values_reproduced|i» registered window values "
                           r"within $«stageB.reproduction_tolerance|e0»$ before it applied the same resamples to the new runs, so the comparisons "
                           r"between the budgets are paired by window (Table~\ref{tab:exp5bstageB}). As in the registered runs, the \nestor{} "
                           r"adaptations used activation checkpointing.")
    blocked = (r"A local step was planned to assemble the per-window file of the extensions from the 5B-token bases from its parts, check it "
               r"against the copy on the accelerator and compute per-run training statistics of these extensions from their logs; a safety "
               r"check of the software that runs the analysis steps blocked it, so the intervals of Section~\ref{sec:exp5b} use the per-window file assembled on "
               r"the accelerator, whose per-window means reproduce the recorded losses exactly, and no per-run training statistics of these "
               r"extensions are reported; the step needs no GPU time.")
    if not v2:
        blocked = (r"A local step was planned to assemble the per-window file of the extensions from the 5B-token bases from its parts and "
                   r"compute per-run training statistics of these extensions from their logs; a safety check of the software that runs the analysis steps blocked "
                   r"it, so these extensions have no intervals here and no per-run training statistics of them are reported; the step needs "
                   r"no GPU time.")
    T["EXP.app.dev"] = (r"The budget rule used one measurement of the two models training together; the first such measurement did not overlap "
                        r"their training steps, so it was repeated and only the repetition entered the rule; the repetition took about "
                        r"«decision.remeasure_min|w» minutes of accelerator time. The stage scripts were to start each step when the previous "
                        r"one ended; a wait in them blocked on the background loop of the GPU monitor, because that loop was not detached from "
                        r"them, which left the accelerator idle for about «cost.deadlock_idle_min|i» minutes between the two parts of the platform "
                        r"check, as its log shows, and affected no run or value; the idle "
                        r"time is part of the hours counted in record X-1. " + blocked + r" The local chain of stage B was to start when a "
                        r"utilization rule found the GPU idle; an unidentified load occupied the GPU at the planned start, and on this "
                        r"display-attached GPU the utilization rule could not pass afterwards, so it was replaced by limits on memory use "
                        r"(«stageB.idle_rule_memory_MiB|i» MiB) and board power («stageB.idle_rule_power_W|i» W) held over consecutive "
                        r"samples, which delayed the start and affected no run. The registered code was to run from a working copy whose Python "
                        r"environment is reached through a directory link; the kernel compiler rejected the linked paths, so the launcher calls "
                        r"the interpreter by its real path and sets the compiler messages to English, a one-line change of the launch code, and "
                        r"the attempt that met the error stopped before any training step, recorded no value and used less than a minute of "
                        r"GPU time.")
    T["EXP.ack"] = (r"The pretraining and context-extension runs of the exploratory extension ran on an AMD Instinct MI300X of the AMD "
                    r"Developer Cloud, and we thank AMD for the compute credits that covered them.")
    return T, v2


# ----------------------------------------------------------------------------- generated tables of Appendix J
HDR_TAB = "% generated by scripts/fill_exp.py from data/mi300x_extension_data.json (exploratory extension, outside the registered study)\n"


def _s(x, nd):
    return f"${x:+.{nd}f}$"


def _ci(v, nd):
    return f"$[{v[1]:.{nd}f}, {v[2]:.{nd}f}]$"


def table_held(V):
    rows = []
    for st in STEPS:
        a, b = V["held"]["val09"][str(st)], V["held"]["val10"][str(st)]
        assert abs(a["tokens_B"] - b["tokens_B"]) < 1e-12
        rows.append(f"{st:,} & {a['tokens_B']:.2f} & {a['moe']:.4f} & {a['nestor']:.4f} & {b['moe']:.4f} & {b['nestor']:.4f}\\\\")
    return (HDR_TAB + "\\begin{table}[t]\n\\centering\n"
            "\\caption{Held-out cross-entropy (nats per token, fp32) of the exploratory MoE and \\nestor{} models at the checkpoints of their "
            "5B-token schedule, on the windows of Section~\\ref{sec:reproduction}; only the last checkpoint has a fully decayed learning rate. "
            "Single runs; the differences between the models, with intervals, are given in Section~\\ref{sec:exp5b}.}\n"
            "\\label{tab:exp5bheld}\n\\small\n\\begin{tabular}{@{}rccccc@{}}\n\\toprule\n"
            " & & \\multicolumn{2}{c}{val09} & \\multicolumn{2}{c}{val10}\\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n"
            "Step & Tokens (billions) & MoE & \\nestor{} & MoE & \\nestor{}\\\\\n\\midrule\n" + "\n".join(rows)
            + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def table_ctx(V):
    rows = []
    for key, lab in (("from_0p5B", "0.5B tokens"), ("from_5B", "5B tokens")):
        c = V["ctx"][key]
        for j, (fld, name) in enumerate((("moe", "MoE"), ("nestor_tok", "\\nestor{}, equal tokens"), ("nestor_flops", "\\nestor{}, equal FLOPs"))):
            rows.append(f"{lab if j == 0 else ''} & {name} & {c['8192'][fld]:.4f} & {c['16384'][fld]:.4f}\\\\")
        if key == "from_0p5B":
            rows.append("\\addlinespace")
    return (HDR_TAB + "\\begin{table}[t]\n\\centering\n"
            "\\caption{Held-out cross-entropy (nats per token, fp32) after context extension on the MI300X, from the registered 0.5B-token "
            "bases (MoE base~1 and the \\nestor{} base) and from the exploratory 5B-token bases, on the first $S$ tokens of the first 200 DCLM "
            "validation documents of at least $S$ tokens, the sets of Table~\\ref{tab:stageC}. The MoE model is extended at equal tokens and "
            "\\nestor{} at equal tokens and at equal FLOPs; single runs, with the differences and their intervals in Section~\\ref{sec:exp5b}.}\n"
            "\\label{tab:exp5bctx}\n\\small\n\\begin{tabular}{@{}llcc@{}}\n\\toprule\n"
            "Bases & Model & $S=8{,}192$ & $S=16{,}384$\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def table_stageB(V):
    rows = []
    for c, lab in CORPORA:
        e, pf, pg = V["sb"]["corpus"][c], V["sb"]["pctF"][c], V["sb"]["pctG"][c]
        rows.append(f"{lab} & {e['F_moe'][0]:.3f} & {e['F_nestor'][0]:.3f} & {_s(pf[0], 1)} {_ci(pf, 1)} & {e['G_moe'][0]:.3f} & "
                    f"{e['G_nestor'][0]:.3f} & {_s(pg[0], 1)} {_ci(pg, 1)}\\\\")
    return (HDR_TAB + "\\begin{table}[t]\n\\centering\n"
            "\\caption{Stage B from the 5B-token bases, the analogue of Table~\\ref{tab:stageB}: forgetting on DCLM and gain on the target "
            "after the registered adaptation of 96 steps, per corpus, and \\nestor{} relative to the MoE model as "
            "$100\\,(X-X_{\\mathrm{MoE}})/X_{\\mathrm{MoE}}$ with 95\\% paired window-bootstrap intervals (window sampling only; single runs). "
            "The means over the four corpora are given in Section~\\ref{sec:exp5b}.}\n"
            "\\label{tab:exp5bstageB}\n\\small\n\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n"
            " & \\multicolumn{3}{c}{Forgetting (nats)} & \\multicolumn{3}{c}{Gain (nats)}\\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
            "Corpus & MoE & \\nestor{} & Relative (\\%) & MoE & \\nestor{} & Relative (\\%)\\\\\n\\midrule\n" + "\n".join(rows)
            + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


# ----------------------------------------------------------------------------- outputs
DESC = {
    "ABS.exp": "abstract sentence: held-out ordering at 5B tokens and the mean forgetting difference of stage B (stageB_5B.pct_of_moe)",
    "EXP.status": "status of Section 5.6: outside the registered study, single runs, window-sampling intervals",
    "EXP.setup": "recipe (stage2_decision), accelerator and platform check (stage0_equivalence)",
    "EXP.traj": "held-out milestones (stage2_heldout) and the sign change of the training-loss difference (stage2_trainloss_gap)",
    "EXP.ctx": "context extension from the 0.5B-token and 5B-token bases (stage1_longctx_from_0p5B, stageC5b_longctx_from_5B)",
    "EXP.stageB": "stage B from the 5B-token bases (stageB_5B) and the full evaluations of run_continual (stageB5b_continual.jsonl)",
    "EXP.scope": "scope of the extension (no numbers from the data file)",
    "EXP.fig.traj": "caption of Figure fig:exp5btraj", "EXP.fig.budget": "caption of Figure fig:exp5bbudget (v1 and v2 variants)",
    "EXP.edge": "time per pretraining step, NESTOR over MoE (training logs)",
    "EXP.ack": "acknowledgment of the AMD Developer Cloud compute credits (one slot, so that the wording can change)",
    "EXP.devA": "Appendix A record X-1 in four parts with the compute cost (billed accelerator hours, rate, local GPU hours)",
    "EXP.app.intro": "Appendix J introduction", "EXP.app.platform": "composition of the platform check (stage0_equivalence)",
    "EXP.app.budget": "token-budget rule and its inputs (stage2_decision)", "EXP.app.pretrain": "run times and final training losses",
    "EXP.app.ctx": "context-extension procedure, isolation and FLOP ratios", "EXP.app.stageB": "stage-B procedure, isolation and window identity",
    "EXP.app.dev": "departures from the plan of the extension (v1 and v2 variants of the blocked post-processing step)",
}


def build(root):
    V = values(root)
    fg = V["sb"]["full_gain"]
    assert fg["pct"] < 0
    fg["pct_abs"] = abs(fg["pct"])
    d09 = {st: V["held"]["val09"][str(st)]["d"][0] for st in STEPS}
    assert min(d09, key=d09.get) == 11448 and d09[1908] > 0 > d09[3816], "text: lowest value after 3B, sign change by 1B"
    T, v2 = slot_texts(V)
    assert set(T) == set(DESC), sorted(set(T) ^ set(DESC))
    tp = Tpl(V)
    fills = {fid: tp.sub(fid, t) for fid, t in sorted(T.items())}
    tables = {"held": table_held(V), "ctx": table_ctx(V), "stageB": table_stageB(V)}
    sha = sha256(root / SRC["data"])
    hdr = (f"% generated by scripts/fill_exp.py -- do not edit\n% source {SRC['data']} sha256 {sha}\n"
           f"% data version {V['data_version']}; facts {SRC['facts']} sha256 {sha256(root / SRC['facts'])}; {VERSION}\n")
    ftxt = hdr + "".join(f"\\setfill{{{k}}}{{{v}}}\n" for k, v in sorted(fills.items()))
    man = {"script": VERSION, "source": SRC["data"], "sha256": sha, "data_version": V["data_version"], "v2_texts": v2,
           "facts": {"path": SRC["facts"], "sha256": sha256(root / SRC["facts"])},
           "fills": {k: {"text": fills[k], "fields": tp.fields.get(k, []), "numbers": tp.nums.get(k, [])} for k in sorted(fills)},
           "tables": {OUT[k]: "generated" for k in ("held", "ctx", "stageB")}}
    ph = {k: f"scripts/fill_exp.py from `{SRC['data']}` and `{SRC['facts']}`: {DESC[k]}" for k in sorted(DESC)}
    outputs = {OUT["fills"]: ftxt, OUT["manifest"]: json.dumps(man, indent=1, ensure_ascii=False) + "\n",
               OUT["values"]: json.dumps(V, indent=1, ensure_ascii=False) + "\n", OUT["held"]: tables["held"], OUT["ctx"]: tables["ctx"],
               OUT["stageB"]: tables["stageB"], OUT["placeholders"]: json.dumps(ph, indent=1, ensure_ascii=False) + "\n"}
    return V, ftxt, tp, outputs


def ledger_entries(ftxt, tp, BL):
    """one 'token@fills/exp_fills.tex' entry per number of the fills file, as build_ledger.py tokenizes it"""
    rel = OUT["fills"]
    first = {}
    for fid in sorted(tp.nums):
        for r in tp.nums[fid]:
            first.setdefault(BL.norm(r["token"]), (fid, r))
    out, unmapped = {}, []
    for t in sorted({m.group(0) for m in BL.TOKEN.finditer(BL.visible(ftxt))}):
        k = BL.norm(t)
        if k in first:
            fid, r = first[k]
            out[f"{t}@{rel}"] = {"source": OUT["values"], "field": r["field"], "meaning": f"scripts/fill_exp.py, {fid}: {OUT['values']} {r['field']}"}
        elif t in CONSTANTS or k in CONSTANTS:
            out[f"{t}@{rel}"] = {"source": "scripts/fill_exp.py template text (constant or notation)", "field": "text (constant)",
                                 "meaning": CONSTANTS.get(t) or CONSTANTS.get(k)}
        else:
            unmapped.append(t)
    for key, (field, meaning) in SECTION_TOKENS.items():             # v1.1
        out[key] = {"source": OUT["values"], "field": field, "meaning": f"scripts/fill_exp.py: {OUT['values']} {field}; {meaning}"}
    return out, unmapped


# ----------------------------------------------------------------------------- one-time integration (anchored, idempotent)
TEXT_CHANGES = [('sections/00_abstract.tex', 'In two 100M-scale MoE bases, adapted on one 16\\,GB desktop GPU, pre-registered crossovers contrast books-adapted expert subsets tilted between code and mathematics (20 draws), and SGD against Muon on German (8 draws).\n\\resultTBD{ABS.C1} \\resultTBD{ABS.C2} \\resultTBD{ABS.cost}\n', 'In two 100M-scale bases, adapted on one 16\\,GB desktop GPU, pre-registered crossovers contrast books-adapted expert subsets tilted between code and mathematics, and SGD against Muon on German.\n\\resultTBD{ABS.C1} \\resultTBD{ABS.C2} \\resultTBD{ABS.cost} \\resultTBD{ABS.exp}\n', "abstract: sentence 3 without 'MoE', '(20 draws)' and '(8 draws)'; exploratory sentence ABS.exp added"), ('sections/00_abstract.tex', '% Measured values only; no extrapolation to edge devices. Core outcomes only (P-16).\n', "% Measured values only; no extrapolation to edge devices. Core outcomes only (P-16).\n% v1.7.0 (exploratory extension to the 5B-token budget): sentence 3 drops 'MoE', '(20 draws)' and '(8 draws)'; ABS.cost carries the\n% v1.7.0 text of scripts/final_texts_core.json and ABS.exp (scripts/fill_exp.py) adds one exploratory sentence; limit 155 words.\n", 'abstract: provenance comment'), ('sections/01_introduction.tex', 'After domain adaptation, at unmatched base loss, it forgets more than the MoE model on three of four corpora, and with its released implementation its context extension did not fit in the memory of our GPU.\nThese results come from one seed per architecture at 10\\% of the token budget, and we treat them as specific to that early-training regime.\n', "After domain adaptation from these bases, at unmatched base loss, it forgets more than the MoE model on three of four corpora, and with its released implementation its context extension did not fit in the memory of our GPU.\nAn exploratory extension outside the registered study (Section~\\ref{sec:exp5b}) repeats the comparison at the preprint's full budget of 5B tokens on a cloud accelerator: there \\nestor{} ends below the MoE model on held-out DCLM, as the preprint reports, and keeps that lead after context extension, yet after the same domain adaptation it forgets more than the MoE model on all four corpora.\nBoth comparisons rest on one seed per architecture.\n", 'introduction: the 0.5B-token findings qualified by budget; the exploratory extension summarized'), ('sections/01_introduction.tex', 'All claims concern 100M-scale models pretrained on 0.5B DCLM tokens (1.5B for the third base) and adapted for 96 steps (25.2M tokens) at 4k context with frozen routers.\n', 'All registered claims concern 100M-scale models pretrained on 0.5B DCLM tokens (1.5B for the third base) and adapted for 96 steps (25.2M tokens) at 4k context with frozen routers; the exploratory extension adds one MoE and one \\nestor{} model pretrained on 5B tokens and adapted in the same way.\n', 'introduction, scope: registered claims and the exploratory pair'), ('sections/01_introduction.tex', 'All adaptation runs and cost measurements come from one desktop GPU with 16\\,GB of memory, and no model was deployed on an edge device.\n', 'All domain adaptations and cost measurements come from one desktop GPU with 16\\,GB of memory, the exploratory pretraining and context extensions ran on the cloud accelerator, and no model was deployed on an edge device.\n', 'introduction, scope: hardware of the exploratory runs'), ('sections/04_design.tex', 'All adaptation runs and evaluations run in fp32 on the local GPU, an RTX 4080 SUPER with 16\\,GB of memory, and every run has to fit that memory.', 'All adaptation runs and evaluations of the registered study run in fp32 on the local GPU, an RTX 4080 SUPER with 16\\,GB of memory, and every run has to fit that memory.', 'design: hardware statement limited to the registered study'), ('sections/05_reproduction.tex', 'It says nothing about the sign at 5B tokens.\n', 'It says nothing about the sign at 5B tokens, which the exploratory pair of Section~\\ref{sec:exp5b} measures.\n', 'reproduction: pointer to the 5B-token pair'), ('sections/05_reproduction.tex', 'would discriminate between a slow start and a reproduction problem; neither was run.\n', 'would discriminate between a slow start and a reproduction problem; neither was run in the registered study, and the exploratory full-schedule pair at 5B tokens (Section~\\ref{sec:exp5b}) points to a slow start.\n', 'reproduction: the open question answered by the exploratory pair'), ('sections/05_reproduction.tex', 'and no second \\nestor{} base exists.\n', 'and no second \\nestor{} base at this budget exists; Section~\\ref{sec:exp5b} repeats the comparison from 5B-token bases.\n', 'reproduction, stage B: qualified by budget'), ('sections/05_reproduction.tex', '\\nestor{} has no context-extension result.\n', '\\nestor{} has no context-extension result on this GPU.\n', 'reproduction, stage C: qualified by device'), ('sections/05_reproduction.tex', "The preprint's context-extension results for \\nestor{} could therefore not be tested here, and for adaptation on one 16\\,GB GPU this is a measured memory limit of its released implementation (Section~\\ref{sec:edge}).\n", "The preprint's context-extension results for \\nestor{} could therefore not be tested within the registered study, and for adaptation on one 16\\,GB GPU this is a measured memory limit of its released implementation (Section~\\ref{sec:edge}); on a data-centre accelerator the same recipe ran (Section~\\ref{sec:exp5b}).\n", 'reproduction, stage C: the exploratory runs on the accelerator'), ('sections/06_results.tex', '% C4.result: mean beta_C4 over the C1 draws with its t-interval and the two-way bootstrap interval, overall\n% and per base, and the mean within-draw correlation.\n', '% C4.result: mean beta_C4 over the C1 draws with its t-interval and the two-way bootstrap interval, overall\n% and per base, and the mean within-draw correlation.\n\n\\input{sections/05b_exp5b}\n', 'results: new subsection on the exploratory extension (last subsection of the results)'), ('sections/06b_edge.tex', 'In this study the hardware is one desktop GPU with 16\\,GB of memory: every adaptation run, full or on an expert subset, ran on it and had to fit its memory, and no phone, embedded board or other edge device was used.\n', 'In this study the adaptation hardware is one desktop GPU with 16\\,GB of memory: every domain adaptation, full or on an expert subset, ran on it and had to fit its memory, and no phone, embedded board or other edge device was used.\n', 'edge: adaptation hardware'), ('sections/06b_edge.tex', 'while the dense and MoE models of the same scale were extended to 16,384 tokens (Section~\\ref{sec:reproduction}).\n', 'while the dense and MoE models of the same scale were extended to 16,384 tokens (Section~\\ref{sec:reproduction}). \\resultTBD{EXP.edge}\n', 'edge: the memory limit and the step time on the accelerator (slot EXP.edge)'), ('sections/06b_edge.tex', 'The desktop RTX 4080 SUPER with 16\\,GB of memory is the only hardware of the study and is far larger than', 'The desktop RTX 4080 SUPER with 16\\,GB of memory is the only hardware of these measurements and is far larger than', 'edge, limits: hardware of the measurements'), ('sections/07_discussion.tex', 'so the bearing on code generation is indirect.\n\n\\input{sections/06b_edge}', "so the bearing on code generation is indirect.\n\n\\paragraph{Token budget and the architecture comparison.}\nThe exploratory 5B-token pair of Section~\\ref{sec:exp5b} separates the two \\nestor{} findings of the reproduction.\nThe held-out deficit and the context-extension deficit belong to the 0.5B-token budget: at the preprint's budget both reverse, and the held-out difference takes about the size that the preprint reports.\nThe excess forgetting does not reverse: from 5B-token bases on which \\nestor{} has the lower held-out loss, and at a nearly equal gain, it forgets more DCLM than the MoE model after the same full adaptation, on every corpus.\nThis agrees with the C3 decomposition of the 0.5B-token \\nestor{} base, in which reverting the shared group, the parameters that every token uses, removes most of the forgetting (Appendix~\\ref{app:full}): column routing limits which column parameters a token uses, whereas full adaptation also changes the parameters that every token uses.\nThe comparison rests on single runs of one seed per architecture at the 100M scale and leaves the 500M-scale, 32k-context regime, in which the preprint reports its forgetting result, untested.\n\n\\input{sections/06b_edge}", 'discussion: new paragraph on the token budget and the architecture comparison'), ('sections/07_discussion.tex', 'The models are at the 100M scale and were pretrained on 0.5B tokens (1.5B for base~3); adaptation lasts', 'The models are at the 100M scale and were pretrained on 0.5B tokens (1.5B for base~3 and 5B for the exploratory pair); adaptation lasts', 'limitations: the exploratory budget'), ('sections/07_discussion.tex', 'so the confirmatory test of C1 covers one training stage, and the one \\nestor{} base lags the MoE bases.\n', 'so the confirmatory test of C1 covers one training stage, and the one \\nestor{} base of the registered study, pretrained on 0.5B tokens, lags the MoE bases, whereas the exploratory 5B-token \\nestor{} model leads the MoE model of the same budget in held-out loss (Section~\\ref{sec:exp5b}).\n', 'limitations: NESTOR ordering qualified by budget'), ('sections/07_discussion.tex', 'Beyond the registered protocol, larger models, longer token budgets, other languages and domains and adaptation on real edge devices are directions for future work.', 'Beyond the registered protocol and its exploratory extension, larger models, more seeds at the full token budget, other languages and domains and adaptation on real edge devices are directions for future work.', 'limitations: future work after the extension'), ('sections/07b_conclusion.tex', 'On the 16\\,GB GPU of this study, memory already limited which updates could run: with the released implementation, no \\nestor{} context-extension run fit.\n', "On the 16\\,GB GPU of this study, memory already limited which updates could run: with the released implementation, no \\nestor{} context-extension run fit, although the same runs completed on a data-centre accelerator.\nIn an exploratory pair pretrained on the preprint's 5B tokens, \\nestor{} ended below the MoE model in held-out loss, as the preprint reports, but still forgot more after the same adaptation; in this setting the lower forgetting that the preprint reports for its larger models does not appear.\n", 'conclusion: the exploratory extension'), ('sections/08_declarations.tex', 'Three of the five base pretraining runs, those of MoE base~2 (seed 43), the \\nestor{} base and the third MoE base, and their reference evaluations ran on NVIDIA H100 GPUs on Modal under its free-tier credits. All other GPU work ran on one local NVIDIA RTX 4080 SUPER, and the descriptive analyses ran on the local CPU.', 'Three of the five base pretraining runs of the registered study, those of MoE base~2 (seed 43), the \\nestor{} base and the third MoE base, and their reference evaluations ran on NVIDIA H100 GPUs on Modal under its free-tier credits. \\resultTBD{EXP.ack} All other GPU work ran on one local NVIDIA RTX 4080 SUPER, and the descriptive analyses ran on the local CPU.', 'acknowledgments: the rented accelerator'), ('sections/A_prereg.tex', 'seven execution incidents (I-1 to I-7); and one reporting deviation (R-1). Each amendment was tested before it was applied', 'seven execution incidents (I-1 to I-7); one reporting deviation (R-1); and one exploratory extension outside the registered study (X-1). Each amendment was tested before it was applied', 'Appendix A: count sentence with X-1'), ('sections/A_prereg.tex', '\\paragraph{Incident I-7.}\n\\resultTBD{FULL.dev.I7}\n', '\\paragraph{Incident I-7.}\n\\resultTBD{FULL.dev.I7}\n\n\\paragraph{Exploratory extension (X-1).}\n\\resultTBD{EXP.devA}\n', 'Appendix A: record X-1 (slot EXP.devA)'), ('sections/C_power_budget.tex', 'all adaptation runs are local,', 'all adaptation runs of the registered study are local,', 'Appendix C: hardware statement limited to the registered study'), ('sections/H_exploratory.tex', 'so no value reported in this paper was measured while they ran; their 3.5832 GPU-hours lie outside the registered plan.\n', 'so no value reported in this paper was measured while they ran; their 3.5832 GPU-hours lie outside the registered plan.\nThe exploratory extension to the 5B-token budget, also outside the registered plan, is documented in Appendix~\\ref{app:exp5b}.\n', 'Appendix I: pointer to Appendix J'), ('main.tex', '\\input{sections/H_exploratory}', '\\input{sections/H_exploratory}\n\\input{sections/J_exp5b}', 'main.tex: Appendix J'), ('sections/08_declarations.tex', 'the code is released under the MIT licence and the results under CC BY 4.0. The pre-registration', 'the code is released under the MIT licence and the results under CC BY 4.0. The data files, results and scripts of the exploratory extension to the 5B-token budget (Section~\\ref{sec:exp5b} and Appendix~\\ref{app:exp5b}) are released in the same repository. The pre-registration', 'data availability: the exploratory extension is released in the repository')]
TEXT_CHANGES += [('sections/05_reproduction.tex', '\\nestor{} ends above the MoE bases: on val09 its loss is 0.155 nats higher', 'At 0.5B tokens, \\nestor{} ends above the MoE bases: on val09 its loss is 0.155 nats higher', 'reproduction, held-out losses: the 0.5B-token budget stated in the sentence')]  # NESTOR trails MoE: budget stated in the sentence (v1.7.0)

SCRIPT_PATCHES = [('sections/macros.tex', '\\InputIfFileExists{fills/full_fills.tex}{}{}% remaining blocks: scripts/fill_full.py', '\\InputIfFileExists{fills/full_fills.tex}{}{}% remaining blocks: scripts/fill_full.py\n\\InputIfFileExists{fills/exp_fills.tex}{}{}% exploratory extension to the 5B-token budget: scripts/fill_exp.py'), ('scripts/build_ledger.py', '    if ff.exists() and ff not in seen:\n        seen.add(ff); order.append(ff)\n    return order', '    if ff.exists() and ff not in seen:\n        seen.add(ff); order.append(ff)\n    fe = ROOT / "fills" / "exp_fills.tex"  # fills of the exploratory extension (scripts/fill_exp.py): scanned for the ledger\n    if fe.exists() and fe not in seen:\n        seen.add(fe); order.append(fe)\n    return order'), ('scripts/check_paper.py', '        if unknown or bad: hard.append("full fills")\n', '        if unknown or bad: hard.append("full fills")\n    fep, fem = ROOT / "fills" / "exp_fills.tex", ROOT / "fills" / "exp_manifest.json"   # exploratory extension (scripts/fill_exp.py)\n    if fep.exists():\n        ftxt = fep.read_text(encoding="utf-8"); ids = re.findall(r"\\\\setfill\\{([^}]*)\\}", ftxt)\n        man = json.loads(fem.read_text(encoding="utf-8")) if fem.exists() else {}\n        sh = re.search(r"sha256 ([0-9a-f]{64})", ftxt)\n        slots = set(tbd) | {m.group(1) for s in vis.values() for m in re.finditer(r"\\\\filledor\\{([^}]*)\\}", s)}\n        unknown = [i for i in ids if i not in slots]\n        bad = (not sh) or sh.group(1) != man.get("sha256") or sorted(ids) != sorted(man.get("fills", {}))\n        print(f"[8] exploratory fills: {len(ids)} IDs from sha256 {sh.group(1)[:12] if sh else None}; not a slot in the text: {unknown}; manifest mismatch: {bad}")\n        if unknown or bad: hard.append("exploratory fills")\n'), ('scripts/write_ledger_md.py', '    PLACEHOLDERS.update({k: ("full", v) for k, v in json.loads(_PF.read_text(encoding="utf-8")).items()})\n', '    PLACEHOLDERS.update({k: ("full", v) for k, v in json.loads(_PF.read_text(encoding="utf-8")).items()})\n_PE = ROOT / "scripts" / "placeholders_exp.json"   # slots of the exploratory extension (scripts/fill_exp.py)\nif _PE.exists():\n    PLACEHOLDERS.update({k: ("exploratory", v) for k, v in json.loads(_PE.read_text(encoding="utf-8")).items()})\n'), ('scripts/write_ledger_md.py', '{"core": 0, "full": 1, "author": 2, "plan/freeze": 3}', '{"core": 0, "full": 1, "exploratory": 2, "author": 3, "plan/freeze": 4}'), ('scripts/write_ledger_md.py', '"# Claims ledger: paper v1.6.11"', '"# Claims ledger: paper v1.7.0"'), ('scripts/write_ledger_md.py', ' "hardware_local.json": "nvidia-smi query on the local host, 2026-11-14T00:21:38"\n}', ' "hardware_local.json": "nvidia-smi query on the local host, 2026-11-14T00:21:38",\n "mi300x_extension_data.json": "stored copy a33109f3, the data file of the exploratory extension (version and sha256 in fills/exp_manifest.json)",\n "exp5b_facts.json": "curated from the run records of the exploratory extension (the source of each block is named in the file)",\n "exp5b_values.json": "written by scripts/fill_exp.py from the two files above and data/stageB5b_continual.jsonl"\n}')]

SECTION_FILE, APPENDIX_FILE = "sections/05b_exp5b.tex", "sections/J_exp5b.tex"
SECTION_TEX = '% Exploratory extension to the 5B-token budget (paper v1.7.0), outside the registered study. Written once by\n% scripts/fill_exp.py --integrate; every number below is a fill of scripts/fill_exp.py (fills/exp_fills.tex).\n\\subsection{Exploratory extension to the 5B-token budget}\n\\label{sec:exp5b}\n\\resultTBD{EXP.status}\n\n\\paragraph{Setup.}\n\\resultTBD{EXP.setup}\n\n\\paragraph{Pretraining.}\n\\resultTBD{EXP.traj}\n\n\\begin{figure}[t]%\n\\centering\n\\includegraphics{figures/fig_exp5b_traj.pdf}\n\\caption{\\resultTBD{EXP.fig.traj}}\n\\label{fig:exp5btraj}\n\\end{figure}\n\n\\paragraph{Context extension.}\n\\resultTBD{EXP.ctx}\n\n\\paragraph{Domain adaptation.}\n\\resultTBD{EXP.stageB}\n\n\\begin{figure}[t]%\n\\centering\n\\includegraphics{figures/fig_exp5b_budget.pdf}\n\\caption{\\resultTBD{EXP.fig.budget}}\n\\label{fig:exp5bbudget}\n\\end{figure}\n\n\\paragraph{Scope.}\n\\resultTBD{EXP.scope}\n'
APPENDIX_TEX = '% Appendix J (paper v1.7.0): the exploratory extension to the 5B-token budget, outside the registered study. Written once by\n% scripts/fill_exp.py --integrate; every number is a fill of scripts/fill_exp.py or in a table that it generates.\n\\clearpage\n\\section{Exploratory extension to the 5B-token budget}\n\\label{app:exp5b}\n\\suppressfloats[t]%\n\\resultTBD{EXP.app.intro}\n\n\\paragraph{Platform check.}\n\\resultTBD{EXP.app.platform}\n\n\\paragraph{Token budget.}\n\\resultTBD{EXP.app.budget}\n\n\\paragraph{Pretraining and evaluation.}\n\\resultTBD{EXP.app.pretrain}\n\n\\input{tables/exp5b_heldout}\n\n\\paragraph{Context extension.}\n\\resultTBD{EXP.app.ctx}\n\n\\input{tables/exp5b_ctx}\n\n\\paragraph{Stage B from the 5B-token bases.}\n\\resultTBD{EXP.app.stageB}\n\n\\input{tables/exp5b_stageB}\n\n\\paragraph{Departures from the plan.}\n\\resultTBD{EXP.app.dev}\n'
ABS_COST = 'Subset updates changed 18\\% of parameters; freezing attention and embeddings saved 17\\% peak memory, but no time or energy.'


def integrate(root):
    """apply the v1.7.0 text changes and hooks (each anchor must occur exactly once, unless the change is already there),
    write the new section and appendix files, register the generated tables and data files, and set the v1.7.0 ABS.cost text"""
    staged, log = {}, []

    def current(rel):
        return staged[rel] if rel in staged else (root / rel).read_text(encoding="utf-8")

    def apply(rel, old, new):
        s = current(rel)
        if new in s:
            log.append(f"{rel}: already applied: {new[:60]!r}"); staged[rel] = s; return
        if s.count(old) != 1:
            raise SystemExit(f"[fill_exp] --integrate: anchor not found exactly once in {rel}: {old[:90]!r}; nothing written")
        staged[rel] = s.replace(old, new, 1); log.append(f"{rel}: {new[:60]!r}")
    for rel, old, new in SCRIPT_PATCHES:
        apply(rel, old, new)
    for rel, old, new, _ in TEXT_CHANGES:
        apply(rel, old, new)
    for rel, s in staged.items():                       # every anchor was found: write
        write_atomic(root / rel, s)
    for rel, tex in ((SECTION_FILE, SECTION_TEX), (APPENDIX_FILE, APPENDIX_TEX)):
        if not (root / rel).exists():
            write_atomic(root / rel, tex); log.append(f"{rel}: created")
    lsp = root / "scripts" / "ledger_sources.json"; ls = json.loads(lsp.read_text(encoding="utf-8"))
    gen = ls.setdefault("generated_tables", {})
    for key in ("held", "ctx", "stageB"):
        gen[OUT[key]] = f"{OUT[key]}, generated by scripts/fill_exp.py from {SRC['data']} (exploratory extension, outside the registered study)"
    have = {name for _, name in ls["data"]}
    for code, name in (("EXD", "mi300x_extension_data.json"), ("EXF", "exp5b_facts.json"), ("EXV", "exp5b_values.json")):
        if name not in have:
            ls["data"].append([code, name])
    write_atomic(lsp, json.dumps(ls, indent=1, ensure_ascii=False) + "\n")
    ftp = root / "scripts" / "final_texts_core.json"; ft = json.loads(ftp.read_text(encoding="utf-8"))
    e = ft["texts"]["ABS.cost"]
    if e["text"] != ABS_COST:
        e["text"] = ABS_COST
        e["item"] = e.get("item", "") + "; v1.7.0 (exploratory extension in the abstract): shortened, the saving still attributed to freezing attention and embeddings"
        e["numbers"] = {k.replace("no less time or energy", "no time or energy"): v for k, v in e.get("numbers", {}).items()}
        ft["source"] = ft.get("source", "") + " | v1.7.0: ABS.cost shortened to fit the exploratory sentence ABS.exp within 155 words (approval of the abstract trims)."
        write_atomic(ftp, json.dumps(ft, indent=1, ensure_ascii=False) + "\n"); log.append("scripts/final_texts_core.json: ABS.cost set to the v1.7.0 text")
    log.append("scripts/ledger_sources.json: generated tables and data files registered")
    return log


TEXT_CHANGES_V171 = [('sections/00_abstract.tex', 'In two 100M-scale bases, adapted on one 16\\,GB desktop GPU,', 'In two 100M-scale MoE bases, adapted on one 16\\,GB desktop GPU,', "abstract, sentence 3: 'MoE' restored (review S8)"), ('sections/05_reproduction.tex', '(Section~\\ref{sec:exp5b}) points to a slow start.', '(Section~\\ref{sec:exp5b}) is consistent with a slow start and shows no reproduction problem at the full budget.', 'reproduction: wording of the open question (review S6)'), ('sections/07_discussion.tex', 'The held-out deficit and the context-extension deficit belong to the 0.5B-token budget:', 'The held-out deficit and the context-extension deficit are specific to the 0.5B-token budget in this pair:', 'discussion: scope of the two deficits (review S7)'), ('sections/07_discussion.tex', 'This agrees with the C3 decomposition of the 0.5B-token \\nestor{} base, in which reverting the shared group, the parameters that every token uses, removes most of the forgetting (Appendix~\\ref{app:full}): column routing limits which column parameters a token uses, whereas full adaptation also changes the parameters that every token uses.', 'A possible reading comes from the C3 decomposition of the 0.5B-token \\nestor{} base, a descriptive block that makes no comparison with the MoE model: there, reverting the shared group, which lies outside the columns and whose revert effect comes mainly from the shared experts, removed more of the forgetting than reverting the column-private group (0.842 against 0.489 of $F$, Appendix~\\ref{app:full}).\nColumn routing separates only the parameters of the columns, whereas full adaptation also changes the shared parameters, which a token reaches whatever its columns.\nThis reading is a conjecture; it was not tested on the 5B-token bases.', 'discussion: the C3 reading as a conjecture, without a comparison of the architectures (review M2)'), ('sections/07b_conclusion.tex', "In an exploratory pair pretrained on the preprint's 5B tokens,", "In an exploratory single-seed pair pretrained on the preprint's 5B tokens,", 'conclusion: single-seed qualifier (review S1)'), ('sections/07b_conclusion.tex', 'the lower forgetting that the preprint reports for its larger models does not appear.', 'the lower forgetting that the preprint reports for 500M-scale models at 32k context does not appear.', "conclusion: scale and context of the preprint's result (review S1)")]
SCRIPT_PATCHES_V171 = [('scripts/write_ledger_md.py', '"# Claims ledger: paper v1.7.0"', '"# Claims ledger: paper v1.7.1"')]
FINAL_TEXTS_V171 = {  # abstract texts of scripts/final_texts_core.json: (old part, new part, note)
    "ABS.C1": ("random updates of the same experts produced 78", "random updates of those experts produced 78",
               "v1.7.1 (review M1): 'of those experts'"),
    "ABS.cost": ("saved 17\\% peak memory, but no time or energy.", "saved 17\\% peak memory, not time or energy.",
                 "v1.7.1 (review S8): 'not time or energy', so that sentence 3 names the MoE bases within 155 words")}


def integrate_v171(root):
    """apply the v1.7.1 text changes (each anchor exactly once, unless the change is already there; nothing is written
    unless every anchor is found) and the two abstract texts of scripts/final_texts_core.json"""
    staged, log = {}, []

    def current(rel):
        return staged[rel] if rel in staged else (root / rel).read_text(encoding="utf-8")
    for rel, old, new, *_ in SCRIPT_PATCHES_V171 + [(r, o, n) for r, o, n, _ in TEXT_CHANGES_V171]:
        s = current(rel)
        if new in s:
            log.append(f"{rel}: already applied: {new[:60]!r}"); staged[rel] = s; continue
        if s.count(old) != 1:
            raise SystemExit(f"[fill_exp] --integrate-v171: anchor not found exactly once in {rel}: {old[:90]!r}; nothing written")
        staged[rel] = s.replace(old, new, 1); log.append(f"{rel}: {new[:60]!r}")
    ftp = root / "scripts" / "final_texts_core.json"; ft = json.loads(ftp.read_text(encoding="utf-8")); changed = False
    for fid, (old, new, note) in FINAL_TEXTS_V171.items():
        e = ft["texts"][fid]
        if new in e["text"]:
            log.append(f"scripts/final_texts_core.json {fid}: already applied"); continue
        if e["text"].count(old) != 1:
            raise SystemExit(f"[fill_exp] --integrate-v171: {fid} text has no unique {old!r}; nothing written")
        e["text"] = e["text"].replace(old, new); e["item"] = e.get("item", "") + "; " + note; changed = True
        if fid == "ABS.cost":
            e["numbers"] = {k.replace("no time or energy", "not time or energy"): v for k, v in e.get("numbers", {}).items()}
        log.append(f"scripts/final_texts_core.json {fid}: {new!r}")
    for rel, s in staged.items():
        write_atomic(root / rel, s)
    if changed:
        ft["source"] = ft.get("source", "") + " | v1.7.1: ABS.C1 and ABS.cost wording (review of v1.7.0, items M1 and S8)."
        write_atomic(ftp, json.dumps(ft, indent=1, ensure_ascii=False) + "\n")
    return log


def main(argv=None):
    ap = argparse.ArgumentParser(description="fills of the exploratory extension to the 5B-token budget (paper v1.7.0 and v1.7.1)")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--integrate", action="store_true", help="apply the v1.7.0 text changes, new files and hooks (once, idempotent)")
    ap.add_argument("--integrate-v171", action="store_true", help="apply the v1.7.1 text changes (once, idempotent)")
    ap.add_argument("--ledger", action="store_true", help="write the token@fills/exp_fills.tex entries into scripts/ledger_manual.json")
    ap.add_argument("--check", action="store_true", help="rebuild every output in memory and compare with the files on disk")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    if a.integrate:
        for line in integrate(root):
            print("[fill_exp] integrate:", line)
    if a.integrate_v171:
        for line in integrate_v171(root):
            print("[fill_exp] integrate-v171:", line)
    V, ftxt, tp, outputs = build(root)
    for key, (field, _) in SECTION_TOKENS.items():                # the section files print these values to three decimals
        tok, rel = key.split("@")
        assert f"{Tpl(V).get(field):.3f}" == tok and tok in (root / rel).read_text(encoding="utf-8"), key
    if a.check:
        diff = [rel for rel, txt in outputs.items() if not (root / rel).exists() or (root / rel).read_text(encoding="utf-8") != txt]
        print(f"[fill_exp] check: {len(outputs)} outputs, differing or missing: {diff}")
        return 1 if diff else 0
    for rel, txt in outputs.items():
        write_atomic(root / rel, txt)
    sys.path.insert(0, str(root / "scripts"))
    import build_ledger as BL  # noqa: E402
    entries, unmapped = ledger_entries(ftxt, tp, BL)
    if unmapped:
        raise SystemExit(f"[fill_exp] numbers in the fills without a recorded field or constant: {unmapped}; ledger not written")
    if a.ledger:
        lp = root / "scripts" / "ledger_manual.json"
        lm = json.loads(lp.read_text(encoding="utf-8"))
        old = [k for k in lm if k.endswith("@" + OUT["fills"]) or k in SECTION_TOKENS]
        for k in old:
            del lm[k]
        lm.update(entries)
        write_atomic(lp, json.dumps(lm, indent=1, ensure_ascii=False) + "\n")
        print(f"[fill_exp] ledger: {len(old)} old and {len(entries)} new entries for {OUT['fills']}")
    nfill = ftxt.count("\\setfill{")
    print(f"[fill_exp] {nfill} fills from {SRC['data']} ({V['data_version']}); tables {OUT['held']}, {OUT['ctx']}, {OUT['stageB']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
