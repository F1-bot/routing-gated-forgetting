#!/usr/bin/env bash
# Stage 1: context extension 4,096 -> 8,192 / 16,384 on the MI300X (exploratory, outside the registered study).
#   bash stage1_ctxext.sh [--sequential | --concurrent] [--micro4k 8] [--cap-h 3.5] [--force] [--dry-run]
# Runs the project's stage C (run_continual.stage_c through tools_mi300x/ctxext_mi300x.py; recipe unchanged: 48 steps x
# 1,048,576 tokens at equal tokens; NESTOR also equal FLOPs on new documents, ceil(48 / r(S)) steps = 52 at 8,192 and
# 54 at 16,384 with both peak learning rates x r(S)) for
#   * NESTOR (H100 base, the configuration that ran out of memory on 16 GB): equal_tokens and equal_flops_new, both S;
#   * MoE base 1 (seed 42, local base) as the same-hardware anchor: equal_tokens, both S.
# Evaluation: the project's stage-C evaluation (eval_ckpt.py, first S tokens of 200 held-out documents >= S, fp32,
# RoPE base of the run) and the chunked-head evaluator used for the local 16,384 value.
# Mode: by default the mode of results/stage2_decision.json (stage 0: concurrent only if two jobs at once were measured
# to be faster than one after the other; side by side if no decision exists); --sequential runs MoE first.
# Requires stage 0 verdict PASS or FLAG (override with --force; the override is written to the log).
# Time cap (pre-specified, plan section 6): every run gets the time left until start + --cap-h (default 3.5 h) under
# GNU timeout (TERM to the whole process group, KILL 120 s later); a run with less than 10 min left is skipped. Runs
# cut by the cap are reported as missing.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEQ=auto; MICRO4K=8; FORCE=0; CAP_H=3.5
while [ $# -gt 0 ]; do case "$1" in
  --sequential) SEQ=1; shift;; --concurrent) SEQ=0; shift;; --micro4k) MICRO4K="$2"; shift 2;; --force) FORCE=1; shift;; --cap-h) CAP_H="$2"; shift 2;;
  --dry-run) export DRY_RUN=1; shift;; *) echo "unknown argument $1"; exit 2;; esac; done
. "$HERE/common.sh"
lock_or_exit stage1
LOG="$RGF_LOGS/stage1_ctxext_$(date -u +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
v=$(stage0_verdict)
if [ "$v" != PASS ] && [ "$v" != FLAG ]; then
  [ "$FORCE" = 1 ] || die "stage 0 verdict is $v; stage 1 needs PASS or FLAG (or --force)"
  ts "WARNING: stage 0 verdict $v overridden with --force"
fi
wait_flag "$RGF_STATE/data_longctx.ok" 3600 "the long-document bins" || die "long-document bins not ready after 60 min (fetch_data.sh step 2)"
MOE="$RGF_CKPT/moe_100m_b05_s42_model_final_slim.pt"; NES="$RGF_CKPT/nestor_100m_b05_model_final_slim.pt"
[ "$(sha_of "$MOE")" = "$(json_get "$RGF_REF" checkpoints.moe_b1.upload.sha256)" ] || die "MoE base 1 checkpoint missing or hash mismatch"
[ "$(sha_of "$NES")" = "$(json_get "$RGF_REF" checkpoints.nestor.upload.sha256)" ] || die "NESTOR checkpoint missing or hash mismatch"
printf '{"pins": {"moe_100m": {"path": "%s"}}}\n' "$MOE" > "$RGF_STATE/pins_stage1_moe.json"
printf '{"pins": {"nestor_100m": {"path": "%s"}}}\n' "$NES" > "$RGF_STATE/pins_stage1_nestor.json"
if [ "$SEQ" = auto ]; then
  SEQ=0
  if [ -s "$RGF_RES/stage2_decision.json" ] && [ "$(json_get "$RGF_RES/stage2_decision.json" mode 2>/dev/null)" = sequential ]; then SEQ=1; fi
fi
ts "stage 1 mode: $([ "$SEQ" = 1 ] && echo sequential || echo concurrent)"
gpu_monitor_start stage1; trap 'gpu_monitor_stop stage1' EXIT
CAP_END=$(( $(date +%s) + $(awk -v h="$CAP_H" 'BEGIN { printf "%d", h * 3600 }') ))
ts "stage 1 time cap: $CAP_H h (until $(date -u -d "@$CAP_END" +%H:%M:%SZ))"
cd "$RGF_CODE" || die "cannot cd to $RGF_CODE"
# NESTOR uses the varlen/packed attention paths when the probe passed them (exact reformulations; the H100 base was
# trained with them); the MoE has one attention group, so these flags do not reach it.
VL="${RGF_VARLEN_OK:-0}"
# 0 data-loader workers as in the local stage-C runs of the MoE anchor (same batches; the loader is not a bottleneck here)
export DCLM_NUM_WORKERS=0
one() { # tag pins extra-env...
  local tag="$1" pins="$2" left; shift 2
  left=$(( CAP_END - $(date +%s) ))
  if [ "$left" -lt 600 ]; then ts "stage 1 $tag skipped: time cap reached"; return 0; fi
  run timeout -k 120 "$left" env "$@" "$PY" "$RGF_CODE/tools_mi300x/ctxext_mi300x.py" --pins "$pins" --micro4k "$MICRO4K" \
      --res "$RGF_RES/stageC_mi300x_$tag.jsonl" --chunked-res "$RGF_RES/stageC_mi300x_${tag}_chunked.jsonl" \
      > "$RGF_LOGS/stage1_$tag.log" 2>&1
  ts "stage 1 $tag finished (exit $?)"
}
if [ "$SEQ" = 1 ]; then
  one moe "$RGF_STATE/pins_stage1_moe.json" NESTOR_GATHERED_VARLEN=0 NESTOR_ATTN_PACKED_VARLEN=0 NESTOR_TRITON_PACKED_ATTN=0
  one nestor "$RGF_STATE/pins_stage1_nestor.json" NESTOR_GATHERED_VARLEN="$VL" NESTOR_ATTN_PACKED_VARLEN="$VL" NESTOR_TRITON_PACKED_ATTN="$VL"
else
  one moe "$RGF_STATE/pins_stage1_moe.json" NESTOR_GATHERED_VARLEN=0 NESTOR_ATTN_PACKED_VARLEN=0 NESTOR_TRITON_PACKED_ATTN=0 &
  one nestor "$RGF_STATE/pins_stage1_nestor.json" NESTOR_GATHERED_VARLEN="$VL" NESTOR_ATTN_PACKED_VARLEN="$VL" NESTOR_TRITON_PACKED_ATTN="$VL" &
  wait
fi
"$PY" - "$RGF_RES" "$RGF_REF" <<'PYEOF'
import glob, json, os, sys
res, ref = sys.argv[1], json.load(open(sys.argv[2]))
rows = [json.loads(l) for p in sorted(glob.glob(os.path.join(res, "stageC_mi300x_*.jsonl"))) for l in open(p) if l.strip()]
loc = ref["stageC_local"]["moe_b1"]
want = {("moe_100m", 8192, "equal_tokens"), ("moe_100m", 16384, "equal_tokens"), ("nestor_100m", 8192, "equal_tokens"),
        ("nestor_100m", 16384, "equal_tokens"), ("nestor_100m", 8192, "equal_flops_new"), ("nestor_100m", 16384, "equal_flops_new")}
got = {(r["model"], r["S"], r["setting"]) for r in rows if r.get("stage") == "extension"}
for r in rows:
    if r.get("stage") == "extension":
        extra = f" (local MoE base 1: {loc[str(r['S'])]['chunked']:.6f})" if r["model"] == "moe_100m" else ""
        print(f"[stage1] {r['key']}: ce={r['ce']:.6f} steps={r['steps']} r_S={r['r_S']:.4f}{extra}")
    elif "variant" in r:
        print(f"[stage1] chunked {r['key']}: ce={r['ce']:.6f}")
print("[stage1] missing:", sorted(want - got) or "none")
PYEOF
ts "stage 1 done"
