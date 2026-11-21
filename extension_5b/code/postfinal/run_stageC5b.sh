#!/usr/bin/env bash
# Stage C from the 5B bases (exploratory MI300X extension, outside the registered study).
#   bash /rgf/state/run_stageC5b.sh [--cap-h 3.5] [--deadline 2026-11-23T05:30:00Z]
# The stage-1 recipe and driver unchanged: scripts/stage1_ctxext.sh in sequential mode, i.e. tools_mi300x/ctxext_mi300x.py
# (run_continual.stage_c: S in {8192, 16384}; 48 steps x 1,048,576 tokens at equal tokens; NESTOR also equal FLOPs on
# new documents; held-out first S tokens of 200 documents >= S, fp32, RoPE base of the run; then the chunked-head
# evaluator) with --micro4k 8, MoE first, then NESTOR, varlen flags 0 (RGF_VARLEN_OK=0), DCLM_NUM_WORKERS=0, and GNU
# timeout per model with the time left until the cap. Differences, all of them input/output locations:
#   * pins: results/export/{moe,nestor}_100m_lt5b_final_slim.pt (stage-2 final exports; sha256 checked against
#     results/SHA256SUMS) instead of the 0.5B bases;
#   * code: the copy /rgf/code/rgf_code_c5b (files checked against CODE_SHA256SUMS) whose outputs -> /rgf/outputs_c5b and
#     logs -> /rgf/results/logs/stageC5b (no results link), so run_continual.train's run roots
#     <code>/outputs/continual/<run>_m<micro>, its logs <code>/logs/cont_*.log and continual_driver.log are new paths and
#     the trainer's auto-resume (newest checkpoint under the run root) cannot reach a stage-1 checkpoint;
#   * results: results/stageC5b_mi300x_{moe,nestor}.jsonl and results/stageC5b_mi300x_{moe,nestor}_chunked.jsonl.
# The run stops before training if any isolation check fails. Afterwards every new model_final.pt is slim-exported with
# tools_mi300x/export_slim.py to results/export_stageC5b/<run with _100m_ -> _100m_lt5b_>_final_slim.pt (names distinct
# from results/export_stage1, because sync_back.ps1 flattens .pt files by name).
set -uo pipefail
export RGF_CODE=/rgf/code/rgf_code_c5b
. "$RGF_CODE/scripts/common.sh"
CAP_H=3.5; DEADLINE=2026-11-23T05:30:00Z
while [ $# -gt 0 ]; do case "$1" in --cap-h) CAP_H="$2"; shift 2;; --deadline) DEADLINE="$2"; shift 2;;
  *) echo "unknown argument $1"; exit 2;; esac; done
lock_or_exit stageC5b
L5=/rgf/results/logs/stageC5b
[ -d "$L5" ] || die "missing $L5"
LOG="$L5/stageC5b_$(date -u +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
ts "stage C5b: start; code $RGF_CODE; cap $CAP_H h; deadline $DEADLINE"
MOE="$RGF_RES/export/moe_100m_lt5b_final_slim.pt"; NES="$RGF_RES/export/nestor_100m_lt5b_final_slim.pt"
printf '{"pins": {"moe_100m": {"path": "%s"}}}\n' "$MOE" > "$RGF_STATE/pins_c5b_moe.json"
printf '{"pins": {"nestor_100m": {"path": "%s"}}}\n' "$NES" > "$RGF_STATE/pins_c5b_nestor.json"
fail=0
chk() { if eval "$2"; then ts "check ok: $1"; else ts "CHECK FAILED: $1"; fail=1; fi; }
want_moe=$(awk '$2=="./export/moe_100m_lt5b_final_slim.pt"{print $1}' "$RGF_RES/SHA256SUMS")
want_nes=$(awk '$2=="./export/nestor_100m_lt5b_final_slim.pt"{print $1}' "$RGF_RES/SHA256SUMS")
chk "MoE pin sha256 = SHA256SUMS ($want_moe)" '[ -n "$want_moe" ] && [ "$(sha_of "$MOE")" = "$want_moe" ]'
chk "NESTOR pin sha256 = SHA256SUMS ($want_nes)" '[ -n "$want_nes" ] && [ "$(sha_of "$NES")" = "$want_nes" ]'
chk "outputs -> /rgf/outputs_c5b" '[ "$(readlink -f "$RGF_CODE/outputs")" = /rgf/outputs_c5b ]'
chk "logs -> $L5" '[ "$(readlink -f "$RGF_CODE/logs")" = "$L5" ]'
chk "no results link in the copy" '[ ! -L "$RGF_CODE/results" ]'
chk "no run root yet under /rgf/outputs_c5b" '[ -z "$(ls -A /rgf/outputs_c5b 2>/dev/null)" ]'
chk "stage-C5b result files are new" '! ls "$RGF_RES"/stageC5b_mi300x_*.jsonl >/dev/null 2>&1'
chk "code copy matches CODE_SHA256SUMS" '(cd "$RGF_CODE" && sha256sum -c --quiet CODE_SHA256SUMS)'
chk "NESTOR_PROJECT_ROOT is the copy" '[ "$NESTOR_PROJECT_ROOT" = /rgf/code/rgf_code_c5b ]'
chk "PYTHONPATH has no entry in the original tree" '! echo "$PYTHONPATH" | tr ":" "\n" | grep -q "^/rgf/code/rgf_code/"'
for tag in moe nestor; do
  chk "run_continual dry check ($tag): pins, run roots, logs" \
      '"$PY" /rgf/state/c5b_dry_check.py "$RGF_STATE/pins_c5b_'"$tag"'.json" '"$tag"
done
[ "$fail" = 0 ] || die "isolation or input checks failed; nothing trained"
export DCLM_NUM_WORKERS=0
VL="${RGF_VARLEN_OK:-0}"
gpu_monitor_start stageC5b; trap 'gpu_monitor_stop stageC5b' EXIT
CAP_END=$(( $(date +%s) + $(awk -v h="$CAP_H" 'BEGIN { printf "%d", h * 3600 }') ))
DL=$(date -d "$DEADLINE" +%s); [ "$DL" -lt "$CAP_END" ] && CAP_END=$DL
ts "stage C5b time cap until $(date -u -d "@$CAP_END" +%FT%TZ)"
cd "$RGF_CODE" || die "cannot cd to $RGF_CODE"
one() { # tag pins extra-env...
  local tag="$1" pins="$2" left rc; shift 2
  left=$(( CAP_END - $(date +%s) ))
  if [ "$left" -lt 600 ]; then ts "stage C5b $tag skipped: time cap reached"; return 0; fi
  ts "stage C5b $tag start (time left $left s)"
  timeout -k 120 "$left" env "$@" "$PY" "$RGF_CODE/tools_mi300x/ctxext_mi300x.py" --pins "$pins" --micro4k 8 \
      --res "$RGF_RES/stageC5b_mi300x_$tag.jsonl" --chunked-res "$RGF_RES/stageC5b_mi300x_${tag}_chunked.jsonl" \
      > "$L5/stageC5b_$tag.log" 2>&1
  rc=$?
  ts "stage C5b $tag finished (exit $rc)"
}
one moe "$RGF_STATE/pins_c5b_moe.json" NESTOR_GATHERED_VARLEN=0 NESTOR_ATTN_PACKED_VARLEN=0 NESTOR_TRITON_PACKED_ATTN=0
one nestor "$RGF_STATE/pins_c5b_nestor.json" NESTOR_GATHERED_VARLEN="$VL" NESTOR_ATTN_PACKED_VARLEN="$VL" NESTOR_TRITON_PACKED_ATTN="$VL"
gpu_monitor_stop stageC5b
"$PY" - "$RGF_RES" <<'PYEOF'
import glob, json, os, sys
res = sys.argv[1]
rows = [json.loads(l) for p in sorted(glob.glob(os.path.join(res, "stageC5b_mi300x_*.jsonl"))) for l in open(p) if l.strip()]
want = {("moe_100m", 8192, "equal_tokens"), ("moe_100m", 16384, "equal_tokens"), ("nestor_100m", 8192, "equal_tokens"),
        ("nestor_100m", 16384, "equal_tokens"), ("nestor_100m", 8192, "equal_flops_new"), ("nestor_100m", 16384, "equal_flops_new")}
got = {(r["model"], r["S"], r["setting"]) for r in rows if r.get("stage") == "extension"}
for r in rows:
    if r.get("stage") == "extension":
        print(f"[stageC5b] {r['key']}: ce={r['ce']:.6f} steps={r['steps']} r_S={r['r_S']:.4f} ckpt={r['ckpt']}")
    elif "variant" in r:
        print(f"[stageC5b] chunked {r['key']}: ce={r['ce']:.6f}")
print("[stageC5b] missing:", sorted(want - got) or "none")
PYEOF
mkdir -p "$RGF_RES/export_stageC5b"
for tag in moe nestor; do
  f="$RGF_RES/stageC5b_mi300x_$tag.jsonl"; [ -s "$f" ] || continue
  "$PY" -c 'import json,sys
for l in open(sys.argv[1]):
    if l.strip():
        r = json.loads(l)
        if r.get("stage") == "extension": print(r["ckpt"])' "$f" | while read -r ck; do
    case "$ck" in /rgf/code/rgf_code_c5b/outputs/continual/*) ;; *) ts "export REFUSED (not a stage-C5b run root): $ck"; continue;; esac
    run=$(echo "$ck" | sed 's#.*/continual/##; s#/.*##')
    out="$RGF_RES/export_stageC5b/${run/_100m_/_100m_lt5b_}_final_slim.pt"
    if [ -e "$out" ]; then ts "export skip $run (present)"; continue; fi
    if nice -n 10 "$PY" "$RGF_CODE/tools_mi300x/export_slim.py" "$ck" "$out" --json "$out.json" > /dev/null; then
      ts "export ok $run -> $(basename "$out") $(stat -c %s "$out") B"; else ts "export FAILED $run"; fi
  done
done
ts "stage C5b: done"
