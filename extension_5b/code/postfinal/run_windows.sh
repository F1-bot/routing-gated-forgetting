#!/usr/bin/env bash
# Per-window held-out evaluations (exploratory MI300X extension, outside the registered study).
#   bash /rgf/state/run_windows.sh GROUP [--lanes 3] [--deadline 2026-11-23T06:00:00Z]
#   GROUP  stage2          the 10 stage-2 exports (results/export/*_slim.pt) x {val09: dclm_val.bin, first 10M tokens;
#                          val10: dclm_val10.bin, first 5M tokens}, block 4,096, fp32, in the environment that
#                          scripts/final_eval.sh gives tools_mi300x/eval_run.py --config local_flags
#          longctx_stage1  the 6 stage-1 slim exports (results/export_stage1) at their S: first S tokens of 200 documents
#                          >= S of data/longctx/dclm_longdoc_ge{S}_val.bin, fp32, RoPE base ROPE_BASE[S], in the
#                          environment of run_continual.evaluate inside scripts/stage1_ctxext.sh
#          longctx_c5b     the same for the 6 stage-C models from the 5B bases (results/export_stageC5b)
#          pre             stage2, then longctx_stage1, in one pool
# One tools_mi300x/eval_windows.py run per item -> results/windows/parts/<group>__<name>.json (skipped when present),
# log results/logs/windows/<group>__<name>.log; up to --lanes evaluations at once (as final_eval.sh). An evaluation is
# not started with less than 10 min left before --deadline and is stopped at the deadline (GPU budget guard).
# Then tools_mi300x/check_windows.py assembles results/windows/windows_<group>.jsonl and acceptance_<group>.json.
set -uo pipefail
. /rgf/code/rgf_code/scripts/common.sh
GROUP="${1:?group}"; shift
LANES=3; DEADLINE=2026-11-23T06:00:00Z
while [ $# -gt 0 ]; do case "$1" in --lanes) LANES="$2"; shift 2;; --deadline) DEADLINE="$2"; shift 2;;
  *) echo "unknown argument $1"; exit 2;; esac; done
lock_or_exit "windows_$GROUP"
WIN="$RGF_RES/windows"; PARTS="$WIN/parts"; WLOG="$RGF_LOGS/windows"
mkdir -p "$PARTS" "$WLOG"
LOG="$WLOG/run_windows_${GROUP}_$(date -u +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
EW="$RGF_CODE/tools_mi300x/eval_windows.py"
[ -s "$EW" ] || die "missing $EW"
cd "$RGF_CODE" || die "cannot cd to $RGF_CODE"
DL=$(date -d "$DEADLINE" +%s) || die "bad deadline $DEADLINE"
gpu_monitor_start "windows_$GROUP"; trap 'gpu_monitor_stop "windows_$GROUP"' EXIT
RB8192=$("$PY" -c 'import sys; sys.path.insert(0, "repo"); from nestor.continual.extension import ROPE_BASE; print(ROPE_BASE[8192])')
RB16384=$("$PY" -c 'import sys; sys.path.insert(0, "repo"); from nestor.continual.extension import ROPE_BASE; print(ROPE_BASE[16384])')
ts "windows $GROUP: start; lanes $LANES; deadline $DEADLINE; RoPE base 8192 -> $RB8192, 16384 -> $RB16384"

summary() { # log
  grep -h '^RESULT ' "$1" | "$PY" -c 'import json,sys
for l in sys.stdin:
    r = json.loads(l[7:])
    print("ce=%.9f mean=%.9f windows=%d tokens=%d step=%s %.1fs" % (r["ce"], r["ce_window_mean"], r["windows_evaluated"], r["tokens"], r["step"], r["seconds"]))' 2>/dev/null
}

job_stage2() { # checkpoint set
  local ck="$1" s="$2" base exp bin nt name rc left
  base=$(basename "$ck" .pt)
  case "$base" in moe_100m_*) exp=moe_100m;; nestor_100m_*) exp=nestor_100m;; *) return 0;; esac
  if [ "$s" = val09 ]; then bin="$RGF_DATA/dclm/dclm_val.bin"; nt=10000000; else bin="$RGF_DATA/dclm/dclm_val10.bin"; nt=5000000; fi
  name="stage2__${base}__${s}"
  if [ -s "$PARTS/$name.json" ]; then ts "skip $name (present)"; return 0; fi
  left=$(( DL - $(date +%s) ))
  if [ "$left" -lt 600 ]; then ts "NOT STARTED $name: less than 10 min before the deadline"; return 3; fi
  ts "start $name"
  timeout -k 60 "$left" env -u DCLM_ROPE_BASE -u DCLM_BLOCK_SIZE -u DCLM_DATA_PATH -u DCLM_INIT_CHECKPOINT -u DCLM_RUN_SUFFIX \
      NESTOR_PROJECT_ROOT="$RGF_CODE" NESTOR_GATHERED_VARLEN=0 NESTOR_ATTN_PACKED_VARLEN=0 NESTOR_TRITON_PACKED_ATTN=0 \
      "$PY" "$EW" "$exp" "$ck" "$bin" --block 4096 --max-tokens "$nt" --out "$PARTS/$name.json" \
      --tag group=stage2 --tag model="${exp%_100m}" --tag set="$s" --tag config=local_flags > "$WLOG/$name.log" 2>&1
  rc=$?
  ts "done $name exit $rc $(summary "$WLOG/$name.log")"
}

job_longctx() { # checkpoint group
  local ck="$1" grp="$2" base exp S setting rb name rc left
  base=$(basename "$ck" .pt)
  case "$base" in moe_100m_*) exp=moe_100m;; nestor_100m_*) exp=nestor_100m;; *) return 0;; esac
  S=$(echo "$base" | sed -E 's/.*_ext([0-9]+)_.*/\1/')
  case "$base" in *_equal_tokens_*) setting=equal_tokens;; *_equal_flops_new_*) setting=equal_flops_new;;
    *) ts "unknown setting in $base"; return 1;; esac
  case "$S" in 8192) rb="$RB8192";; 16384) rb="$RB16384";; *) ts "unknown S in $base"; return 1;; esac
  name="${grp}__${base}"
  if [ -s "$PARTS/$name.json" ]; then ts "skip $name (present)"; return 0; fi
  left=$(( DL - $(date +%s) ))
  if [ "$left" -lt 600 ]; then ts "NOT STARTED $name: less than 10 min before the deadline"; return 3; fi
  ts "start $name (S=$S, $setting, RoPE base $rb)"
  timeout -k 60 "$left" env -u DCLM_DATA_PATH -u DCLM_INIT_CHECKPOINT -u DCLM_RUN_SUFFIX -u NESTOR_GATHERED_CAP_BUCKET \
      DCLM_NUM_WORKERS=0 NESTOR_GATHERED_VARLEN=0 NESTOR_ATTN_PACKED_VARLEN=0 NESTOR_TRITON_PACKED_ATTN=0 \
      DCLM_BLOCK_SIZE="$S" DCLM_ROPE_BASE="$rb" \
      "$PY" "$EW" "$exp" "$ck" "$RGF_CODE/data/longctx/dclm_longdoc_ge${S}_val.bin" --block "$S" --max-tokens 2000000 \
      --first-per-doc --docs 200 --out "$PARTS/$name.json" \
      --tag group="$grp" --tag model="$exp" --tag S="$S" --tag setting="$setting" > "$WLOG/$name.log" 2>&1
  rc=$?
  ts "done $name exit $rc $(summary "$WLOG/$name.log")"
}

items=()
add_stage2() { local m s ck   # longest first (NESTOR val09 ... MoE val10), for lane balance only
  for m in nestor moe; do for s in val09 val10; do
    for ck in "$RGF_RES"/export/${m}_100m_lt5b_*_slim.pt; do items+=("stage2|$ck|$s"); done
  done; done; }
add_longctx() { local dir="$1" grp="$2" ck
  for ck in "$dir"/*_final_slim.pt; do [ -f "$ck" ] && items+=("longctx|$ck|$grp"); done; }
case "$GROUP" in
  stage2) add_stage2;;
  longctx_stage1) add_longctx "$RGF_RES/export_stage1" longctx_stage1;;
  longctx_c5b) add_longctx "$RGF_RES/export_stageC5b" longctx_c5b;;
  pre) add_stage2; add_longctx "$RGF_RES/export_stage1" longctx_stage1;;
  *) die "unknown group $GROUP";;
esac
ts "items: ${#items[@]}"
for it in "${items[@]}"; do
  IFS='|' read -r kind a b <<< "$it"
  pool_wait "$LANES"
  if [ "$kind" = stage2 ]; then job_stage2 "$a" "$b" & else job_longctx "$a" "$b" & fi
  sleep 2
done
wait
ts "windows $GROUP: evaluations finished"
"$PY" "$RGF_CODE/tools_mi300x/check_windows.py" --group "$GROUP"
rc=$?
ts "windows $GROUP: check exit $rc"
exit $rc
