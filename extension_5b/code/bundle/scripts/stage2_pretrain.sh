#!/usr/bin/env bash
# Stage 2: long pretraining of MoE and NESTOR (no dense) with the authors' 100M recipe on the MI300X (exploratory).
#   bash stage2_pretrain.sh [--target 5B|3B|2B] [--mode concurrent|sequential] [--micro-moe 8] [--micro-nestor 8]
#                           [--nestor-varlen 0|1] [--deadline-epoch E | --deadline-hours H] [--retries 1] [--dry-run]
# Defaults come from results/stage2_decision.json (pre-specified rule, stage 0). Recipe = the registered experiments
# moe_100m / nestor_100m unchanged except the length: steps(T) = 19,080 x T/5B (7,632 / 11,448 / 19,080), warm-up
# round(0.08 x steps) (611 / 916 / 1,526), cosine to 1e-5 ending at steps(T), 64 x 4,096 tokens per step, seed 42,
# Muon 0.01 / AdamW 3e-4, weight decay 0.1. Data: dclm_train_g01_000_NNN.bin (global shard 01 files 0..NNN; enough
# distinct 4,096-token windows that no window repeats). Checkpoints every 477 steps (0.125B tokens), so the milestones
# 1,908 / 3,816 / 7,632 / 11,448 steps (0.50 / 1.00 / 2.00 / 3.00B tokens) and the end are exact checkpoint steps.
# Resume: re-running the same command continues every unfinished run from its newest step checkpoint (the authors'
# auto-resume restores optimizer, schedule and step and fast-forwards the sampler). Safe to start inside tmux; a lock
# prevents two copies. Each trainer has a guard (tools_mi300x/guard.py): log mirror, status JSON, slim export of each
# milestone, deadline projection (stops on a checkpoint if the run cannot finish before the deadline).
# Default deadline: t0 + 50 h - 3.5 h (final stage and destruction margin), t0 from setup.sh --t0.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET=""; MODE=""; MM=""; MN=""; NVL=""; DEADLINE=""; DL_HOURS=""; RETRIES=1
while [ $# -gt 0 ]; do case "$1" in
  --target) TARGET="$2"; shift 2;; --mode) MODE="$2"; shift 2;; --micro-moe) MM="$2"; shift 2;;
  --micro-nestor) MN="$2"; shift 2;; --nestor-varlen) NVL="$2"; shift 2;; --deadline-epoch) DEADLINE="$2"; shift 2;;
  --deadline-hours) DL_HOURS="$2"; shift 2;; --retries) RETRIES="$2"; shift 2;; --dry-run) export DRY_RUN=1; shift;;
  *) echo "unknown argument $1"; exit 2;; esac; done
. "$HERE/common.sh"
lock_or_exit stage2
LOG="$RGF_LOGS/stage2_driver_$(date -u +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
DEC="$RGF_RES/stage2_decision.json"
if [ -f "$DEC" ]; then
  : "${TARGET:=$(json_get "$DEC" target)}"; : "${MODE:=$(json_get "$DEC" mode)}"
  : "${MM:=$(json_get "$DEC" micro_moe)}"; : "${MN:=$(json_get "$DEC" micro_nestor)}"; : "${NVL:=$(json_get "$DEC" nestor_varlen)}"
fi
: "${MODE:=sequential}"; : "${MM:=8}"; : "${MN:=8}"; : "${NVL:=${RGF_VARLEN_OK:-0}}"
case "$TARGET" in 5B) STEPS=19080; WARM=1526;; 3B) STEPS=11448; WARM=916;; 2B) STEPS=7632; WARM=611;;
  *) die "target '$TARGET' is not one of 5B/3B/2B (decision file: $DEC)";; esac
[ "$NVL" = None ] && NVL=0
[ $((64 % MM)) = 0 ] && [ $((64 % MN)) = 0 ] || die "micro sizes must divide 64"
v=$(stage0_verdict); { [ "$v" = PASS ] || [ "$v" = FLAG ]; } || die "stage 0 verdict is $v; stage 2 needs PASS or FLAG"
T0=$(cat "$RGF_STATE/t0_epoch" 2>/dev/null || echo 0)
if [ -z "$DEADLINE" ]; then
  if [ -n "$DL_HOURS" ]; then DEADLINE=$(( $(date -u +%s) + ${DL_HOURS%.*} * 3600 ));
  elif [ "$T0" -gt 0 ]; then DEADLINE=$(( T0 + 50 * 3600 - 7 * 1800 )); else die "no deadline: give --deadline-epoch/--deadline-hours or run setup.sh --t0"; fi
fi
CKF=477
MIL="1908,3816,7632"; [ "$STEPS" -gt 11448 ] && MIL="$MIL,11448"
wait_flag "$RGF_STATE/data_train_ext.ok" 3600 "the extended training corpus" || die "extended training corpus not ready after 60 min (fetch_data.sh step 3)"
DATA=$(ls "$RGF_DATA"/dclm/dclm_train_g01_000_*.bin 2>/dev/null | tail -1)
[ -n "$DATA" ] && [ -s "$DATA.record.json" ] || die "extended training corpus not built (fetch_data.sh step 3)"
[ "$(json_get "$DATA.record.json" ok)" = True ] || die "extended corpus record is not ok: $DATA.record.json"
WIN=$(json_get "$DATA.record.json" windows_4096)
[ "$WIN" -ge $((STEPS * 64)) ] || die "corpus has $WIN windows; target $TARGET needs $((STEPS * 64)) distinct windows"
SUF="lt$(echo "$TARGET" | tr 'B' 'b')"
ts "stage 2: target $TARGET = $STEPS steps (warm-up $WARM), mode $MODE, micro MoE $MM / NESTOR $MN, NESTOR varlen $NVL"
ts "data $DATA ($WIN windows); checkpoints every $CKF steps; milestones $MIL; deadline $(date -u -d @"$DEADLINE" +%Y-%m-%dT%H:%M:%SZ)"
mkdir -p "$RGF_OUT/stage2" "$RGF_RES/export"
gpu_monitor_start stage2; trap 'gpu_monitor_stop stage2' EXIT
cd "$RGF_CODE" || die "cannot cd to $RGF_CODE"

final_of() { ls "$RGF_OUT/stage2/$1_$SUF"/*/checkpoints/model_final.pt 2>/dev/null | tail -1; }
train_one() { # model micro memfrac
  local model="$1" micro="$2" mf="$3" exp="${1}_100m" vl=0 attempt=0 tlog status tpid gpid rc
  [ "$model" = nestor ] && vl="$NVL"
  tlog="$RGF_LOGS/stage2_${model}_${SUF}.train.log"; status="$RGF_RES/stage2_${model}_status.json"
  while :; do
    if [ -n "$(final_of "$exp")" ]; then ts "$exp: model_final.pt present; nothing to train"; break; fi
    [ -f "$status.BUDGET_STOP" ] && { ts "$exp: budget stop recorded ($(cat "$status.BUDGET_STOP")); not restarted"; return 3; }
    echo "=== leg start $(date -u +%Y-%m-%dT%H:%M:%SZ) attempt $attempt ===" >> "$tlog"
    if [ "$DRY_RUN" = 1 ]; then
      echo "DRY: DCLM_DATA_PATH=$DATA DCLM_SEED=42 DCLM_RUN_SUFFIX=$SUF DCLM_CKPT_FREQ=$CKF MEM_FRAC=$mf varlen=$vl $PY run_exp.py $exp --steps $STEPS --warmup $WARM --micro $micro --accum $((64 / micro))"
      echo "DRY: guard --steps $STEPS --milestones $MIL --stop-by $DEADLINE --status $status"; return 0
    fi
    env DCLM_DATA_PATH="$DATA" DCLM_SEED=42 DCLM_RUN_SUFFIX="$SUF" DCLM_LOG_FREQ=10 DCLM_CKPT_FREQ="$CKF" \
        NESTOR_OUTPUT_ROOT="$RGF_OUT/stage2" NESTOR_ACTIVATION_CHECKPOINT=0 MEM_FRAC="$mf" \
        NESTOR_GATHERED_VARLEN="$vl" NESTOR_ATTN_PACKED_VARLEN="$vl" NESTOR_TRITON_PACKED_ATTN="$vl" \
        setsid "$PY" run_exp.py "$exp" --steps "$STEPS" --warmup "$WARM" --micro "$micro" --accum $((64 / micro)) >> "$tlog" 2>&1 &
    tpid=$!
    "$PY" "$RGF_CODE/tools_mi300x/guard.py" --log "$tlog" --pid "$tpid" --run-root "$RGF_OUT/stage2/${exp}_$SUF" \
        --steps "$STEPS" --stop-by "$DEADLINE" --reserve 600 --status "$status" \
        --mirror "$RGF_LOGS/stage2_${model}_${SUF}.log" --milestones "$MIL" --export-dir "$RGF_RES/export" \
        >> "$RGF_LOGS/stage2_${model}_guard.log" 2>&1 &
    gpid=$!
    wait "$tpid"; rc=$?
    wait "$gpid"
    if [ -n "$(final_of "$exp")" ] && tail -n 50 "$tlog" | grep -q "Training complete!"; then ts "$exp: training complete"; break; fi
    if [ -f "$status.BUDGET_STOP" ]; then ts "$exp: stopped by the deadline guard"; return 3; fi
    attempt=$((attempt + 1))
    if [ "$attempt" -gt "$RETRIES" ]; then ts "$exp: trainer exited $rc; retries exhausted"; return 1; fi
    ts "$exp: trainer exited $rc without finishing; restarting from the newest checkpoint (attempt $attempt)"
    sleep 30
  done
  local fin; fin=$(final_of "$exp")
  if [ -n "$fin" ] && [ ! -s "$RGF_RES/export/${exp}_${SUF}_final_slim.pt" ]; then
    nice -n 10 "$PY" "$RGF_CODE/tools_mi300x/export_slim.py" "$fin" "$RGF_RES/export/${exp}_${SUF}_final_slim.pt" \
        --json "$RGF_RES/export/${exp}_${SUF}_final_slim.pt.json" > /dev/null && ts "$exp: final slim export written"
  fi
  return 0
}

rcm=0; rcn=0
if [ "$MODE" = concurrent ]; then
  train_one moe "$MM" 0.46 & pm=$!
  train_one nestor "$MN" 0.46 & pn=$!
  wait "$pm"; rcm=$?; wait "$pn"; rcn=$?
else
  # sequential: the MoE guard keeps the measured NESTOR time (stage 0 rate x steps x 1.05) free before the deadline
  SN=$(json_get "$DEC" s_nestor 2>/dev/null || echo 0)
  RESERVE_N=$("$PY" -c "import sys; print(int(float(sys.argv[1]) * int(sys.argv[2]) * 1.05))" "${SN:-0}" "$STEPS")
  FULL_DEADLINE="$DEADLINE"; DEADLINE=$(( FULL_DEADLINE - RESERVE_N ))
  ts "sequential: MoE deadline $(date -u -d @"$DEADLINE" +%Y-%m-%dT%H:%M:%SZ) (NESTOR reserve ${RESERVE_N} s)"
  train_one moe "$MM" 0.95; rcm=$?
  DEADLINE="$FULL_DEADLINE"
  train_one nestor "$MN" 0.95; rcn=$?
fi
"$PY" - "$RGF_RES" "$TARGET" "$STEPS" "$rcm" "$rcn" <<'PYEOF'
import glob, json, os, sys, time
res, target, steps, rcm, rcn = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
st = {m: (json.load(open(os.path.join(res, f"stage2_{m}_status.json"))) if os.path.exists(os.path.join(res, f"stage2_{m}_status.json")) else None)
      for m in ("moe", "nestor")}
out = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "target": target, "steps": steps,
       "exit": {"moe": rcm, "nestor": rcn}, "status": st,
       "exports": sorted(os.path.basename(p) for p in glob.glob(os.path.join(res, "export", "*_slim.pt")))}
json.dump(out, open(os.path.join(res, "stage2_status.json"), "w"), indent=1)
print(json.dumps({"exit": out["exit"], "exports": out["exports"]}))
PYEOF
ts "stage 2 done (MoE exit $rcm, NESTOR exit $rcn). Next: bash $RGF_CODE/scripts/final_eval.sh"
[ "$rcm" = 0 ] && [ "$rcn" = 0 ]
