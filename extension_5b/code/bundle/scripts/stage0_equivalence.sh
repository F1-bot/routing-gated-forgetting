#!/usr/bin/env bash
# Stage 0c: platform equivalence on the MI300X (exploratory, outside the registered study).
#   bash stage0_equivalence.sh [--lanes 3] [--skip-train] [--dry-run]
# A. fp32 held-out cross-entropy of existing bases with the project's eval_ckpt.py (block 4,096; val09 first 10M and
#    val10 first 5M tokens), compared with the recorded values:
#      NESTOR, local flag set  vs local RTX 4080 values; NESTOR, H100 flag set (varlen paths on) vs H100 values;
#      MoE base 2 vs H100 values; optional MoE base 1 / dense (local values) and MoE base 3 (H100 values).
# B. training-path check (needs dclm_train16.bin): the first 20 steps of MoE base 1's exact recipe (seed 42,
#    micro 2 x accum 32, 1,907-step schedule, warm-up 153) and the 12-step NESTOR test (micro 4 x accum 16,
#    warm-up 2), both with the local flag set; train loss compared step by step with the local logs.
# C. tools_mi300x/compare_equiv.py applies the pre-specified tolerances -> results/stage0_equivalence.json
#    (PASS / FLAG / STOP). STOP means: do not start stages 1 and 2.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LANES=3; SKIP_TRAIN=0
while [ $# -gt 0 ]; do case "$1" in
  --lanes) LANES="$2"; shift 2;; --skip-train) SKIP_TRAIN=1; shift;; --dry-run) export DRY_RUN=1; shift;;
  *) echo "unknown argument $1"; exit 2;; esac; done
. "$HERE/common.sh"
lock_or_exit stage0eq
LOG="$RGF_LOGS/stage0_equivalence_$(date -u +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
gpu_monitor_start stage0eq; trap 'gpu_monitor_stop stage0eq' EXIT
EVALS="$RGF_RES/evals_stage0.jsonl"
V09="$RGF_DATA/dclm/dclm_val.bin"; V10="$RGF_DATA/dclm/dclm_val10.bin"
for f in "$V09" "$V10"; do need_file "$f"; need_file "$f.meta.json"; done
[ "$(sha_of "$V09")" = "$(json_key "$RGF_REF" data bins dclm_val.bin sha256)" ] || die "val09 bin hash differs from the project manifest"
[ "$(sha_of "$V10")" = "$(json_key "$RGF_REF" data bins dclm_val10.bin sha256)" ] || die "val10 bin hash differs from the project manifest"

declare -A CK=( [nestor]=nestor_100m_b05_model_final_slim.pt [moe_b2]=moe_100m_b05s43_model_final_slim.pt
                [moe_b1]=moe_100m_b05_s42_model_final_slim.pt [dense]=dense_100m_b05_s42_model_final_slim.pt
                [moe_b3]=moe_100m_b15s44_model_final_slim.pt )
declare -A EXP=( [nestor]=nestor_100m [moe_b2]=moe_100m [moe_b1]=moe_100m [dense]=dense_100m [moe_b3]=moe_100m )
ck_ok() { # model -> 0 if its checkpoint is present and matches the reference hash
  local f="$RGF_CKPT/${CK[$1]}"; [ -s "$f" ] || return 1
  [ "$(sha_of "$f")" = "$(json_get "$RGF_REF" "checkpoints.$1.upload.sha256")" ]; }
done_eval() { [ -f "$EVALS" ] && grep -q "\"model\": \"$1\", \"set\": \"$2\", \"config\": \"$3\"" "$EVALS"; }
ev() { # model set config
  local m="$1" s="$2" c="$3" bin ntok
  if [ "$s" = val09 ]; then bin="$V09"; ntok=10000000; else bin="$V10"; ntok=5000000; fi
  done_eval "$m" "$s" "$c" && { ts "skip $m $s $c (done)"; return 0; }
  run "$PY" "$RGF_CODE/tools_mi300x/eval_run.py" --model "$m" --set "$s" --config "$c" --out "$EVALS" \
      --log "$RGF_LOGS/stage0_eval_${m}_${s}_${c}.log" -- "${EXP[$m]}" "$RGF_CKPT/${CK[$m]}" "$bin" --block 4096 --max-tokens "$ntok"
}

ts "A. held-out evaluations ($LANES lanes)"
for m in nestor moe_b2 moe_b1 dense moe_b3; do
  if ! ck_ok "$m"; then
    case "$m" in nestor|moe_b2) die "required checkpoint $m missing or hash mismatch (${CK[$m]})";; *) ts "optional $m not present; skipped"; continue;; esac
  fi
  for s in val09 val10; do pool_wait "$LANES"; ev "$m" "$s" local_flags & done
done
if [ "${RGF_VARLEN_OK:-0}" = 1 ]; then
  for s in val09 val10; do pool_wait "$LANES"; ev nestor "$s" h100_flags & done
else
  ts "varlen paths not usable on this build (probe): H100-flag comparison of NESTOR skipped"
fi
wait

if [ "$SKIP_TRAIN" = 0 ]; then
  ts "B. training-path checks"
  T16="$RGF_DATA/dclm/dclm_train16.bin"
  wait_flag "$RGF_STATE/data_train16.ok" 3600 "dclm_train16.bin" || die "dclm_train16.bin not ready after 60 min (fetch_data.sh)"
  # DCLM_NUM_WORKERS=0: the reference runs used 0 workers (the sampler seed is drawn at the same point)
  common_env=(DCLM_DATA_PATH="$T16" DCLM_SEED=42 DCLM_CKPT_FREQ=100000 DCLM_NUM_WORKERS=0 NESTOR_ACTIVATION_CHECKPOINT=0
              NESTOR_GATHERED_VARLEN=0 NESTOR_ATTN_PACKED_VARLEN=0 NESTOR_TRITON_PACKED_ATTN=0 MEM_FRAC=0.45)
  cd "$RGF_CODE" || die "cannot cd to $RGF_CODE"
  run env "${common_env[@]}" DCLM_LOG_FREQ=10 DCLM_RUN_SUFFIX=s0moe NESTOR_OUTPUT_ROOT="$RGF_OUT/stage0/trainpath_moe" \
      "$PY" "$RGF_CODE/tools_mi300x/run_short.py" --log "$RGF_LOGS/stage0_trainpath_moe.log" --stop-step 20 --skip 0 \
      --timeout 3600 --json "$RGF_RES/moe_trainpath.json" -- "$PY" run_exp.py moe_100m --steps 1907 --warmup 153 --micro 2 --accum 32 &
  run env "${common_env[@]}" DCLM_LOG_FREQ=1 DCLM_RUN_SUFFIX=s0nestor NESTOR_OUTPUT_ROOT="$RGF_OUT/stage0/trainpath_nestor" \
      "$PY" "$RGF_CODE/tools_mi300x/run_short.py" --log "$RGF_LOGS/stage0_trainpath_nestor.log" --stop-step 12 --skip 0 \
      --timeout 3600 --json "$RGF_RES/nestor_trainpath.json" -- "$PY" run_exp.py nestor_100m --steps 12 --warmup 2 --micro 4 --accum 16 &
  wait
  rm -rf "$RGF_OUT/stage0/trainpath_moe" "$RGF_OUT/stage0/trainpath_nestor"
fi

ts "C. verdict"
"$PY" "$RGF_CODE/tools_mi300x/compare_equiv.py" --ref "$RGF_REF" --evals "$EVALS" --train "$RGF_RES" \
      --out "$RGF_RES/stage0_equivalence.json"; rc=$?
case "$rc" in 0) ts "stage 0 equivalence PASS";; 10) ts "stage 0 equivalence FLAG: read the rows; stages may proceed, the flag is reported";;
  *) ts "stage 0 equivalence STOP: do not start stages 1-2; diagnose for at most 45 min, else destroy the droplet";; esac
exit "$rc"
