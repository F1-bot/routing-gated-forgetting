#!/usr/bin/env bash
# Final stage: held-out evaluation of every stage-2 export, summary, and the hash list for the copy-back (exploratory).
#   bash final_eval.sh [--lanes 3] [--dry-run]
# For each results/export/*_slim.pt (milestones 0.5 / 1 / 2 / 3B and the final checkpoint of each model): fp32
# cross-entropy with the project's eval_ckpt.py on val09 (first 10M tokens) and val10 (first 5M tokens), block 4,096,
# local flag set -> results/evals_stage2.jsonl (one line per checkpoint and set; finished lines are skipped on a
# re-run). Then tools_mi300x/summarize_mi300x.py -> results/summary_mi300x.{json,md}, and results/SHA256SUMS over every
# file under results/ (sync_back.ps1 checks the copies against it).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LANES=3
while [ $# -gt 0 ]; do case "$1" in
  --lanes) LANES="$2"; shift 2;; --dry-run) export DRY_RUN=1; shift;; *) echo "unknown argument $1"; exit 2;; esac; done
. "$HERE/common.sh"
lock_or_exit final_eval
LOG="$RGF_LOGS/final_eval_$(date -u +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
gpu_monitor_start final; trap 'gpu_monitor_stop final' EXIT
EVALS="$RGF_RES/evals_stage2.jsonl"
V09="$RGF_DATA/dclm/dclm_val.bin"; V10="$RGF_DATA/dclm/dclm_val10.bin"
need_file "$V09"; need_file "$V10"
shopt -s nullglob
exports=("$RGF_RES"/export/*_slim.pt)
[ ${#exports[@]} -gt 0 ] || die "no exports under $RGF_RES/export"
for ck in "${exports[@]}"; do
  base=$(basename "$ck")
  case "$base" in moe_100m_*) model=moe; exp=moe_100m;; nestor_100m_*) model=nestor; exp=nestor_100m;; *) continue;; esac
  for s in val09 val10; do
    if [ -f "$EVALS" ] && grep -q "\"checkpoint\": \"$ck\".*\"set\": \"$s\"" "$EVALS"; then continue; fi
    if [ "$s" = val09 ]; then bin="$V09"; nt=10000000; else bin="$V10"; nt=5000000; fi
    pool_wait "$LANES"
    run "$PY" "$RGF_CODE/tools_mi300x/eval_run.py" --model "$model" --set "$s" --config local_flags --out "$EVALS" \
        --log "$RGF_LOGS/final_eval_${base%.pt}_$s.log" -- "$exp" "$ck" "$bin" --block 4096 --max-tokens "$nt" &
  done
done
wait
run "$PY" "$RGF_CODE/tools_mi300x/summarize_mi300x.py" --res "$RGF_RES" --ref "$RGF_REF"
( cd "$RGF_RES" && find . -type f ! -name SHA256SUMS ! -name '*.tmp' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS )
ts "results: $(wc -l < "$RGF_RES/SHA256SUMS") files, $(du -sh "$RGF_RES" | cut -f1); READY FOR COPY-BACK (sync_back.ps1)"
