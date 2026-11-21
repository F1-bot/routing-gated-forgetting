#!/usr/bin/env bash
# Quick status (read-only): GPU use, running jobs, stage-2 progress, billed hours so far, disk.
#   bash status.sh
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/common.sh"
now=$(date -u +%s)
if [ -s "$RGF_STATE/t0_epoch" ]; then
  t0=$(cat "$RGF_STATE/t0_epoch"); echo "billed so far: $(( (now - t0) / 60 )) min (t0 $(date -u -d @"$t0" +%H:%M) UTC); 50 h ends $(date -u -d @$((t0 + 180000)) +%Y-%m-%dT%H:%MZ)"
fi
rocm-smi --showuse --showmemuse --showpower 2>/dev/null | grep -E "GPU|%|W" | head -12
echo "-- processes"; pgrep -af "run_exp.py|eval_ckpt|tok_files.py|fetch_dclm|guard.py|ctxext" | cut -c1-160
for m in moe nestor; do
  f="$RGF_RES/stage2_${m}_status.json"
  [ -f "$f" ] && "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(sys.argv[2], "step", d.get("step"), "/", d.get("steps_total"), "loss", d.get("loss"), "s/step", d.get("sec_per_step_median_last100"), "eta", d.get("eta_utc"), "deadline", d.get("deadline_utc"), "ckpts", (d.get("checkpoints") or [])[-3:], "budget_stop", d.get("budget_stop"))' "$f" "$m"
done
[ -f "$RGF_RES/stage0_equivalence.json" ] && echo "stage 0 verdict: $(stage0_verdict)"
[ -f "$RGF_RES/stage2_decision.json" ] && echo "stage 2 decision: $(json_get "$RGF_RES/stage2_decision.json" target) $(json_get "$RGF_RES/stage2_decision.json" mode)"
for f in "$RGF_STATE"/*.ok; do [ -e "$f" ] && printf '%s ' "$(basename "$f")"; done; echo
df -h "$RGF_ROOT" | tail -1
