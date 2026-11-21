#!/usr/bin/env bash
# Stage 0d: throughput of MoE and NESTOR on the MI300X, alone and two jobs at once (exploratory).
#   bash stage0_throughput.sh [--stop-step 25] [--quick] [--budget-h 35] [--dry-run]
# Every run uses the stage-2 recipe of the 5B target (19,080 steps, warm-up 1,526, seed 42, 64 sequences of 4,096
# per optimizer step) and stops once step --stop-step is logged (DCLM_LOG_FREQ=1); timing = median sec_per_step after
# the first 5 logged steps (compilation excluded). Batch shapes: micro 8 x accum 8 (H100 shape) and micro 16 x accum 4;
# NESTOR with the varlen/packed attention paths on (if the probe passed) and off. Then the fastest valid shape of each
# model runs concurrently (memory fraction 0.46 each). --quick: micro 8 only. Output: results/stage0_throughput.json and
# results/stage2_decision.json (tools_mi300x/choose_target.py, pre-specified rule).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STOP=25; QUICK=0; BUDGET=35
while [ $# -gt 0 ]; do case "$1" in
  --stop-step) STOP="$2"; shift 2;; --quick) QUICK=1; shift;; --budget-h) BUDGET="$2"; shift 2;;
  --dry-run) export DRY_RUN=1; shift;; *) echo "unknown argument $1"; exit 2;; esac; done
. "$HERE/common.sh"
lock_or_exit stage0tp
LOG="$RGF_LOGS/stage0_throughput_$(date -u +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
gpu_monitor_start stage0tp; trap 'gpu_monitor_stop stage0tp' EXIT
wait_flag "$RGF_STATE/data_train16.ok" 3600 "dclm_train16.bin" || die "dclm_train16.bin not ready after 60 min (fetch_data.sh)"
DATA="$RGF_DATA/dclm/dclm_train16.bin"
SFX=""; [ "$DRY_RUN" = 1 ] && SFX="_dryrun"   # a dry run never writes where a real run looks for finished measurements
TPDIR="$RGF_RES/throughput$SFX"; mkdir -p "$TPDIR"
cd "$RGF_CODE" || die "cannot cd to $RGF_CODE"

short() { # name model micro varlen memfrac
  local name="$1" model="$2" micro="$3" vl="$4" mf="$5" exp
  exp="${model}_100m"
  [ -s "$TPDIR/$name.json" ] && { ts "skip $name (done)"; return 0; }
  ts "run $name: $exp micro $micro accum $((64 / micro)) varlen $vl mem_frac $mf"
  run env DCLM_DATA_PATH="$DATA" DCLM_SEED=42 DCLM_LOG_FREQ=1 DCLM_CKPT_FREQ=100000 DCLM_RUN_SUFFIX="tp_$name" \
      NESTOR_OUTPUT_ROOT="$RGF_OUT/stage0/tp_$name" NESTOR_ACTIVATION_CHECKPOINT=0 MEM_FRAC="$mf" \
      NESTOR_GATHERED_VARLEN="$vl" NESTOR_ATTN_PACKED_VARLEN="$vl" NESTOR_TRITON_PACKED_ATTN="$vl" \
      "$PY" "$RGF_CODE/tools_mi300x/run_short.py" --log "$RGF_LOGS/tp_$name.log" --stop-step "$STOP" --skip 5 \
      --timeout 3600 --json "$TPDIR/$name.json" -- "$PY" run_exp.py "$exp" --steps 19080 --warmup 1526 \
      --micro "$micro" --accum $((64 / micro))
  if [ "$DRY_RUN" = 1 ]; then  # placeholder record, marked as such, only in the _dryrun directory
    echo '{"dry_run": true, "sec_per_step_median": 1.0, "n_timed": 20, "oom": false, "traceback": false}' > "$TPDIR/$name.json"
  fi
  "$PY" - "$TPDIR/$name.json" "$model" "$micro" "$vl" <<'PYEOF' || true
import json, sys
p, model, micro, vl = sys.argv[1:5]
d = json.load(open(p)); d.update(model=model, micro=int(micro), varlen=int(vl)); json.dump(d, open(p, "w"), indent=1)
PYEOF
  rm -rf "$RGF_OUT/stage0/tp_$name"
}
best_of() { # model -> name of the fastest valid alone run
  "$PY" - "$TPDIR" "$1" <<'PYEOF'
import glob, json, os, sys
d, model = sys.argv[1:3]
ok = []
for p in glob.glob(os.path.join(d, "*.json")):
    r = json.load(open(p))
    if r.get("model") == model and not r.get("concurrent") and r.get("sec_per_step_median") and not r.get("oom") \
            and not r.get("traceback") and r.get("n_timed", 0) >= 10:
        ok.append((r["sec_per_step_median"], os.path.basename(p)[:-5], r["micro"], r["varlen"]))
ok.sort()
print(" ".join(map(str, ok[0][1:])) if ok else "")
PYEOF
}

VL="${RGF_VARLEN_OK:-0}"
short moe_m8 moe 8 0 0.95
short nestor_m8_v0 nestor 8 0 0.95
[ "$VL" = 1 ] && short nestor_m8_v1 nestor 8 1 0.95
if [ "$QUICK" = 0 ]; then
  short moe_m16 moe 16 0 0.95
  read -r _ _ nvl <<< "$(best_of nestor)"
  short "nestor_m16_v${nvl:-0}" nestor 16 "${nvl:-0}" 0.95
fi
read -r mname mmicro _ <<< "$(best_of moe)"
read -r nname nmicro nvl <<< "$(best_of nestor)"
[ -n "$mname" ] && [ -n "$nname" ] || die "no valid alone measurement for both models"
ts "fastest alone: MoE $mname, NESTOR $nname; concurrent pair next"
if [ ! -s "$TPDIR/con_moe.json" ] || [ ! -s "$TPDIR/con_nestor.json" ]; then
  short con_moe moe "$mmicro" 0 0.46 &
  short con_nestor nestor "$nmicro" "$nvl" 0.46 &
  wait
  for f in con_moe con_nestor; do
    "$PY" -c 'import json,sys; p=sys.argv[1]; d=json.load(open(p)); d["concurrent"]=True; json.dump(d,open(p,"w"),indent=1)' "$TPDIR/$f.json"
  done
fi
"$PY" - "$TPDIR" "$RGF_RES/stage0_throughput$SFX.json" <<'PYEOF'
import glob, json, os, sys
runs = {os.path.basename(p)[:-5]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(sys.argv[1], "*.json")))}
for r in runs.values():
    r.pop("tail", None)
json.dump({"runs": runs}, open(sys.argv[2], "w"), indent=1)
for k, r in runs.items():
    print(f"[tp] {k:16s} s/step {r.get('sec_per_step_median')} tok/s {r.get('tokens_per_s')} peak {r.get('mem_peak_alloc_gib')} GiB "
          f"oom {r.get('oom')} compile+start {r.get('compile_and_start_s')} s")
PYEOF
REC=$(ls "$RGF_DATA"/dclm/dclm_train_g01_000_*.bin.record.json 2>/dev/null | tail -1)
"$PY" "$RGF_CODE/tools_mi300x/choose_target.py" --throughput "$RGF_RES/stage0_throughput$SFX.json" --budget-h "$BUDGET" \
      ${REC:+--data-record "$REC"} --out "$RGF_RES/stage2_decision$SFX.json"
ts "decision: $(json_get "$RGF_RES/stage2_decision$SFX.json" target) ($(json_get "$RGF_RES/stage2_decision$SFX.json" mode)); data record: ${REC:-not yet built (re-run choose_target.py after fetch_data.sh)}"
