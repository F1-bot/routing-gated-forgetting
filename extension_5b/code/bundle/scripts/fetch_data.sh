#!/usr/bin/env bash
# Stage 0b (CPU, runs beside the GPU stages): DCLM-baseline shards from Hugging Face -> verified token bins.
#   bash fetch_data.sh [--last-file auto|N] [--max-last 79] [--procs 12] [--threads 8] [--crosscheck-val] [--dry-run]
# Order (each step is skipped when its output is already present and verified):
#   1. global-shard 01 files 0-15  -> dclm_train16.bin; must reproduce sha256 455754d1... (project manifest);
#      used by the stage-0 training-path check (same batches as MoE base 1) and the throughput runs;
#   2. global-shard 02 files 0-11 (+ shard 10 file 0 if the long-document held-out bins were not uploaded)
#      -> dclm_longdoc_ge{8192,16384}_{train,val}.bin; must reproduce the manifest hashes (stage 1); if all four bins
#      were uploaded (fallback when Hugging Face is unreachable) they are only verified;
#   3. global-shard 01 files 16..LAST -> dclm_train_g01_000_LAST.bin = files 0..LAST in the order of
#      scripts/preprocess_dclm.py; its first 6,955,688,428 bytes must hash to the train16 value and the per-file
#      token counts of files 0-15 must match the project's worker logs (stage 2). --last-file auto (default): LAST
#      is the smallest file index whose estimated corpus reaches the 5B window count (1,221,120 windows of 4,096)
#      plus 3 %, estimated from the listed file sizes x 0.5006 tokens per compressed byte (the lowest ratio of files
#      0-15; tools_mi300x/choose_last.py); if the tree listing is unavailable, LAST = 49. If the built corpus is still
#      short of the 5B count, it is extended once by 4 files (reusing the finished per-file parts).
# Tokenization runs at nice 10 with one tiktoken thread per worker process, so the GPU jobs keep their CPU share.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAST=auto; MAXLAST=79; PROCS=12; THREADS=8; XVAL=0
while [ $# -gt 0 ]; do case "$1" in
  --last-file) LAST="$2"; shift 2;; --max-last) MAXLAST="$2"; shift 2;; --procs) PROCS="$2"; shift 2;; --threads) THREADS="$2"; shift 2;;
  --crosscheck-val) XVAL=1; shift;; --dry-run) export DRY_RUN=1; shift;; *) echo "unknown argument $1"; exit 2;; esac; done
. "$HERE/common.sh"
lock_or_exit fetch_data
LOG="$RGF_LOGS/fetch_data_$(date -u +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
export TIKTOKEN_NUM_THREADS=1
RAW="$RGF_DATA/raw"
NICE=(nice -n 10)
fetch() { run "${NICE[@]}" "$PY" "$RGF_CODE/tools_mi300x/fetch_dclm.py" --root "$RAW" --spec "$1" --ref "$RGF_REF" \
            --out "$RGF_RES/raw_manifest_$2.json" --threads "$THREADS"; }
build() { run "${NICE[@]}" "$PY" "$RGF_CODE/tools_mi300x/data_build.py" "$@" --raw "$RAW" --data "$RGF_DATA" --code "$RGF_CODE" --ref "$RGF_REF"; }
ts "fetch_data start: last file $LAST, $PROCS tokenizer processes, $THREADS download threads"

# 1. train16
if [ ! -f "$RGF_STATE/data_train16.ok" ]; then
  fetch "g01:0-15" g01_00_15 || die "download of global-shard 01 files 0-15 failed"
  build train16 --procs "$PROCS" && touch "$RGF_STATE/data_train16.ok" || die "dclm_train16.bin does not reproduce the project hash"
fi
ts "train16 ready"

# 2. long-document bins for stage 1
if [ ! -f "$RGF_STATE/data_longctx.ok" ]; then
  have_all=1   # all four bins uploaded (fallback items of the upload plan): verify them, download nothing
  for v in dclm_longdoc_ge8192_train.bin dclm_longdoc_ge16384_train.bin dclm_longdoc_ge8192_val.bin dclm_longdoc_ge16384_val.bin; do
    [ -s "$RGF_DATA/longctx/$v" ] || have_all=0
  done
  if [ "$have_all" = 0 ]; then
    spec="g02:0-11"
    for v in dclm_longdoc_ge8192_val.bin dclm_longdoc_ge16384_val.bin; do [ -s "$RGF_DATA/longctx/$v" ] || spec="$spec,g10:0"; done
    spec=$(echo "$spec" | tr ',' '\n' | sort -u | paste -sd,)
    fetch "$spec" longctx || die "download for the long-document bins failed"
  fi
  build longctx --procs 4 && touch "$RGF_STATE/data_longctx.ok" || die "long-document bins do not reproduce the project hashes"
fi
ts "long-document bins ready"

# optional: rebuild val09/val10 from the raw shards as a second check of the uploaded copies
if [ "$XVAL" = 1 ] && [ ! -f "$RGF_STATE/data_val_xcheck.ok" ]; then
  fetch "g09:0,g10:0" val && mkdir -p "$RGF_DATA/xval/dclm" && \
  run "$PY" "$RGF_CODE/tools_mi300x/data_build.py" val --raw "$RAW" --data "$RGF_DATA/xval" --code "$RGF_CODE" --ref "$RGF_REF" \
    && touch "$RGF_STATE/data_val_xcheck.ok"
fi

# 3. extended training corpus for stage 2
ext_bin() { printf '%s/dclm/dclm_train_g01_000_%03d.bin' "$RGF_DATA" "$1"; }
build_ext() { # last
  fetch "g01:16-$1" "g01_16_$1" || die "download of global-shard 01 files 16-$1 failed"
  build train_ext --last-file "$1" --procs "$PROCS" --keep-parts \
    || die "extended corpus failed its checks (see $(ext_bin "$1").record.json)"
}
if [ ! -s "$RGF_STATE/data_train_ext.ok" ]; then
  if [ "$LAST" = auto ]; then
    run "$PY" "$RGF_CODE/tools_mi300x/fetch_dclm.py" --root "$RAW" --spec "g01:16-$MAXLAST" --ref "$RGF_REF" \
        --out "$RGF_RES/raw_plan_g01_16_$MAXLAST.json" --plan-only   # exit 2 only lists files beyond the shard
    LAST=$("$PY" "$RGF_CODE/tools_mi300x/choose_last.py" --plan "$RGF_RES/raw_plan_g01_16_$MAXLAST.json" --ref "$RGF_REF" \
           --out "$RGF_RES/choose_last.json" 2>/dev/null)
    if [ -z "$LAST" ] || [ "$LAST" -lt 16 ]; then LAST=49; ts "file sizes unavailable: LAST = 49 (default)";
    else ts "LAST = $LAST, chosen from the listed file sizes (results/choose_last.json)"; fi
  fi
  build_ext "$LAST"
  W=$(json_get "$(ext_bin "$LAST").record.json" windows_4096 2>/dev/null || echo 0)
  if [ "${W:-0}" -lt $((19080 * 64)) ] && [ $((LAST + 4)) -le "$MAXLAST" ] && [ "$DRY_RUN" != 1 ]; then
    ts "files 0-$LAST give $W windows (< 1,221,120 for the 5B target): extending to file $((LAST + 4))"
    LAST=$((LAST + 4)); build_ext "$LAST"
  fi
  echo "$LAST" > "$RGF_STATE/data_train_ext.ok"
  cp "$(ext_bin "$LAST").record.json" "$RGF_RES/" 2>/dev/null || true
  rm -rf "$RGF_DATA"/dclm/dclm_train*.bin.parts
fi
LAST=$(cat "$RGF_STATE/data_train_ext.ok" 2>/dev/null || echo "$LAST")
[ "$DRY_RUN" = 1 ] || "$PY" - "$(ext_bin "$LAST").record.json" <<'PYEOF'
import json, sys
r = json.load(open(sys.argv[1]))
need = {"2B": 7632 * 64, "3B": 11448 * 64, "5B": 19080 * 64}
print(f"[data] extended corpus: {r['tokens']:,} tokens, {r['windows_4096']:,} windows; "
      + ", ".join(f"{k}: {'ok' if r['windows_4096'] >= v else 'SHORT by ' + format(v - r['windows_4096'], ',') + ' windows'}" for k, v in need.items()))
PYEOF
ts "fetch_data done"
