#!/usr/bin/env bash
# Shared settings for the stage scripts (sourced, not executed). Runs inside the container on the droplet.
# Exploratory extension, outside the registered study. Layout under RGF_ROOT (default /rgf, a bind mount of a host
# directory, see host_container.sh):
#   code/rgf_code  code bundle      ckpt/  uploaded base checkpoints   data/{dclm,longctx,raw}  token bins and shards
#   outputs/       training runs    results/  everything copied back    state/  flags, interpreter, start time
set -o pipefail
export RGF_ROOT="${RGF_ROOT:-/rgf}"
export RGF_CODE="${RGF_CODE:-$RGF_ROOT/code/rgf_code}"
export RGF_DATA="${RGF_DATA:-$RGF_ROOT/data}"
export RGF_CKPT="${RGF_CKPT:-$RGF_ROOT/ckpt}"
export RGF_OUT="${RGF_OUT:-$RGF_ROOT/outputs}"
export RGF_RES="${RGF_RES:-$RGF_ROOT/results}"
export RGF_LOGS="${RGF_LOGS:-$RGF_RES/logs}"
export RGF_STATE="${RGF_STATE:-$RGF_ROOT/state}"
export RGF_REF="$RGF_CODE/ref/reference_values.json"
mkdir -p "$RGF_DATA/dclm" "$RGF_DATA/longctx" "$RGF_DATA/raw" "$RGF_CKPT" "$RGF_OUT" "$RGF_RES" "$RGF_LOGS" \
         "$RGF_STATE" "$RGF_ROOT/locks" "$RGF_ROOT/cache"

# interpreter chosen by setup.sh (the provider image's Python with ROCm torch)
if [ -f "$RGF_STATE/env.sh" ]; then . "$RGF_STATE/env.sh"; fi
PY="${RGF_PY:-python3}"

# caches on the persistent volume (a restarted job reuses compiled kernels)
export TORCHINDUCTOR_CACHE_DIR="$RGF_ROOT/cache/inductor" TRITON_CACHE_DIR="$RGF_ROOT/cache/triton"
export TIKTOKEN_CACHE_DIR="$RGF_CODE/cache/tiktoken" HF_HOME="$RGF_ROOT/cache/hf"
export WANDB_MODE=disabled PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export PYTORCH_HIP_ALLOC_CONF="${PYTORCH_HIP_ALLOC_CONF:-expandable_segments:True}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export DCLM_NUM_WORKERS="${DCLM_NUM_WORKERS:-2}"
export NESTOR_PROJECT_ROOT="$RGF_CODE"
# run-time shims (inert unless RGF_GROUPED_MM_FALLBACK=1 / TIKTOKEN_NUM_THREADS are set)
export PYTHONPATH="$RGF_CODE/tools_mi300x/site${PYTHONPATH:+:$PYTHONPATH}"
# platform flags chosen by setup.sh (probe_rocm.py); empty before setup
if [ -f "$RGF_STATE/flags.env" ]; then . "$RGF_STATE/flags.env"; fi

DRY_RUN="${DRY_RUN:-0}"
ts() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
die() { ts "FATAL: $*" >&2; exit 1; }
run() { if [ "$DRY_RUN" = 1 ]; then echo "DRY: $*"; else "$@"; fi; }
need_file() { [ -s "$1" ] || die "missing file $1"; }
# wait until a state flag exists (data built by fetch_data.sh running beside the GPU stages); 1 after the timeout
wait_flag() { # flag timeout_s description
  local f="$1" t="${2:-3600}" w="${3:-$1}" n=0
  [ "${DRY_RUN:-0}" = 1 ] && return 0
  while [ ! -e "$f" ]; do
    [ "$n" -ge "$t" ] && return 1
    [ $((n % 600)) -eq 0 ] && ts "waiting for $w ($((n / 60)) min so far; fetch_data.sh must be running)"
    sleep 30; n=$((n + 30))
  done
}
sha_of() { sha256sum "$1" | cut -d' ' -f1; }
# value from a JSON file by dotted key: json_get FILE a.b.c
json_get() { "$PY" -c 'import json,sys,functools; d=json.load(open(sys.argv[1])); print(functools.reduce(lambda a,k: a[k], sys.argv[2].split("."), d))' "$1" "$2"; }
# value from a JSON file by separate keys (for keys that contain dots): json_key FILE k1 k2 ...
json_key() { "$PY" -c 'import json,sys,functools; d=json.load(open(sys.argv[1])); print(functools.reduce(lambda a,k: a[k], sys.argv[2:], d))' "$@"; }
# expected sha256 of an uploaded file, from the bundle manifest (by file name)
manifest_sha() { "$PY" -c 'import json,sys; m=json.load(open(sys.argv[1])); print(next(f["sha256"] for f in m["files"] if f["name"]==sys.argv[2]))' "$RGF_ROOT/incoming/bundle_manifest.json" "$1"; }
lock_or_exit() { exec 9>"$RGF_ROOT/locks/$1.lock"; flock -n 9 || die "another '$1' is running (lock $RGF_ROOT/locks/$1.lock)"; }
# start/stop a GPU monitor (rocm-smi every 30 s) for one stage
gpu_monitor_start() {
  local tag="$1" f="$RGF_LOGS/gpu_monitor_$1.csv"
  ( while true; do echo "# $(date -u +%Y-%m-%dT%H:%M:%SZ)"; rocm-smi --showuse --showmemuse --showpower --csv 2>/dev/null | tail -n +2; sleep 30; done ) >> "$f" 2>&1 &
  echo $! > "$RGF_STATE/gpu_monitor_$tag.pid"
  disown $! 2>/dev/null || true
}
gpu_monitor_stop() { local p="$RGF_STATE/gpu_monitor_$1.pid"; [ -f "$p" ] && kill "$(cat "$p")" 2>/dev/null; rm -f "$p"; true; }
# simple job pool: pool_wait N  (wait until fewer than N background jobs run)
pool_wait() { while [ "$(jobs -rp | wc -l)" -ge "$1" ]; do wait -n 2>/dev/null || true; done; }
# verdict of stage 0 (PASS / FLAG / STOP / MISSING)
stage0_verdict() { if [ -f "$RGF_RES/stage0_equivalence.json" ]; then json_get "$RGF_RES/stage0_equivalence.json" verdict; else echo MISSING; fi; }
