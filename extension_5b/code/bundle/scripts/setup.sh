#!/usr/bin/env bash
# Stage 0a: environment check and setup inside the container (exploratory extension, outside the registered study).
#   bash setup.sh --t0 2026-11-22T08:00:00Z [--no-pytest] [--skip-probe] [--dry-run]
# --t0 is the droplet creation time (billing start, UTC); it fixes the stage-2 deadline (t0 + 50 h - 3.5 h).
# Steps: (1) host/GPU report (rocm-smi, rocminfo, torch); (2) choose the Python that has ROCm torch; (3) verify the
# uploaded files against bundle_manifest.json and the code tree against CODE_SHA256SUMS; (4) install missing pip
# packages without touching torch/numpy (checked before/after); (5) link the code tree to the data/output dirs;
# (6) platform probes + upstream GPU tests -> state/flags.env, results/probe.json. Idempotent; re-running is safe.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T0=""; PYTEST=1; SKIP_PROBE=0
while [ $# -gt 0 ]; do case "$1" in
  --t0) T0="$2"; shift 2;; --no-pytest) PYTEST=0; shift;; --skip-probe) SKIP_PROBE=1; shift;;
  --dry-run) export DRY_RUN=1; shift;; *) echo "unknown argument $1"; exit 2;; esac; done
. "$HERE/common.sh"
lock_or_exit setup
LOG="$RGF_LOGS/setup_$(date -u +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
ts "setup start (RGF_ROOT=$RGF_ROOT, code=$RGF_CODE)"

# ---- (1) environment report
ts "host"; uname -a; (. /etc/os-release && echo "$PRETTY_NAME"); echo "nproc $(nproc)"; free -g | head -2
df -h "$RGF_ROOT" | tail -1
mount | grep -E " $RGF_ROOT " || echo "NOTE: $RGF_ROOT is not a separate mount (container layer); prefer host_container.sh"
ls -l /dev/kfd /dev/dri 2>&1 | head -4
command -v rocm-smi >/dev/null && rocm-smi --showproductname --showdriverversion --showmeminfo vram 2>&1 | head -30 || echo "rocm-smi not found"
command -v rocminfo >/dev/null && rocminfo 2>/dev/null | grep -m3 -E "gfx[0-9]+" || true
free_gb=$(df -B1G --output=avail "$RGF_ROOT" | tail -1 | tr -d ' ')
[ "${free_gb:-0}" -ge 200 ] || ts "WARNING: only ${free_gb} GB free under $RGF_ROOT (need about 200 GB for stage 2 at 5B)"

# ---- (2) interpreter with ROCm torch
if [ -z "${RGF_PY:-}" ] || ! "$RGF_PY" -c "import torch" 2>/dev/null; then
  for cand in python3 python /opt/conda/bin/python /opt/venv/bin/python /usr/bin/python3; do
    p=$(command -v "$cand" 2>/dev/null) || continue
    if "$p" -c "import torch,sys; sys.exit(0 if (torch.version.hip and torch.cuda.is_available()) else 1)" 2>/dev/null; then RGF_PY="$p"; break; fi
  done
fi
[ -n "${RGF_PY:-}" ] || die "no Python with a working ROCm torch found"
echo "export RGF_PY=$RGF_PY" > "$RGF_STATE/env.sh"; PY="$RGF_PY"
"$PY" -c "import torch,sys; p=torch.cuda.get_device_properties(0); print('python', sys.version.split()[0], 'torch', torch.__version__, 'hip', torch.version.hip, 'device', torch.cuda.get_device_name(0), getattr(p,'gcnArchName',''), round(p.total_memory/2**30,1), 'GiB')" | tee "$RGF_RES/torch_version.txt"
TORCH_BEFORE=$("$PY" -c "import torch,numpy; print(torch.__version__, numpy.__version__)")

# ---- (3) verify uploads and code
if [ -f "$RGF_ROOT/incoming/SHA256SUMS.upload" ]; then
  ts "verify uploaded files (paths relative to $RGF_ROOT)"
  ( cd "$RGF_ROOT" && sha256sum -c --ignore-missing "$RGF_ROOT/incoming/SHA256SUMS.upload" ) | tee "$RGF_RES/upload_check.txt"
  grep -q "FAILED" "$RGF_RES/upload_check.txt" && ts "WARNING: some uploaded files FAILED the hash check (see upload_check.txt); re-upload them"
fi
need_file "$RGF_CODE/CODE_SHA256SUMS"
( cd "$RGF_CODE" && sha256sum -c --quiet CODE_SHA256SUMS ) || die "code tree differs from CODE_SHA256SUMS"
ts "code tree verified ($(wc -l < "$RGF_CODE/CODE_SHA256SUMS") files)"

# ---- (4) packages (never upgrade torch / numpy)
need_pkgs=()
for spec in "jaxtyping==0.3.11:jaxtyping" "tiktoken==0.14.0:tiktoken" "zstandard==0.25.0:zstandard" "wandb==0.31.0:wandb" \
            "python-dotenv==1.2.4:dotenv" "requests==2.34.2:requests" "pytest==9.2.0:pytest"; do
  mod="${spec#*:}"; pkg="${spec%%:*}"
  "$PY" -c "import $mod" 2>/dev/null || need_pkgs+=("$pkg")
done
if [ ${#need_pkgs[@]} -gt 0 ]; then
  ts "pip install ${need_pkgs[*]}"
  for pkg in "${need_pkgs[@]}"; do
    run "$PY" -m pip install --no-input --upgrade-strategy only-if-needed "$pkg" \
      || run "$PY" -m pip install --no-input --upgrade-strategy only-if-needed "${pkg%%==*}" \
      || ts "WARNING: could not install $pkg"
  done
fi
TORCH_AFTER=$("$PY" -c "import torch,numpy; print(torch.__version__, numpy.__version__)")
[ "$TORCH_BEFORE" = "$TORCH_AFTER" ] || die "pip changed torch/numpy ($TORCH_BEFORE -> $TORCH_AFTER); restore the image's versions"
"$PY" -m pip freeze > "$RGF_RES/pip_freeze.txt" 2>/dev/null || true
command -v tmux >/dev/null || { command -v apt-get >/dev/null && run apt-get install -y -qq tmux >/dev/null 2>&1; } || true

# ---- (5) links used by run_continual.py (relative paths) and the upstream tests
for l in data:"$RGF_DATA" outputs:"$RGF_OUT" logs:"$RGF_LOGS" results:"$RGF_RES"; do
  n="${l%%:*}"; t="${l#*:}"; [ -e "$RGF_CODE/$n" ] || ln -s "$t" "$RGF_CODE/$n"
done
[ -f "$RGF_CODE/repo/conftest.py" ] || cp "$RGF_CODE/conftest.py" "$RGF_CODE/repo/conftest.py"
"$PY" -c "import tiktoken; e=tiktoken.get_encoding('cl100k_base'); assert e.n_vocab==100277 and e.eot_token==100257; print('tiktoken cl100k_base ok', e.n_vocab)"

# ---- start time (billing) for the stage-2 deadline
if [ -n "$T0" ]; then date -u -d "$T0" +%s > "$RGF_STATE/t0_epoch" || die "cannot parse --t0 $T0"; fi
if [ ! -s "$RGF_STATE/t0_epoch" ]; then
  echo $(( $(date -u +%s) - 1800 )) > "$RGF_STATE/t0_epoch"
  ts "WARNING: --t0 not given; assuming the droplet was created 30 min ago. Correct with: setup.sh --t0 <UTC time> --skip-probe"
fi
ts "billing start (t0) = $(date -u -d @"$(cat "$RGF_STATE/t0_epoch")" +%Y-%m-%dT%H:%M:%SZ)"

# ---- (6) probes and upstream GPU tests
if [ "$SKIP_PROBE" = 0 ]; then
  args=(--code "$RGF_CODE" --out "$RGF_RES/probe.json" --flags-out "$RGF_STATE/flags.env" --logdir "$RGF_LOGS/probe")
  [ "$PYTEST" = 1 ] && args+=(--pytest)
  run "$PY" "$RGF_CODE/tools_mi300x/probe_rocm.py" "${args[@]}"; rc=$?
  [ "$rc" = 3 ] && die "probe verdict STOP (see results/probe.json); do not start the stages"
  [ "$rc" = 0 ] || ts "WARNING: probe exited $rc"
  ts "flags:"; cat "$RGF_STATE/flags.env"
fi
ts "setup done. Next (in tmux): bash $RGF_CODE/scripts/fetch_data.sh   and   bash $RGF_CODE/scripts/stage0_equivalence.sh"
