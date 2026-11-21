# launch_stageB5b.ps1 -- exploratory repeat of reproduction stage B with the 5B-token MI300X bases (outside the
# registered study). It reproduces chain6b.ps1's environment (lines 52-75) and its steps stageB / stageB_windows /
# stageB_analyze, but in the separate working root stageB5b\root: byte-identical copies of the
# stage-B-time code (sha256 = logs\after_B_code_sha256.json; run_continual.py differs only in its PY path constant) plus a
# junction data -> the project's data folder (read only); interpreter and repo are used by their real paths. The project's
# outputs\continual, results\continual.jsonl, logs and stageB_windows are never touched.
# Models: moe_100m and nestor_100m only (pins in ckpt_pins_5b.json; dense_100m has no pin and is skipped by the code).
# Windows PowerShell 5.1, ASCII only. Resumable: finished steps leave results\chain\<step>.done.
param(
    [string]$Root = 'stageB5b\root',
    [string]$Proj = '.',
    [int]$IdleSamples = 20,
    [int]$IdleIntervalSec = 15,
    [int]$IdleMaxMiB = 3000,
    [int]$IdleMaxUtil = 100,
    [double]$IdleMaxW = 40,
    [string]$CondaLibBin = '<conda>\envs\nestor\Library\bin',
    [switch]$SkipIdleWait
)
$ErrorActionPreference = 'Continue'
Set-Location $Root
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'           # as chain6b: every child inherits BelowNormal
$W = Split-Path $Root -Parent

# ------------------------------------------------------------------ environment (chain6b.ps1, Root = working root)
. "$Proj\msvc_env.ps1"                                          # MSVC + SDK for torch.compile / triton
$env:TRITON_CACHE_DIR = "$W\tc"                                 # fresh caches inside stageB5b (registered: Root\tc, Root\ic)
$env:TORCHINDUCTOR_CACHE_DIR = "$W\ic"
$env:TIKTOKEN_CACHE_DIR = "$Root\data\tiktoken"
foreach ($v in @('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'RAYON_NUM_THREADS')) {
    Set-Item -Path "env:$v" -Value '12'
}
$env:TORCHINDUCTOR_COMPILE_THREADS = '1'                        # >1 crashes torch.compile on this host (pass_fds)
$env:NESTOR_VRAM_GUARD = '1'
$env:NESTOR_VRAM_BUDGET_FRAC = '0.90'
$env:MEM_FRAC = '0.85'
$env:TEMP = "$Root\.tmp"
$env:TMP = "$Root\.tmp"
New-Item -ItemType Directory -Force "$Root\.tmp", "$Root\logs", "$Root\results\chain", "$W\tc", "$W\ic", "$W\pycache" | Out-Null
Remove-Item Env:\PYTHONSAFEPATH -ErrorAction SilentlyContinue
$env:PYTHONPATH = "$Root;$Proj\sitecustom;$Proj\repo"         # sitecustom: Python 3.12 temp-dir ACL fix; repo by its real path (no junction)
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONUTF8 = '1'
$env:WANDB_MODE = 'disabled'
$env:NESTOR_CKPT_PINS = "$Root\ckpt_pins_5b.json"
$env:PYTHONPYCACHEPREFIX = "$W\pycache"                        # isolation only: no bytecode written into the project tree
$env:VSLANG = '1033'                                          # English (ASCII) MSVC messages: a first-time Triton build prints a
                                                                # localized OEM-code-page link.exe line that crashes run_continual.evaluate's UTF-8 capture
$py = "$Proj\.venv\nestor\Scripts\python.exe"                  # real venv path: a junctioned venv breaks Triton's cl.exe build (realpath)
$log = "$Root\logs\stageB5b_chain.log"

function Write-Log([string]$msg) {
    $line = "[stageB5b] $(Get-Date -Format s) $msg"
    $line | Out-File -Append -Encoding utf8 $log
    Write-Host $line
}
function Invoke-Py([string]$name, [string[]]$argv, [switch]$TorchFree) {
    $saved = $env:PATH
    if ($TorchFree -and (Test-Path $CondaLibBin)) { $env:PATH = "$CondaLibBin;$saved" }
    $slog = "$Root\logs\chain_$name.log"
    "##### $(Get-Date -Format s) $py $($argv -join ' ')" | Out-File -Append -Encoding utf8 $slog
    try {
        & $py @argv 2>&1 | Out-File -Append -Encoding utf8 $slog
        $rc = $LASTEXITCODE
    } finally { $env:PATH = $saved }
    return $rc
}
function Test-Done([string]$step) { return (Test-Path "$Root\results\chain\$step.done") }
function Set-Done([string]$step, [string]$info) {
    "$(Get-Date -Format s) $info" | Out-File -Encoding ascii "$Root\results\chain\$step.done"
    Write-Log "--- $step done: $info"
}
function Get-GpuSample {
    $o = & nvidia-smi --query-gpu=memory.used,utilization.gpu,power.draw --format=csv,noheader,nounits 2>$null
    if (-not $o) { return $null }
    $a = ([string]($o | Select-Object -First 1)).Split(',')
    return @([int]$a[0].Trim(), [int]$a[1].Trim(), [double]::Parse($a[2].Trim(), [Globalization.CultureInfo]::InvariantCulture))
}
function Wait-GpuIdle {
    $ok = 0; $n = 0; $s = $null
    while ($ok -lt $IdleSamples) {
        $s = Get-GpuSample
        if ($s -and ($s[0] -le $IdleMaxMiB) -and ($s[1] -le $IdleMaxUtil) -and ($s[2] -le $IdleMaxW)) { $ok++ } else { $ok = 0 }
        if (($n % 20) -eq 0) { Write-Log "GPU wait: memory.used $($s[0]) MiB, util $($s[1]) %, power $($s[2]) W, consecutive idle samples $ok/$IdleSamples" }
        $n++
        if ($ok -lt $IdleSamples) { Start-Sleep -Seconds $IdleIntervalSec }
    }
    Write-Log "GPU idle (no competing compute): $IdleSamples consecutive samples $IdleIntervalSec s apart with memory.used <= $IdleMaxMiB MiB, power <= $IdleMaxW W, util <= $IdleMaxUtil % (last: $($s[0]) MiB, $($s[1]) %, $($s[2]) W)"
}

Write-Log "##### start (PID $PID); python $py; OMP/MKL $env:OMP_NUM_THREADS, compile threads $env:TORCHINDUCTOR_COMPILE_THREADS, VRAM guard $env:NESTOR_VRAM_GUARD @ $env:NESTOR_VRAM_BUDGET_FRAC, MEM_FRAC $env:MEM_FRAC, priority $((Get-Process -Id $PID).PriorityClass), pins $env:NESTOR_CKPT_PINS"

# ------------------------------------------------------------------ pins (chain6b lines 193-198; full sha256, both names required)
$rc = Invoke-Py 'pins' @("$Root\pins_check.py", 'verify', '--pins', "$Root\ckpt_pins_5b.json", '--root', $Root, '--full',
                         '--require', 'moe_100m,nestor_100m', '--out', "$Root\logs\pins_verify.json")
if ($rc -ne 0) { Write-Log "checkpoint pins failed (exit $rc; logs\chain_pins.log)"; exit 12 }
Write-Log 'pins verified (size + sha256)'

if (-not $SkipIdleWait) { Wait-GpuIdle }
$mon = $null
try {
    $mon = Start-Process -FilePath 'nvidia-smi' -ArgumentList '--query-gpu=timestamp,memory.used,utilization.gpu,power.draw,temperature.gpu', '--format=csv', '-l', '60' -RedirectStandardOutput "$Root\logs\gpu_monitor_$(Get-Date -Format yyyyMMdd_HHmmss).csv" -NoNewWindow -PassThru
    Write-Log "GPU monitor PID $($mon.Id) (60 s)"
} catch { Write-Log "GPU monitor not started: $_" }
function Stop-Mon { if ($mon -and -not $mon.HasExited) { Stop-Process -Id $mon.Id -ErrorAction SilentlyContinue; Write-Log 'GPU monitor stopped' } }

# ------------------------------------------------------------------ stage B (run_continual.py B) + completeness
if (-not (Test-Done 'stageB')) {
    Write-Log '=== stageB'
    $rc = Invoke-Py 'stageB' @("$Root\run_continual.py", 'B')
    Write-Log "stageB exit $rc"
    if ($rc -ne 0) { Stop-Mon; Write-Log 'reproduction stage B failed'; exit $rc }
    $rc = Invoke-Py 'stageB_check' @("$W\tools\check_stageB5b.py", '--root', $Root, '--pins', "$Root\ckpt_pins_5b.json")
    if ($rc -ne 0) { Stop-Mon; Write-Log "stage B incomplete or off-recipe (exit $rc; logs\chain_stageB_check.log)"; exit 20 }
    Set-Done 'stageB' '26/26 stage-B results (2 models), registered micro/ckpt'
} else { Write-Log 'skip stageB (done)' }

# ------------------------------------------------------------------ per-window re-evaluation (stageB_windows.py)
if (-not (Test-Done 'stageB_windows')) {
    Write-Log '=== stageB_windows'
    $rc = Invoke-Py 'stageB_windows' @("$Root\stageB_windows.py")
    Write-Log "stageB_windows exit $rc"
    if ($rc -ne 0) { Stop-Mon; Write-Log 'per-window re-evaluation failed'; exit $rc }
    Set-Done 'stageB_windows' 'per-window re-evaluation done'
} else { Write-Log 'skip stageB_windows (done)' }

# ------------------------------------------------------------------ analyze_stageB.py (torch-free; writes results\stageB_summary.json inside the working root)
if (-not (Test-Done 'stageB_analyze')) {
    Write-Log '=== stageB_analyze'
    $rc = Invoke-Py 'stageB_analyze' @("$Root\analyze_stageB.py") -TorchFree
    Write-Log "stageB_analyze exit $rc"
    if ($rc -ne 0) { Stop-Mon; exit $rc }
    Set-Done 'stageB_analyze' 'stage-B tables written (working root)'
} else { Write-Log 'skip stageB_analyze (done)' }
Stop-Mon
Write-Log '##### all steps done'
exit 0
