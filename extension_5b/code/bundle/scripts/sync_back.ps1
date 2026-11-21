<#
.SYNOPSIS
  Pull the exploratory MI300X results from the droplet (ssh alias rgf-mi300x) into mi300x\results
  and check every file's sha256. Safe to run repeatedly, also while stage 2 is still training.
.DESCRIPTION
  1. On the droplet: hash every file under <work dir>/results (sha256sum) and pack all files except checkpoints
     (*.pt) into one tar under /tmp.
  2. Download the hash list and the tar with scp; check the tar's sha256; unpack it into a NEW folder
     results\sync_<UTC stamp>\ (earlier snapshots are never touched); check every unpacked file against the list.
  3. With -WithCheckpoints: download each results/export/*.pt to results\export\ once. A file that already exists
     locally with the expected hash is skipped; one with a different hash stops the script (nothing is overwritten).
     Interrupted downloads resume (sftp reget on <name>.part), and the .part file is renamed only after its hash matches.
  The remote temporary files are removed afterwards. -DryRun prints the commands and contacts no host.
.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File sync_back.ps1 -HostAlias rgf-mi300x -WithCheckpoints
#>
param(
  [string]$HostAlias = 'rgf-mi300x',
  [string]$RemoteDir = '',
  [string]$LocalRoot = 'mi300x\results',
  [switch]$WithCheckpoints,
  [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
function Say([string]$m) { Write-Host ('[sync {0:HH:mm:ss}Z] {1}' -f (Get-Date).ToUniversalTime(), $m) }
function Invoke-Remote([string]$cmd) {
  if ($DryRun) { Say "DRY ssh $HostAlias `"$cmd`""; return '' }
  $out = & ssh -o BatchMode=yes $HostAlias $cmd
  if ($LASTEXITCODE -ne 0) { throw "ssh failed ($LASTEXITCODE): $cmd" }
  return ($out -join "`n")
}
function Get-Sha([string]$p) { (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant() }

$stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMdd_HHmmss')
if (-not $RemoteDir) {
  if ($DryRun) { $RemoteDir = '<hostdir from /root/rgf_hostdir.txt>' } else { $RemoteDir = (Invoke-Remote 'cat /root/rgf_hostdir.txt').Trim() }
  if (-not $RemoteDir) { throw 'remote work directory unknown: pass -RemoteDir' }
}
$snap = Join-Path $LocalRoot "sync_$stamp"
if (Test-Path -LiteralPath $snap) { throw "$snap exists already" }
$rtmp = "/tmp/rgf_sync_$stamp"
Say "remote: hash list and tar of $RemoteDir/results"
Invoke-Remote ("mkdir -p $rtmp && cd '$RemoteDir/results' && find . -type f ! -name '*.tmp' ! -name '*.part' -print0 | sort -z | xargs -0 sha256sum > $rtmp/SUMS && " +
               "tar --exclude='*.pt' --exclude='*.tmp' --exclude='*.part' -cf $rtmp/results.tar -C '$RemoteDir' results && " +
               "sha256sum $rtmp/results.tar | cut -d' ' -f1 > $rtmp/results.tar.sha256 && du -sh $rtmp/results.tar") | Out-Null
if (-not $DryRun) { New-Item -ItemType Directory -Path $snap | Out-Null }
foreach ($f in 'SUMS', 'results.tar.sha256', 'results.tar') {
  if ($DryRun) { Say "DRY scp ${HostAlias}:$rtmp/$f $snap\$f"; continue }
  & scp -o BatchMode=yes "${HostAlias}:$rtmp/$f" (Join-Path $snap $f)
  if ($LASTEXITCODE -ne 0) { throw "scp of $f failed" }
}
if ($DryRun) { Say 'DRY tar -xf results.tar; verify every file against SUMS'; Say 'dry run complete'; return }
$expTar = (Get-Content -LiteralPath (Join-Path $snap 'results.tar.sha256') -Raw).Trim()
if ((Get-Sha (Join-Path $snap 'results.tar')) -ne $expTar) { throw 'results.tar hash mismatch after download' }
& tar -xf (Join-Path $snap 'results.tar') -C $snap
if ($LASTEXITCODE -ne 0) { throw 'tar extraction failed' }
$sums = @{}
foreach ($line in Get-Content -LiteralPath (Join-Path $snap 'SUMS')) {
  if ($line -match '^([0-9a-f]{64})\s+\*?\./(.+)$') { $sums[$Matches[2]] = $Matches[1] }
}
$ok = 0; $bad = @(); $later = 0
foreach ($k in $sums.Keys) {
  if ($k -like '*.pt') { continue }
  $p = Join-Path (Join-Path $snap 'results') ($k -replace '/', '\')
  if (-not (Test-Path -LiteralPath $p)) { $later++; continue }   # written on the droplet after the hash list (growing log)
  if ((Get-Sha $p) -eq $sums[$k]) { $ok++ } else { $bad += $k }
}
Say ("verified {0} files; {1} mismatched; {2} not in the tar" -f $ok, $bad.Count, $later)
foreach ($b in $bad) { Say "  MISMATCH $b (a log that grew between hashing and packing is expected; anything else is not)" }

if ($WithCheckpoints) {
  $exp = Join-Path $LocalRoot 'export'
  New-Item -ItemType Directory -Force -Path $exp | Out-Null
  foreach ($k in ($sums.Keys | Where-Object { $_ -like '*.pt' } | Sort-Object)) {
    $name = Split-Path $k -Leaf
    $dst = Join-Path $exp $name
    if (Test-Path -LiteralPath $dst) {
      if ((Get-Sha $dst) -eq $sums[$k]) { Say "present  $name"; continue }
      throw "$dst exists with a different hash; not overwritten"
    }
    $part = "$dst.part"
    $verb = 'get'; if (Test-Path -LiteralPath $part) { $verb = 'reget' }
    $batch = Join-Path $env:TEMP "rgf_sftp_$stamp.txt"
    Set-Content -Path $batch -Encoding ascii -Value ("$verb `"$RemoteDir/results/$k`" `"" + ($part -replace '\\', '/') + '"')
    Say "$verb $name"
    & sftp -o BatchMode=yes -b $batch $HostAlias
    $rc = $LASTEXITCODE; Remove-Item -LiteralPath $batch -ErrorAction SilentlyContinue
    if ($rc -ne 0) { throw "sftp $verb of $name failed (re-run to resume)" }
    if ((Get-Sha $part) -ne $sums[$k]) { throw "$name hash mismatch after download; the .part file is kept for inspection" }
    Rename-Item -LiteralPath $part -NewName $name
    Say "ok       $name"
  }
}
Invoke-Remote "rm -rf $rtmp" | Out-Null
$rec = [ordered]@{ utc = $stamp; host_alias = $HostAlias; remote_dir = $RemoteDir; snapshot = $snap; verified = $ok; mismatched = $bad; with_checkpoints = [bool]$WithCheckpoints }
$rec | ConvertTo-Json | Set-Content -Encoding utf8 -LiteralPath (Join-Path $snap 'sync_record.json')
Say "done -> $snap"
