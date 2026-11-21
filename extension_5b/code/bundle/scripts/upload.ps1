<#
.SYNOPSIS
  Upload the exploratory MI300X bundle (code, base checkpoints, held-out bins) to the droplet, then verify hashes there.
.DESCRIPTION
  Reads bundle_manifest.json and uploads, in its priority order, every file marked "required" (plus "optional" with
  -IncludeOptional, plus "fallback" raw shards with -IncludeFallback) to <host work dir>/<remote_path> with sftp.
  The manifest itself is uploaded first to incoming/bundle_manifest.json and compared by sha256. A file already
  complete on the droplet (same size) is skipped; a partial one is resumed (sftp reput). Afterwards the
  droplet runs "sha256sum -c" on incoming/SHA256SUMS.upload. The host work directory is read from
  /root/rgf_hostdir.txt (written by host_container.sh) unless -RemoteDir is given. Nothing is deleted anywhere.
  -DryRun prints what would be done and contacts no host.
.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File upload.ps1 -HostAlias rgf-mi300x
  powershell -NoProfile -ExecutionPolicy Bypass -File upload.ps1 -DryRun
#>
param(
  [string]$HostAlias = 'rgf-mi300x',
  [string]$RemoteDir = '',
  [string]$Manifest = 'mi300x\bundle\bundle_manifest.json',
  [switch]$IncludeOptional,
  [switch]$IncludeFallback,
  [string[]]$Only = @(),
  [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
function Say([string]$m) { Write-Host ('[upload {0:HH:mm:ss}Z] {1}' -f (Get-Date).ToUniversalTime(), $m) }
function Invoke-Remote([string]$cmd) {
  if ($DryRun) { Say "DRY ssh $HostAlias `"$cmd`""; return '' }
  $out = & ssh -o BatchMode=yes $HostAlias $cmd
  if ($LASTEXITCODE -ne 0) { throw "ssh failed ($LASTEXITCODE): $cmd" }
  return ($out -join "`n")
}
function Invoke-Sftp([string[]]$lines) {
  if ($DryRun) { foreach ($l in $lines) { Say "DRY sftp> $l" }; return }
  $batch = Join-Path $env:TEMP ('rgf_sftp_{0}.txt' -f [guid]::NewGuid().ToString('N'))
  Set-Content -Path $batch -Value $lines -Encoding ascii
  try {
    & sftp -o BatchMode=yes -b $batch $HostAlias
    if ($LASTEXITCODE -ne 0) { throw "sftp failed ($LASTEXITCODE)" }
  } finally { Remove-Item -LiteralPath $batch -ErrorAction SilentlyContinue }
}

if (-not $DryRun) { foreach ($c in 'ssh', 'sftp') { if (-not (Get-Command $c -ErrorAction SilentlyContinue)) { throw "$c not found (OpenSSH client)" } } }
$man = Get-Content -Raw -LiteralPath $Manifest | ConvertFrom-Json
if (-not $RemoteDir) {
  if ($DryRun) { $RemoteDir = '<hostdir from /root/rgf_hostdir.txt>' }
  else { $RemoteDir = (Invoke-Remote 'cat /root/rgf_hostdir.txt').Trim() }
  if (-not $RemoteDir) { throw 'remote work directory unknown: run host_container.sh on the droplet or pass -RemoteDir' }
}
$want = @('required')
if ($IncludeOptional) { $want += 'optional' }
if ($IncludeFallback) { $want += 'fallback' }
$items = @($man.files | Where-Object { $want -contains $_.upload } | Sort-Object { [int]$_.priority })
if ($Only.Count -gt 0) { $items = @($items | Where-Object { $Only -contains $_.name }) }
$total = ($items | Measure-Object -Property bytes -Sum).Sum
Say ('{0} files, {1:N3} GB -> {2}:{3}' -f $items.Count, ($total / 1e9), $HostAlias, $RemoteDir)
foreach ($mbit in 20, 50, 100) { Say ('  at {0,3} Mbit/s: {1:N1} min' -f $mbit, ($total * 8 / ($mbit * 1e6) / 60)) }

$t0 = Get-Date
# the manifest itself (it cannot list its own hash): always uploaded first, then compared by sha256
$mfLocal = (Resolve-Path -LiteralPath $Manifest).Path
$mfHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $mfLocal).Hash.ToLower()
$mfRemote = "$RemoteDir/incoming/bundle_manifest.json"
Say "put      bundle_manifest.json (sha256 $($mfHash.Substring(0, 16)))"
if (-not $DryRun) { [void](Invoke-Remote "mkdir -p '$RemoteDir/incoming'") }
Invoke-Sftp @("put `"$($mfLocal -replace '\\', '/')`" `"$mfRemote`"")
if (-not $DryRun) {
  $rh = ((Invoke-Remote "sha256sum '$mfRemote'").Trim() -split '\s+')[0]
  if ($rh -ne $mfHash) { throw "bundle_manifest.json differs on the droplet ($rh vs $mfHash)" }
}
foreach ($it in $items) {
  $local = [string]$it.local_path
  if (-not (Test-Path -LiteralPath $local)) { throw "missing local file $local" }
  $len = (Get-Item -LiteralPath $local).Length
  if ($len -ne [int64]$it.bytes) { throw "size of $local is $len, the manifest says $($it.bytes)" }
  $remote = "$RemoteDir/$($it.remote_path)"
  $rdir = $remote.Substring(0, $remote.LastIndexOf('/'))
  $have = -1
  if (-not $DryRun) {
    $s = Invoke-Remote "mkdir -p '$rdir' && (stat -c %s '$remote' 2>/dev/null || echo -1)"
    $have = [int64]($s.Trim())
  }
  $lp = $local -replace '\\', '/'
  if ($have -eq $len) { Say "present  $($it.name) ($len B)"; continue }
  if ($have -gt 0 -and $have -lt $len) { Say "resume   $($it.name) at $have of $len B"; Invoke-Sftp @("reput `"$lp`" `"$remote`"") }
  else { Say ('put      {0} ({1:N1} MB)' -f $it.name, ($len / 1e6)); Invoke-Sftp @("put `"$lp`" `"$remote`"") }
}
$dt = ((Get-Date) - $t0).TotalSeconds
Say ('transfer finished in {0:N0} s' -f $dt)
Say 'remote hash check (sha256sum -c incoming/SHA256SUMS.upload)'
$chk = Invoke-Remote "cd '$RemoteDir' && sha256sum -c --ignore-missing incoming/SHA256SUMS.upload"
if (-not $DryRun) {
  Write-Host $chk
  if ($chk -match 'FAILED') { throw 'hash check FAILED on the droplet for at least one file (see above); re-run upload.ps1 -Only <name>' }
  Say 'all uploaded files verified on the droplet'
}
