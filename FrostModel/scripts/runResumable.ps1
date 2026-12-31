# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Tsukikage-Studio / JingYiZhang
# Created: 2026-12-31
#
# Supervisor for long FrostModel runs that can be interrupted by network or
# terminal disconnects. Relaunches runExp.py with --autoResume until training
# exits cleanly, so each restart continues from the highest-step checkpoint
# (latest.pt / best.pt / final.pt) in experiments/<id>/.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts/runResumable.ps1 -ExpId <id> `
#       -TrainArgs @("--preset", "114m-s2", "--override", "lr=1.2e-3", ...)
#
# Graceful stop (takes effect before the next launch):
#   New-Item experiments/<id>/STOP -ItemType File
param(
    [Parameter(Mandatory = $true)][string]$ExpId,
    [string[]]$TrainArgs = @(),
    [int]$MaxRestarts = 10000,
    [int]$RetryDelaySec = 10,
    [string]$Python = ""
)

$ErrorActionPreference = "Stop"
# Allow either an array (-TrainArgs @("a","b")) or a single space-separated
# string (-TrainArgs "--a 1 --b 2"), which is easier to pass via -File.
if ($TrainArgs.Count -eq 1 -and $TrainArgs[0] -match '\s') {
    $TrainArgs = @($TrainArgs[0] -split '\s+' | Where-Object { $_ })
}
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
if (-not $Python) {
    $venvPy = Join-Path $Root ".venv\Scripts\python.exe"
    $Python = if (Test-Path -LiteralPath $venvPy) { $venvPy } else { "python" }
}
$runner = Join-Path $Root "runExp.py"
$expDir = Join-Path $Root "experiments\$ExpId"
$stopFile = Join-Path $expDir "STOP"
$supLog = Join-Path $expDir "supervisor.log"
New-Item -ItemType Directory -Path $expDir -Force | Out-Null
if (Test-Path -LiteralPath $stopFile) {
    Remove-Item -LiteralPath $stopFile -Force
}

$launch = 0
$restarts = 0
while ($true) {
    if (Test-Path -LiteralPath $stopFile) {
        $msg = "[supervisor] STOP flag found, exiting (launch=$launch)"
        Write-Host $msg
        Add-Content -LiteralPath $supLog -Value ("{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg) -Encoding UTF8
        break
    }
    $launch++
    $cmdArgs = @($runner, "--id", $ExpId, "--", "--autoResume") + $TrainArgs
    $msg = "[supervisor] launch #$launch (restarts=$restarts) python=$Python args=$($TrainArgs -join ' ')"
    Write-Host $msg
    Add-Content -LiteralPath $supLog -Value ("{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg) -Encoding UTF8

    & $Python @cmdArgs
    $rc = $LASTEXITCODE
    if ($rc -eq 0) {
        $msg = "[supervisor] training finished cleanly (launch=$launch)"
        Write-Host $msg
        Add-Content -LiteralPath $supLog -Value ("{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg) -Encoding UTF8
        break
    }
    if (Test-Path -LiteralPath $stopFile) {
        $msg = "[supervisor] STOP flag found after exit=$rc, not restarting"
        Write-Host $msg
        Add-Content -LiteralPath $supLog -Value ("{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg) -Encoding UTF8
        break
    }
    $restarts++
    if ($restarts -gt $MaxRestarts) {
        $msg = "[supervisor] max restarts ($MaxRestarts) reached after exit=$rc, giving up"
        Write-Warning $msg
        Add-Content -LiteralPath $supLog -Value ("{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg) -Encoding UTF8
        break
    }
    $msg = "[supervisor] exit=$rc, retry #$restarts in ${RetryDelaySec}s from latest checkpoint"
    Write-Warning $msg
    Add-Content -LiteralPath $supLog -Value ("{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg) -Encoding UTF8
    Start-Sleep -Seconds $RetryDelaySec
}

Write-Host "[supervisor] log: $supLog"
