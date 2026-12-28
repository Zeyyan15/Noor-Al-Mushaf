# Start the Noor-Al-Mushaf backend.
#
#   .\scripts\start-backend.ps1            # REAL speech recognition (default; G10, D-055)
#   .\scripts\start-backend.ps1 -TestMode  # scripted TEST MODE (development fallback, labelled)
#
# Real recognition loads the local checkpoint weights\jonatasgrosman-xlsr53-ar\<revision>
# (about 1.2 GB, no download). Startup takes about 30-60 s; wait for
# "Application startup complete." If the model cannot load, the backend refuses to start
# and never falls back to TEST MODE.

param(
    [switch]$TestMode,
    # Live Tajweed stays off (D-007) unless you pass a RECORDED approval reference,
    # e.g. -TajweedApproval "D-007:D-0xx". The server refuses a malformed value.
    [string]$TajweedApproval = "",
    [string]$Script = "fatiha_in_order",
    [int]$Port = 8000
)

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if ($TestMode) {
    $env:RECITATION_PROVIDER = "scripted"
    $env:RECITATION_SCRIPT = $Script
    Write-Host "Starting backend in TEST MODE (scripted, not speech recognition) on port $Port"
} else {
    $env:RECITATION_PROVIDER = "ctc-baseline"
    Remove-Item Env:RECITATION_SCRIPT -ErrorAction SilentlyContinue
    Write-Host "Starting backend with REAL speech recognition on port $Port (loading the model...)"
}

# D-057: the recitation-library shard check (about 50-75 s of CPU) runs when the
# Library page is first opened, not at startup, so it never competes with live
# recognition on a 2-core laptop. Set RECITATION_LIBRARY_WARMUP=1 to check at startup.
Remove-Item Env:RECITATION_LIBRARY_WARMUP -ErrorAction SilentlyContinue
if ($TajweedApproval) {
    $env:TAJWEED_ASSESSMENT_APPROVAL = $TajweedApproval
    Write-Host "Live Tajweed assessment requested with approval $TajweedApproval (experimental, not validated)"
} else {
    Remove-Item Env:TAJWEED_ASSESSMENT_APPROVAL -ErrorAction SilentlyContinue
}

& "$root\.venv\Scripts\python.exe" -m uvicorn backend.app.main:app --host 127.0.0.1 --port $Port
