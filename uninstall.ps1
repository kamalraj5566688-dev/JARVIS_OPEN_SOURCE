#Requires -Version 5.1
<#
    J.A.R.V.I.S. — Uninstaller
    --------------------------
    Removes the virtual environment and shortcuts. Downloaded models and
    local data (memory, traces, voice profile) are preserved by default.
    Pass -RemoveData to also delete models and local data.

    Usage:
        powershell -ExecutionPolicy Bypass -File .\uninstall.ps1 [-RemoveData]
#>

param(
    [switch]$RemoveData
)

$ErrorActionPreference = 'Stop'

$ProjectRoot = $PSScriptRoot
$VenvDir     = Join-Path $ProjectRoot '.venv'
$ModelsDir   = Join-Path $ProjectRoot 'models'
$DataFiles   = @(
    'jarvis_memory.json',
    'traces.jsonl',
    'voice_profile.npy',
    'voice_profile.npy.meta.json',
    'training_state.json',
    'dataset_jarvis_sft.json'
)

function Write-Step([string]$Message) {
    Write-Host "==> $Message" -ForegroundColor Cyan
}

Write-Host ''
Write-Host '  J.A.R.V.I.S. — Uninstaller' -ForegroundColor Yellow
Write-Host ''

Write-Step 'Removing shortcuts...'
$shell = New-Object -ComObject WScript.Shell
$desktopLnk = Join-Path ([Environment]::GetFolderPath('Desktop')) 'J.A.R.V.I.S..lnk'
$startLnk   = Join-Path ([Environment]::GetFolderPath('Programs')) 'J.A.R.V.I.S.' 'J.A.R.V.I.S..lnk'
foreach ($lnk in @($desktopLnk, $startLnk)) {
    if (Test-Path -LiteralPath $lnk) { Remove-Item -LiteralPath $lnk -Force }
}
$startDir = Join-Path ([Environment]::GetFolderPath('Programs')) 'J.A.R.V.I.S.'
if (Test-Path -LiteralPath $startDir) {
    Remove-Item -LiteralPath $startDir -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Step 'Removing virtual environment...'
if (Test-Path -LiteralPath $VenvDir) {
    Remove-Item -LiteralPath $VenvDir -Recurse -Force
}

if ($RemoveData) {
    Write-Step 'Removing models and local data...'
    if (Test-Path -LiteralPath $ModelsDir) {
        Remove-Item -LiteralPath $ModelsDir -Recurse -Force
    }
    foreach ($file in $DataFiles) {
        $path = Join-Path $ProjectRoot $file
        if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path -Force }
    }
} else {
    Write-Host '    Models and local data preserved (use -RemoveData to delete).' -ForegroundColor DarkGray
}

Write-Host ''
Write-Host '  Uninstall complete.' -ForegroundColor Green
Write-Host ''