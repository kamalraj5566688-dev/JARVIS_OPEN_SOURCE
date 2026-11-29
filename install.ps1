#Requires -Version 5.1
<#
    J.A.R.V.I.S. — Windows installer
    --------------------------------
    Creates a local virtual environment, installs runtime dependencies,
    downloads the offline models (Vosk + Kokoro), and creates Desktop and
    Start Menu shortcuts. Safe to re-run.

    Usage (from the repo root):
        powershell -ExecutionPolicy Bypass -File .\install.ps1
#>

$ErrorActionPreference = 'Stop'

$ProjectRoot = $PSScriptRoot
$VenvDir     = Join-Path $ProjectRoot '.venv'
$VenvPy      = Join-Path $VenvDir 'Scripts\python.exe'
$ReqRuntime  = Join-Path $ProjectRoot 'requirements-runtime.txt'
$SetupModels = Join-Path $ProjectRoot 'setup_models.py'
$MainPy      = Join-Path $ProjectRoot 'main.py'

function Write-Step([string]$Message) {
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Get-PythonVersion {
    $raw = & python -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $raw) { return $null }
    return $raw.Trim()
}

Write-Host ''
Write-Host '  J.A.R.V.I.S. — Installer' -ForegroundColor Green
Write-Host '  Offline-first Windows voice assistant' -ForegroundColor DarkGray
Write-Host ''

# --- 1. Verify Python -------------------------------------------------------
Write-Step 'Checking Python 3.11+...'
$pyVersion = Get-PythonVersion
if (-not $pyVersion) {
    throw 'Python was not found on PATH. Install Python 3.11+ from https://www.python.org/downloads/ and re-run.'
}
$parts = $pyVersion.Split('.')
if ([int]$parts[0] -lt 3 -or ([int]$parts[1] -lt 11)) {
    throw "Python 3.11+ is required (found $pyVersion)."
}
Write-Host "    Python $pyVersion detected." -ForegroundColor DarkGray

# --- 2. Virtual environment -------------------------------------------------
if (-not (Test-Path -LiteralPath $VenvPy)) {
    Write-Step 'Creating virtual environment (.venv)...'
    & python -m venv $VenvDir
} else {
    Write-Step 'Virtual environment already exists.'
}

Write-Step 'Upgrading pip...'
& $VenvPy -m pip install --upgrade pip | Out-Null

# --- 3. Runtime dependencies ------------------------------------------------
Write-Step 'Installing runtime dependencies...'
& $VenvPy -m pip install -r $ReqRuntime

# --- 4. Offline models ------------------------------------------------------
Write-Step 'Downloading offline models (Vosk + Kokoro)...'
& $VenvPy $SetupModels

# --- 5. Ollama check --------------------------------------------------------
Write-Step 'Checking Ollama...'
$ollama = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $ollama) {
    Write-Warning 'Ollama was not found. Install it from https://ollama.com, then run: ollama pull qwen2.5:1.5b'
} else {
    Write-Host '    Ollama detected.' -ForegroundColor DarkGray
}

# --- 6. Shortcuts -----------------------------------------------------------
Write-Step 'Creating shortcuts...'
$shell = New-Object -ComObject WScript.Shell

$desktopLnk = Join-Path ([Environment]::GetFolderPath('Desktop')) 'J.A.R.V.I.S..lnk'
$desktop = $shell.CreateShortcut($desktopLnk)
$desktop.TargetPath = $VenvPy
$desktop.Arguments = "`"$MainPy`""
$desktop.WorkingDirectory = $ProjectRoot
$desktop.WindowStyle = 1
$desktop.Description = 'J.A.R.V.I.S. — Offline Voice Assistant'
$desktop.Save()

$programs = Join-Path ([Environment]::GetFolderPath('Programs')) 'J.A.R.V.I.S.'
if (-not (Test-Path -LiteralPath $programs)) {
    New-Item -ItemType Directory -Path $programs | Out-Null
}
$startLnk = Join-Path $programs 'J.A.R.V.I.S..lnk'
$start = $shell.CreateShortcut($startLnk)
$start.TargetPath = $VenvPy
$start.Arguments = "`"$MainPy`""
$start.WorkingDirectory = $ProjectRoot
$start.WindowStyle = 1
$start.Description = 'J.A.R.V.I.S. — Offline Voice Assistant'
$start.Save()

# --- 7. Done ----------------------------------------------------------------
Write-Host ''
Write-Host '  Installation complete.' -ForegroundColor Green
Write-Host '  Launch J.A.R.V.I.S. from the Desktop or Start Menu shortcut.' -ForegroundColor DarkGray
Write-Host '  First run: say "Jarvis" or press Enter in the terminal.' -ForegroundColor DarkGray
Write-Host ''