# FrostModel training environment setup (run in a normal PowerShell terminal).
# Creates the venv INSIDE this project folder: <FrostModel>\.venv (all stays on the project drive).
# Requires: system Python 3.9+ (py launcher preferred, falls back to python on PATH)
#           and an NVIDIA Blackwell GPU (sm_120 -> cu128 torch).
# Note: torch cu128 wheels for Python 3.9 stop at 2.8.0; Python 3.10+ gets 2.9+.

$ErrorActionPreference = "Stop"

$Root  = Split-Path -Parent $PSScriptRoot          # ...\FrostModel
$Venv  = Join-Path $Root ".venv"
$py    = Join-Path $Venv "Scripts\python.exe"
$Cache = Join-Path $Root ".pipCache"

# Pick the system interpreter: prefer py -3.9, then plain python.
$pythonExe = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    try {
        $cand = (& py -3.9 -c "import sys; print(sys.executable)" 2>$null)
        if ($LASTEXITCODE -eq 0 -and $cand) { $pythonExe = "$cand".Trim() }
    } catch { }
}
if (-not $pythonExe) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { $pythonExe = $cmd.Source }
}
if (-not $pythonExe) { throw "No system Python found. Install Python 3.9+ (with py launcher) first." }
Write-Host "[setup] base python: $pythonExe"

New-Item -ItemType Directory -Force -Path $Cache | Out-Null
if (-not (Test-Path $py)) {
    Write-Host "[setup] creating venv at $Venv"
    & $pythonExe -m venv $Venv
}

$env:PIP_CACHE_DIR = $Cache
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"

Write-Host "[setup] upgrading pip"
& $py -m pip install --upgrade pip -i https://mirrors.aliyun.com/pypi/simple/

Write-Host "[setup] installing torch cu128 (about 2.5GB, be patient, aliyun mirror first)"
& $py -m pip install "torch==2.8.0+cu128" -f https://mirrors.aliyun.com/pytorch-wheels/cu128/ -i https://mirrors.aliyun.com/pypi/simple/ --timeout 60 --retries 10
if ($LASTEXITCODE -ne 0) {
    Write-Host "[setup] aliyun mirror failed, retrying official pytorch index"
    & $py -m pip install torch --index-url https://download.pytorch.org/whl/cu128
    if ($LASTEXITCODE -ne 0) { throw "[setup] torch install failed on both mirrors" }
}

Write-Host "[setup] installing tokenizers / numpy / pyarrow"
& $py -m pip install "tokenizers>=0.20" "numpy>=1.26" "pyarrow>=15" -i https://mirrors.aliyun.com/pypi/simple/

Write-Host "[setup] verifying"
& $py -c "import torch, tokenizers, numpy, pyarrow; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'); print('tokenizers', tokenizers.__version__)"
Write-Host "[setup] done. Use: $py"
