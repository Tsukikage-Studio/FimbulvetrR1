@echo off
setlocal EnableExtensions
rem FrostModel training environment setup for cmd.exe
rem Creates the venv INSIDE this project folder: <FrostModel>\.venv

for %%I in ("%~dp0..") do set "ROOT=%%~fI"
pushd "%ROOT%" || exit /b 1
set "VENV=%ROOT%\.venv"
set "PY=%VENV%\Scripts\python.exe"

rem Prefer the py launcher (system Python 3.9); fall back to python on PATH.
set "BASEPY="
where py >nul 2>nul
if %ERRORLEVEL%==0 (
  py -3.9 -c "import sys" >nul 2>nul
  if not errorlevel 1 set "BASEPY=py"
)
if not defined BASEPY (
  where python >nul 2>nul
  if not errorlevel 1 set "BASEPY=python"
)
if not defined BASEPY (
  echo [setup] No system Python found. Install Python 3.9+ with py launcher first.
  popd
  exit /b 1
)
echo [setup] base launcher: %BASEPY%

if not exist "%PY%" (
  echo [setup] creating venv at "%VENV%"
  if "%BASEPY%"=="py" (
    py -3.9 -m venv "%VENV%"
  ) else (
    python -m venv "%VENV%"
  )
  if errorlevel 1 goto :fail
)

set "PIP_CACHE_DIR=%ROOT%\.pipCache"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"

echo [setup] upgrading pip
"%PY%" -m pip install --upgrade pip -i https://mirrors.aliyun.com/pypi/simple/ || goto :fail

echo [setup] installing torch cu128 (about 2.5GB, be patient, aliyun mirror first)
"%PY%" -m pip install "torch==2.8.0+cu128" -f https://mirrors.aliyun.com/pytorch-wheels/cu128/ -i https://mirrors.aliyun.com/pypi/simple/ --timeout 60 --retries 10
if errorlevel 1 (
  echo [setup] aliyun mirror failed, retrying official pytorch index
  "%PY%" -m pip install torch --index-url https://download.pytorch.org/whl/cu128 || goto :fail
)

echo [setup] installing tokenizers / numpy / pyarrow
"%PY%" -m pip install "tokenizers>=0.20" "numpy>=1.26" "pyarrow>=15" -i https://mirrors.aliyun.com/pypi/simple/ || goto :fail

echo [setup] verifying
"%PY%" -c "import torch, tokenizers, numpy, pyarrow; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'); print('tokenizers', tokenizers.__version__)"
if errorlevel 1 goto :fail
echo [setup] done. Use: %PY%
popd
endlocal
exit /b 0

:fail
set "RC=%ERRORLEVEL%"
echo [setup] FAILED with exit code %RC%
popd
endlocal
exit /b %RC%
