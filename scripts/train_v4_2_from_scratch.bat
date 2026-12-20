@echo off
setlocal
chcp 65001 >nul 2>&1
title HSVC-Base-48k v4.2 From-Scratch Trainer

REM One-click Windows environment installer + from-scratch trainer for HSVC-Base-48k v4.2 (48000_v4_2_spin, spin-v2).
REM Uses uv + Python 3.12 + CUDA 12.8 PyTorch (no admin rights or Conda needed), then launches
REM scripts\train_v4_2_from_scratch.py automatically (forwarding any extra CLI arguments).
REM
REM Usage (double-click or run from inside the HSVC repo):
REM   scripts\train_v4_2_from_scratch.bat
REM   scripts\train_v4_2_from_scratch.bat --work-dir D:\hsvc_v4_2
REM   set HF_TOKEN=hf_... && scripts\train_v4_2_from_scratch.bat --hf-upload-repo IAHispano/HSVC-Base-48k_v4.2_21M

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "REPO_ROOT=%%~fI"
cd /d "%REPO_ROOT%" || goto :error

if defined HSVC_VENV (
    set "VENV_DIR=%HSVC_VENV%"
) else (
    set "VENV_DIR=%REPO_ROOT%\.venv"
)
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"

set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
if not defined UV_HTTP_TIMEOUT set "UV_HTTP_TIMEOUT=300"
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"

echo ========================================================================
echo  HSVC-Base-48k v4.2 (48000_v4_2_spin) - Windows One-Click Setup ^& Trainer
echo ========================================================================
echo.

REM 1. Verify NVIDIA GPU driver is installed
where nvidia-smi >nul 2>&1
if errorlevel 1 (
    if not exist "%ProgramFiles%\NVIDIA Corporation\NVSMI\nvidia-smi.exe" (
        echo [ERROR] nvidia-smi not found. Please install NVIDIA GPU drivers before training.
        goto :error
    )
)

REM 2. Find or automatically install uv (standalone binary, auto-manages Python 3.12)
set "UV_EXE="
where uv >nul 2>&1
if not errorlevel 1 (
    set "UV_EXE=uv"
) else if exist "%USERPROFILE%\.local\bin\uv.exe" (
    set "UV_EXE=%USERPROFILE%\.local\bin\uv.exe"
) else if exist "%USERPROFILE%\.cargo\bin\uv.exe" (
    set "UV_EXE=%USERPROFILE%\.cargo\bin\uv.exe"
)

if not defined UV_EXE (
    echo [Setup] Installing uv package manager...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    if errorlevel 1 (
        echo [ERROR] Failed to install uv via PowerShell. Check your internet connection.
        goto :error
    )
    if exist "%USERPROFILE%\.local\bin\uv.exe" (
        set "UV_EXE=%USERPROFILE%\.local\bin\uv.exe"
    ) else if exist "%USERPROFILE%\.cargo\bin\uv.exe" (
        set "UV_EXE=%USERPROFILE%\.cargo\bin\uv.exe"
    ) else (
        set "UV_EXE=uv"
    )
    echo [Setup] uv installed successfully.
    echo.
)

REM 3. Check whether .venv already has CUDA PyTorch + HSVC + feature cache deps
call :check_env
if not errorlevel 1 (
    echo [Setup] Existing CUDA environment ready at "%VENV_DIR%"
    echo.
    goto :launch
)

if not exist "%VENV_PY%" (
    echo [Setup] Creating Python 3.12 virtual environment at "%VENV_DIR%"...
    "%UV_EXE%" venv "%VENV_DIR%" --python 3.12
    if errorlevel 1 (
        echo [ERROR] Failed to create Python 3.12 virtual environment.
        goto :error
    )
    echo.
)

echo [Setup] Installing CUDA 12.8 PyTorch + torchaudio...
"%UV_EXE%" pip install --python "%VENV_PY%" "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (
    echo [ERROR] Failed to install CUDA PyTorch.
    goto :error
)
echo.

echo [Setup] Installing HSVC training dependencies...
"%UV_EXE%" pip install --python "%VENV_PY%" -e ".[train]" "huggingface_hub>=0.25.0" "zstandard>=0.22.0" "einops>=0.7.0"
if errorlevel 1 (
    echo [ERROR] Failed to install HSVC training dependencies.
    goto :error
)
echo.

call :check_env
if errorlevel 1 (
    echo [ERROR] Environment setup finished, but CUDA PyTorch / HSVC verification failed.
    echo         Make sure your NVIDIA driver supports CUDA 12.8 ^(Game Ready / Studio driver ^>= 570^).
    goto :error
)
echo [Setup] Environment installed and verified at "%VENV_DIR%"!
echo.

:launch
echo [Launch] Starting HSVC-Base-48k v4.2 from-scratch training...
echo          ^(Press Ctrl+C anytime to stop safely; re-run this script to auto-resume.^)
echo.
"%VENV_PY%" -u "%REPO_ROOT%\scripts\train_v4_2_from_scratch.py" --no-auto-install %*
set "TRAIN_RC=%ERRORLEVEL%"
if not "%TRAIN_RC%"=="0" (
    echo.
    echo [ERROR] Training exited with code %TRAIN_RC%.
    goto :error_rc
)

echo.
echo [Done] HSVC-Base-48k v4.2 training finished successfully!
call :maybe_pause
exit /b 0

:check_env
if not exist "%VENV_PY%" exit /b 1
"%VENV_PY%" -c "import torch, torchaudio, soundfile, soxr, scipy, transformers, einops, zstandard, huggingface_hub, tensorboard, hsvc; assert torch.cuda.is_available(), 'CUDA unavailable'" >nul 2>&1
exit /b %ERRORLEVEL%

:maybe_pause
if defined HSVC_NO_PAUSE exit /b 0
echo "%cmdcmdline:"=%" | find /i "%~nx0" >nul
if not errorlevel 1 pause
exit /b 0

:error
set "TRAIN_RC=1"
:error_rc
echo.
echo An error occurred. See the output above for details.
if not defined HSVC_NO_PAUSE pause
exit /b %TRAIN_RC%
