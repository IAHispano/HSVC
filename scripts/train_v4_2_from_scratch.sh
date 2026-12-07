#!/usr/bin/env bash
# One-click environment installer + from-scratch trainer for HSVC-Base-48k v4.2 (48000_v4_spec).
# Uses the same uv + Python 3.12 + CUDA 12.8 PyTorch workflow as Applio, then launches
# scripts/train_v4_2_from_scratch.py automatically (forwarding any extra CLI arguments).
#
# Usage (from inside the HSVC repo):
#   bash scripts/train_v4_2_from_scratch.sh
#   bash scripts/train_v4_2_from_scratch.sh --work-dir /mnt/ssd/hsvc_v4_2
#   HF_TOKEN=hf_... bash scripts/train_v4_2_from_scratch.sh --hf-upload-repo IAHispano/hsvc-v4-2-checkpoints
set -euo pipefail

GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m'

log() { echo -e "${GREEN}[$(date '+%H:%M:%S')] $*${NC}"; }
err() { echo -e "${RED}[$(date '+%H:%M:%S')] ERROR: $*${NC}" >&2; }

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

VENV_DIR="${HSVC_VENV:-$REPO_ROOT/.venv}"
VENV_PY="$VENV_DIR/bin/python"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

if [[ "$(uname -s)" != "Linux" ]]; then
    err "This bash installer is for Linux. On Windows, install CUDA PyTorch and run: python scripts/train_v4_2_from_scratch.py"
    exit 1
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
    err "nvidia-smi not found. Please install NVIDIA GPU drivers before training."
    exit 1
fi

# 1. Install uv automatically (same workflow as Applio's run-install.sh)
if ! command -v uv >/dev/null 2>&1; then
    log "Installing uv package manager..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

# 2. Check if the virtual environment is already ready with CUDA PyTorch + HSVC + feature cache deps
env_ready() {
    [[ -x "$VENV_PY" ]] && "$VENV_PY" -c "
import torch, torchaudio, soundfile, soxr, scipy, transformers, einops, zstandard, huggingface_hub, tensorboard, hsvc
assert torch.cuda.is_available(), 'CUDA unavailable'
" >/dev/null 2>&1
}

if env_ready; then
    log "Existing CUDA environment ready at $VENV_DIR"
else
    if [[ ! -x "$VENV_PY" ]]; then
        log "Creating Python 3.12 virtual environment at $VENV_DIR..."
        uv venv "$VENV_DIR" --python 3.12
    fi

    log "Installing CUDA 12.8 PyTorch + HSVC training dependencies..."
    uv pip install --python "$VENV_PY" \
        "torch==2.11.0" "torchaudio==2.11.0" \
        --index-url https://download.pytorch.org/whl/cu128

    uv pip install --python "$VENV_PY" \
        -e "$REPO_ROOT[train]" \
        "huggingface_hub>=0.25.0" \
        "zstandard>=0.22.0" \
        "einops>=0.7.0"

    if ! env_ready; then
        err "Environment setup finished, but CUDA PyTorch / HSVC verification failed."
        exit 1
    fi
    log "Environment successfully installed and verified at $VENV_DIR!"
fi

# 3. Launch HSVC-v4.2 from-scratch training (auto-downloads corpus + features & auto-resumes)
log "Starting HSVC-Base-48k v4.2 from-scratch training..."
exec "$VENV_PY" -u "$REPO_ROOT/scripts/train_v4_2_from_scratch.py" --no-auto-install "$@"
