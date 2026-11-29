#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

# If LOBSTER_WATCH_VENV_DIR is set, create the venv externally and symlink ./venv to it.
# Otherwise, reuse an existing ./venv symlink/dir or create ./venv in the project root.
if [ -n "${LOBSTER_WATCH_VENV_DIR:-}" ]; then
    echo "Setting up external virtualenv at ${LOBSTER_WATCH_VENV_DIR}..."
    mkdir -p "$(dirname "$LOBSTER_WATCH_VENV_DIR")"
    if [ ! -d "$LOBSTER_WATCH_VENV_DIR" ]; then
        python3 -m venv "$LOBSTER_WATCH_VENV_DIR"
    fi
    ln -sfn "$LOBSTER_WATCH_VENV_DIR" venv
    echo "Linked ./venv -> ${LOBSTER_WATCH_VENV_DIR}"
elif [ -L "venv" ]; then
    VENV_TARGET="$(readlink -f venv)"
    echo "Using existing symlinked virtualenv ./venv -> ${VENV_TARGET}"
    if [ ! -d "$VENV_TARGET" ]; then
        mkdir -p "$(dirname "$VENV_TARGET")"
        python3 -m venv "$VENV_TARGET"
    fi
else
    echo "Setting up local virtualenv at ./venv..."
    if [ ! -d "venv" ]; then
        python3 -m venv venv
    fi
fi

# shellcheck disable=SC1091
source "venv/bin/activate"

pip install --upgrade pip wheel setuptools

# Install CUDA 12.8 PyTorch wheels first (supports NVIDIA Blackwell RTX 5070 + Python 3.13)
echo "Installing PyTorch (cu128)..."
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128

echo "Installing project dependencies..."
pip install -r requirements.txt

echo "Setup complete. Virtualenv ready at ./venv"
