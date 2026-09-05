#!/usr/bin/env bash
set -e

echo "=========================================================="
echo "  🎤 AI Karaoke Web App & Player Environment Setup"
echo "  Hardware Target: NVIDIA RTX 4060 GPU (CUDA Accelerated)"
echo "=========================================================="

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 1. System Dependencies Check (ffmpeg, mpv)
echo "[+] Checking system dependencies (ffmpeg, mpv)..."
MISSING_PKGS=""

if ! command -v ffmpeg &> /dev/null; then
    MISSING_PKGS="$MISSING_PKGS ffmpeg"
fi

if ! command -v mpv &> /dev/null && [ ! -f "$SCRIPT_DIR/bin/mpv" ]; then
    MISSING_PKGS="$MISSING_PKGS mpv"
fi

if [ -n "$MISSING_PKGS" ]; then
    echo "[!] Missing package(s):$MISSING_PKGS"
    if sudo -n true 2>/dev/null; then
        echo "[+] Installing missing system packages via apt..."
        sudo apt-get update -y && sudo apt-get install -y $MISSING_PKGS
    else
        echo "[!] Sudo password may be required. Attempting installation..."
        sudo apt-get update -y && sudo apt-get install -y $MISSING_PKGS || {
            echo "[!] Note: If sudo is unavailable, local mpv binary in ./bin/mpv will be used."
        }
    fi
else
    echo "[+] Required multimedia tools (ffmpeg, mpv) verified."
fi

# Ensure local bin wrapper is executable if present
if [ -f "$SCRIPT_DIR/bin/mpv" ]; then
    chmod +x "$SCRIPT_DIR/bin/mpv"
fi

# 2. Check NVIDIA / CUDA
echo "[+] Checking NVIDIA GPU & CUDA capability..."
if command -v nvidia-smi &> /dev/null; then
    echo "[+] NVIDIA GPU Detected:"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
else
    echo "[!] WARNING: nvidia-smi not found. AI separation will fall back to CPU."
fi

# 3. Create Storage & Models Directories
echo "[+] Initializing storage directories..."
mkdir -p storage/downloads storage/separated storage/remuxed storage/pitch storage/models static/qr bin

# 4. Set up Python Virtual Environment
VENV_DIR="venv"
if [ ! -d "$VENV_DIR" ]; then
    echo "[+] Creating Python virtual environment in ./$VENV_DIR..."
    python3 -m venv "$VENV_DIR"
fi

echo "[+] Activating virtual environment..."
source "$VENV_DIR/bin/activate"

echo "[+] Upgrading pip and core build tools..."
pip install --upgrade pip setuptools wheel

echo "[+] Installing Python dependencies from requirements.txt..."
pip install -r requirements.txt

# 5. Pre-warm / Pre-download AI Separation Model
echo "[+] Pre-caching AI Separation Model (UVR_MDXNET_KARA_2.onnx) for instant startup..."
python3 -c "
import os
from audio_separator.separator import Separator
models_dir = os.path.abspath('storage/models')
sep = Separator(model_file_dir=models_dir, output_format='WAV')
try:
    sep.load_model('UVR_MDXNET_KARA_2.onnx')
    print('[+] Model UVR_MDXNET_KARA_2.onnx successfully cached!')
except Exception as e:
    print('[!] Model caching note:', e)
" || true

echo "=========================================================="
echo "  ✨ Setup Completed Successfully!"
echo "=========================================================="
echo "  To launch the AI Karaoke Web App & Player:"
echo "    source venv/bin/activate"
echo "    python main.py"
echo ""
echo "  Mobile Remote UI   : http://localhost:8000/"
echo "  TV Splash Display  : http://localhost:8000/tv"
echo "=========================================================="
