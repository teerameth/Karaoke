#!/usr/bin/env bash
set -e

echo "=========================================================="
echo "  🎤 AI Karaoke Web App & Player macOS Setup"
echo "  Hardware Target: Apple Silicon (CoreML / MPS Accelerated)"
echo "=========================================================="

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 1. Architecture Check (Apple Silicon arm64)
ARCH="$(uname -m)"
OS="$(uname -s)"
if [ "$OS" != "Darwin" ] || [ "$ARCH" != "arm64" ]; then
    echo "[!] Error: macOS setup requires Apple Silicon (arm64) on Darwin. Detected: $OS $ARCH" >&2
    exit 1
fi
echo "[+] Detected Apple Silicon ($ARCH) on macOS."

# 2. Check Prerequisites (uv, ffmpeg, mpv, node)
echo "[+] Checking required tools (uv, ffmpeg, mpv, node)..."
MISSING_TOOLS=""

if ! command -v uv &> /dev/null; then
    MISSING_TOOLS="$MISSING_TOOLS uv"
fi

if ! command -v ffmpeg &> /dev/null; then
    MISSING_TOOLS="$MISSING_TOOLS ffmpeg"
fi

if ! command -v mpv &> /dev/null && [ ! -f "$SCRIPT_DIR/bin/mpv" ]; then
    MISSING_TOOLS="$MISSING_TOOLS mpv"
fi

if ! command -v node &> /dev/null; then
    MISSING_TOOLS="$MISSING_TOOLS node"
fi

if [ -n "$MISSING_TOOLS" ]; then
    echo "[!] Error: Missing required tool(s):$MISSING_TOOLS" >&2
    echo "    Please install them via Homebrew: brew install$MISSING_TOOLS" >&2
    exit 1
else
    echo "[+] All required multimedia and runtime tools verified."
fi

# 3. Create Storage & Models Directories
echo "[+] Initializing storage directories..."
mkdir -p storage/downloads storage/separated storage/remuxed storage/pitch storage/models static/qr bin

# 4. Set up Python 3.12 Virtual Environment with uv
VENV_DIR="venv"
echo "[+] Creating/updating Python 3.12 virtual environment in ./$VENV_DIR using uv..."
uv venv --allow-existing --python 3.12 "$VENV_DIR"

echo "[+] Installing macOS Python dependencies from requirements-macos.txt..."
uv pip install --python "$VENV_DIR/bin/python" -r requirements-macos.txt

# 5. Verify CoreML Provider Availability in ONNX Runtime
echo "[+] Verifying CoreML Execution Provider in ONNX Runtime..."
"$VENV_DIR/bin/python" -c "
import onnxruntime as ort
providers = ort.get_available_providers()
print(f'[+] Detected ONNX Runtime execution providers: {providers}')
if 'CoreMLExecutionProvider' not in providers:
    raise SystemExit('[!] Error: CoreMLExecutionProvider is not available in onnxruntime!')
print('[+] CoreMLExecutionProvider verified successfully.')
"

# 6. Check audio-separator environment info
echo "[+] Checking audio-separator environment info..."
"$VENV_DIR/bin/audio-separator" --env_info

# 7. Pre-cache / Pre-download Default AI Separation Model
echo "[+] Pre-caching AI Separation Model (UVR_MDXNET_KARA_2.onnx) for instant startup..."
"$VENV_DIR/bin/python" -c "
import os
from audio_separator.separator import Separator
models_dir = os.path.abspath('storage/models')
sep = Separator(model_file_dir=models_dir, output_format='WAV')
try:
    sep.load_model('UVR_MDXNET_KARA_2.onnx')
    print('[+] Model UVR_MDXNET_KARA_2.onnx successfully cached!')
except Exception as e:
    print('[!] Model caching note:', e)
os._exit(0)
"

# 8. Verify Application Import
echo "[+] Verifying application modules import cleanly..."
"$VENV_DIR/bin/python" -c "
import config
import devices
import library
import pitch
import scoring
import worker
print('[+] Core application modules imported cleanly.')
"

echo "=========================================================="
echo "  ✨ macOS Setup Completed Successfully!"
echo "=========================================================="
echo "  To launch the AI Karaoke Web App & Player:"
echo "    ./venv/bin/python main.py"
echo ""
echo "  Mobile Remote UI   : http://localhost:8000/"
echo "  TV Splash Display  : http://localhost:8000/tv"
echo "=========================================================="
