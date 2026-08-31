# 🎤 AI-Powered Local Karaoke Web App & Player

[![Platform: Ubuntu Linux](https://img.shields.io/badge/Platform-Ubuntu%2022.04%20%7C%2024.04-orange.svg)](https://ubuntu.com/)
[![CUDA: 12.x / 13.x](https://img.shields.io/badge/CUDA-RTX%204060%20GPU-76B900.svg)](https://developer.nvidia.com/cuda-zone)
[![AI Engine: UVR MDX-Net](https://img.shields.io/badge/AI%20Model-UVR__MDXNET__KARA__2-blue.svg)](https://github.com/TRvlvr/application_audio_separator)
[![Player: MPV IPC](https://img.shields.io/badge/Player-MPV%20Dual--Track-purple.svg)](https://mpv.io/)
[![Interface: Cyber--Dark KTV](https://img.shields.io/badge/UI-Cyber--Dark%20KTV-cyan.svg)](https://fastapi.tiangolo.com/)

A full-stack, AI-powered local Karaoke Web App and Player designed for Ubuntu Linux with NVIDIA RTX GPU acceleration. Guests can connect to the local Wi-Fi, scan the QR code on the TV screen, search YouTube, and queue songs from their phones. The background worker isolates the vocals using CUDA AI, remuxes the audio into dual-track streams, and plays the video on the TV screen with **instant, zero-latency vocal guide switching**.

---

## ✨ Features

- ⚡ **CUDA AI Vocal Separation:** Background worker leverages `audio-separator` with ONNX Runtime GPU / CUDA on NVIDIA RTX GPUs (e.g. RTX 4060) to isolate vocals in ~15–20 seconds per song using the `UVR_MDXNET_KARA_2` model.
- 🎚️ **Instant Zero-Latency Vocal Guide Toggle:** Muxes songs into dual-track MKVs (Track 1: Guide Vocals, Track 2: Instrumental). Users can toggle the vocal guide ON/OFF on their phones with **zero playback interruption or buffering** via MPV IPC.
- 🔤 **Automated Karaoke Subtitles & AI Transcription:** Downloads synchronized YouTube closed captions/subtitles or automatically transcribes vocals with **`faster-whisper` on CUDA GPU** when captions are unavailable. Subtitles are muxed directly into the MKV container.
- 💬 **Live CC Subtitle Toggle:** Switch subtitles ON/OFF instantly from the Mobile Remote deck or view the live CC status on the TV HUD. Subtitles are styled with bold yellow karaoke text with black border.
- 🎬 **Official MV Prioritization & Search Badges:** Search automatically prioritizes official music videos and karaoke versions with colorful badges (`OFFICIAL MV`, `KARAOKE MV`, `LYRIC VIDEO`, `OFFICIAL AUDIO`).
- 🖼️ **Still Image Fallback for Audio Tracks:** If an official video stream is not available, the system automatically loops the high-resolution song cover thumbnail into a crisp 1080p video container.
- 📱 **Multi-Client Mobile Remote UI:** Responsive, Cyber-Dark glassmorphic web interface accessible on any phone or laptop on the local Wi-Fi network. Includes search, live progress indicators, singer tags, seek scrubber, volume control, and song reordering.
- 📺 **Dedicated TV / Splash Display:** Visual display mode for the living room TV (`/tv`) with audio visualizers, dynamic starfield particles, Now-Playing HUD, and on-screen QR code for guests to connect.
- 🎬 **MPV Hardware-Accelerated Output:** Native HDMI video playback with automatic full-screen support and IPC socket control (`/tmp/mpv-karaoke.ipc`).
- 🔄 **Queue Management & Sing Next:** Priority "Sing Next" bump, instant "Play Now" on ready songs, retry failed downloads, track skipping, and queue persistence across server restarts.

---

## 🏗️ System Architecture

```
                                  +-----------------------------+
                                  |   Living Room TV / HDMI     |
                                  |  (MPV Fullscreen Player)    |
                                  +--------------^--------------+
                                                 | (IPC / Unix Socket)
+------------------------+        +--------------+--------------+
|   Guest Mobile Phones  | <----> |        FastAPI Server       |
| (Mobile Remote Web UI) | (WSS)  |  (REST + WebSockets Engine) |
+------------------------+        +--------------+--------------+
                                                 |
                                  +--------------v--------------+
                                  |  Background Karaoke Worker  |
                                  |  - yt-dlp + Node.js Engine  |
                                  |  - CUDA AI Vocal Separator  |
                                  |  - FFmpeg Dual-Track Muxer  |
                                  +-----------------------------+
```

---

## 📋 Requirements & Prerequisites

### Hardware
- **Operating System:** Ubuntu 22.04 / 24.04 LTS
- **GPU:** NVIDIA GPU with CUDA support (e.g. GeForce RTX 4060 / 3060 / 4070 / etc.)
- **Display:** Primary HDMI / external display for MPV video playback

### System Packages
- **Python:** 3.10, 3.11, or 3.12
- **FFmpeg:** 5.x or 6.x (`sudo apt install ffmpeg`)
- **MPV:** Media Player (`sudo apt install mpv socat`)
- **Node.js:** Node 18+ or NVM (`node` is required by `yt-dlp` for YouTube signature deciphering)
- **NVIDIA Drivers & CUDA:** Recommended driver 535+ / CUDA 12.x or 13.x

---

## 🚀 Quick Start Guide

### 1. Clone & Run Automated Setup
Run the automated installation script to set up the Python virtual environment, install PyTorch with CUDA, install `audio-separator` with ONNX Runtime GPU acceleration, and preload the AI model:

```bash
cd /home/teera/Documents/Github/Karaoke
chmod +x setup.sh
./setup.sh
```

### 2. Manual Installation (Alternative)
If you prefer setting up manually:

```bash
# 1. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Install PyTorch with CUDA support
pip install --upgrade pip
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# 3. Install core dependencies & ONNX Runtime GPU
pip install -r requirements.txt
pip install onnxruntime-gpu --extra-index-url https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/pypi/simple/

# 4. Pre-download the AI Karaoke Separation Model
python -c "
from audio_separator.separator import Separator
s = Separator(model_file_dir='storage/models', output_dir='storage/separated')
s.load_model('UVR_MDXNET_KARA_2.onnx')
print('AI Model Cached Successfully!')
"
```

---

## 🎮 Running the Application

### Start the Karaoke Server
Activate the virtual environment and start `main.py`:

```bash
cd /home/teera/Documents/Github/Karaoke
./venv/bin/python main.py
```

The console will display the server network addresses:
```
=======================================================
   🎤 AI Karaoke Web App & Player (RTX 4060 CUDA)
   📱 Mobile Remote UI : http://192.168.0.17:8000/
   📺 TV Splash Display : http://192.168.0.17:8000/tv
=======================================================
```

---

## 📱 How to Use the Karaoke System

### 1. TV Display Setup
- Open a web browser on the primary display/TV and navigate to:
  ```
  http://localhost:8000/tv
  ```
- Press **F11** to make the TV display fullscreen.
- The TV screen displays an interactive Cyber-KTV backdrop with an on-screen QR code and Now-Playing HUD.
- When songs play, MPV opens directly on top in fullscreen with synchronized audio & video.

### 2. Connecting from Mobile Phones
- Ensure your phone is connected to the **same Wi-Fi network**.
- Scan the QR code displayed on the TV or on another guest's phone, or open `http://<HOST_LOCAL_IP>:8000/` in your mobile browser.
- Set your **Singer Nickname** at the top (e.g. `Singer #42` or `Alex`).

### 3. Adding & Queuing Songs
- **Search YouTube:** Type song name or artist into the search bar (with live auto-complete). Tap **"Queue"** on any song.
- **Direct YouTube URL:** Switch to the **"Direct URL"** tab and paste any YouTube link.
- **Local File Upload:** Switch to the **"Upload File"** tab to upload MP3, WAV, FLAC, MP4, or MKV files directly from your phone.

### 4. Background AI Processing
- As soon as a song is queued, the background worker downloads the video, runs AI vocal separation on the RTX 4060 GPU with CUDA, and remuxes it into a dual-track container.
- Real-time progress bars (`DOWNLOADING 10%` $\rightarrow$ `SEPARATING 40%` $\rightarrow$ `REMUXING 85%` $\rightarrow$ `READY 100%`) appear live on all connected devices.

### 5. Playback & In-Song Controls
- **Auto-Play:** If the player is idle, songs start playing automatically as soon as they reach `READY` status.
- **Play Specific Song:** Tap the green **<i class="fa-solid fa-play"></i> Play Now** button on any ready song card in the queue.
- **Hero Vocal Guide Switch:** Toggle between **Full Vocals (Track 1)** and **Pure Instrumental (Track 2)** seamlessly without audio dropouts.
- **Sing Next:** Tap the **<i class="fa-solid fa-arrow-up"></i>** arrow to bump your song to the front of the line.
- **Scrubber & Volume:** Drag the seek bar to jump to specific points in the song or adjust master volume.
- **Skip Track:** Tap **<i class="fa-solid fa-forward-step"></i> Skip** to immediately transition to the next ready song.

---

## 📁 Project Directory Structure

```
Karaoke/
├── main.py                 # FastAPI application, WebSocket hub & MPV IPC controller
├── worker.py               # Background AI pipeline (yt-dlp, Separator, FFmpeg remux)
├── setup.sh                # Automated setup script with GPU / CUDA dependencies
├── requirements.txt        # Python dependency manifest
├── bin/
│   └── mpv                 # MPV execution wrapper script
├── static/
│   ├── css/
│   │   └── style.css       # Responsive Cyber-Dark KTV design tokens & animations
│   ├── js/                 # Client scripts
│   └── qr/                 # Dynamically generated Wi-Fi connection QR codes
├── templates/
│   ├── index.html          # Mobile Remote Web UI (Search, Queue, Live Remote)
│   └── tv.html             # TV Screen Display (Audio visualizer & QR Splash)
└── storage/
    ├── downloads/          # Raw downloaded video & audio streams
    ├── separated/          # Isolated vocal and instrumental stems
    ├── remuxed/            # Dual-track MKV karaoke video files
    ├── models/             # Downloaded ONNX AI vocal separation models
    └── queue.json          # Persistent song queue state
```

---

## ⚙️ Configuration & Customization

### Audio Separation Models
By default, the worker uses `UVR_MDXNET_KARA_2.onnx` for high-fidelity vocal isolation. You can configure alternative models supported by `audio-separator` in [worker.py](file:///home/teera/Documents/Github/Karaoke/worker.py):
- `UVR_MDXNET_KARA_2.onnx` *(Default - ultra-fast & optimized for karaoke)*
- `UVR-MDX-NET-Inst_HQ_3.onnx` *(High-fidelity instrumental isolation)*
- `Kim_Vocal_2.onnx` *(Optimized for complex vocal harmonies)*

### MPV Output Settings
To change MPV video output display, edit the initialization flags in [main.py](file:///home/teera/Documents/Github/Karaoke/main.py):
```python
cmd = [
    mpv_bin,
    "--idle=yes",
    "--fs",                        # Fullscreen mode
    f"--input-ipc-server={IPC_SOCKET}",
    "--hwdec=auto",                # GPU hardware acceleration
    "--vo=gpu",
]
```

---

## 🛠️ Troubleshooting & FAQ

### 1. YouTube returns "Precondition check failed" or HTTP 400
- Ensure Node.js is installed (`node -v`). The app automatically discovers Node.js in `PATH` or `~/.nvm/versions/node/` and passes `--js-runtimes` to `yt-dlp` to decipher YouTube's signature tokens.
- Ensure the app is running using `./venv/bin/python main.py` so it utilizes the updated virtual environment `yt-dlp` rather than an outdated system binary.

### 2. CUDA is not detected for AI Separation
- Verify your NVIDIA driver and CUDA installation:
  ```bash
  nvidia-smi
  ./venv/bin/python -c "import torch; print('CUDA Available:', torch.cuda.is_available())"
  ```
- Ensure `onnxruntime-gpu` is installed:
  ```bash
  ./venv/bin/python -c "import onnxruntime as ort; print(ort.get_available_providers())"
  # Expected output: ['CUDAExecutionProvider', 'CPUExecutionProvider']
  ```

### 3. MPV player doesn't show video or audio
- Check if MPV is running: `pgrep -a mpv`
- Test the IPC socket: `echo '{ "command": ["get_property", "pause"] }' | socat - /tmp/mpv-karaoke.ipc`

---

## 📜 License
MIT License. Free for personal and party use! 🎶
