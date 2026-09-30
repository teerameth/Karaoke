# 🎤 AI-Powered Local Karaoke Web App & Player

[![Platform: macOS & Ubuntu Linux](https://img.shields.io/badge/Platform-macOS%20%7C%20Ubuntu%20Linux-orange.svg)](https://github.com)
[![Hardware Acceleration: Apple Silicon & NVIDIA CUDA](https://img.shields.io/badge/Acceleration-CoreML%20%2F%20MPS%20%7C%20CUDA-76B900.svg)](https://developer.apple.com/machine-learning/core-ml/)
[![AI Engine: UVR MDX-Net](https://img.shields.io/badge/AI%20Model-UVR__MDXNET__KARA__2-blue.svg)](https://github.com/TRvlvr/application_audio_separator)
[![Player: MPV IPC](https://img.shields.io/badge/Player-MPV%20Dual--Track-purple.svg)](https://mpv.io/)
[![Interface: Cyber--Dark KTV](https://img.shields.io/badge/UI-Cyber--Dark%20KTV-cyan.svg)](https://fastapi.tiangolo.com/)

A full-stack, AI-powered local Karaoke Web App and Player designed for Apple Silicon macOS (with CoreML / VideoToolbox acceleration) and Ubuntu Linux (with NVIDIA RTX CUDA acceleration). Guests can connect to the local Wi-Fi, scan the QR code on the TV screen, search YouTube, and queue songs from their phones. The background worker isolates the vocals using hardware-accelerated AI, remuxes the audio into dual-track streams, and plays the video on the TV screen with **instant, zero-latency vocal guide switching**.

---

## 🚀 Run It

```bash
# On Linux:
./setup.sh

# On macOS (Apple Silicon):
brew install ffmpeg mpv node uv
./setup-macos.sh

# Launch:
./venv/bin/python main.py
```

> First time on this machine? Run `./setup-macos.sh` on macOS or `./setup.sh` on Linux — see [Quick Start Guide](#-quick-start-guide).
> Always launch with `./venv/bin/python`, **not** system `python`: the virtualenv holds the
> hardware-accelerated separator (CoreML on Apple Silicon, CUDA on Linux) and an up-to-date `yt-dlp`.

Then open the two entry points in a browser:

| | Entry point | Open this | What it is |
|---|---|---|---|
| 📺 | **TV Display** | **http://localhost:8000/tv** | Open on the screen wired to the TV and press **F11** for fullscreen. Shows the join QR code, Now-Playing HUD, and the live pitch ribbon. |
| 📱 | **Mobile Remote** | **http://localhost:8000/** | Search • Queue • Library • Add • Audio. This is the control surface for everyone. |

**Guests join from their phones** over the same Wi-Fi using the host's LAN address — either
scan the QR code on the TV, or type the URL the server prints at startup:

```
=======================================================
   🎤 AI Karaoke Web App & Player
   ⚡ Acceleration      : Apple Silicon (CoreML)
   📱 Mobile Remote UI : http://192.168.0.12:8000/
   📺 TV Splash Display : http://192.168.0.12:8000/tv
=======================================================
```

Look the address up any time with `hostname -I | awk '{print $1}'`. The server listens on
`0.0.0.0:8000`, so if phones cannot reach it, open the port with `sudo ufw allow 8000/tcp`.

Stop the server with **Ctrl+C**. Playing a song also opens a fullscreen MPV window on the
primary display — that is the actual video output; the `/tv` page is the backdrop behind it.

---

## ✨ Features

- ⚡ **Hardware-Accelerated AI Vocal Separation:** Background worker leverages `audio-separator` with Apple Silicon CoreML (macOS arm64) or ONNX Runtime GPU / CUDA on NVIDIA RTX GPUs (Linux) to isolate vocals in ~10–20 seconds per song using the `UVR_MDXNET_KARA_2` model.
- 🎚️ **Instant Zero-Latency Vocal Guide Toggle:** Muxes songs into dual-track MKVs (Track 1: Guide Vocals, Track 2: Instrumental). Users can toggle the vocal guide ON/OFF on their phones with **zero playback interruption or buffering** via MPV IPC.
- 🔤 **Language-Aware Karaoke Subtitles:** Downloads synchronized YouTube closed captions and picks the track matching the song's own language (Thai captions for Thai songs, etc.), then muxes it straight into the MKV container. AI vocal transcription is intentionally disabled — only authentic captions are used.
- 💬 **Live CC Subtitle Toggle:** Switch subtitles ON/OFF instantly from the Mobile Remote deck or view the live CC status on the TV HUD. Subtitles are styled with bold yellow karaoke text with black border.
- 🎬 **Official MV Prioritization & Search Badges:** Search automatically prioritizes official music videos and karaoke versions with colorful badges (`OFFICIAL MV`, `KARAOKE MV`, `LYRIC VIDEO`, `OFFICIAL AUDIO`).
- 🖼️ **Still Image Fallback for Audio Tracks:** If an official video stream is not available, the system automatically loops the high-resolution song cover thumbnail into a crisp 1080p video container using hardware video encoding (`h264_videotoolbox` on macOS, `libx264` fallback).
- 📱 **Multi-Client Mobile Remote UI:** Responsive, Cyber-Dark glassmorphic web interface accessible on any phone or laptop on the local Wi-Fi network. Includes search, live progress indicators, singer tags, seek scrubber, volume control, and song reordering.
- 📺 **Dedicated TV / Splash Display:** Visual display mode for the living room TV (`/tv`) with audio visualizers, dynamic starfield particles, Now-Playing HUD, and on-screen QR code for guests to connect.
- 🎬 **MPV Hardware-Accelerated Output:** Native HDMI/display video playback with hardware decoding (`--hwdec=auto` via VideoToolbox on macOS, NVDEC/VAAPI on Linux), automatic full-screen support, and IPC socket control (`/tmp/mpv-karaoke.ipc`).
- 🔄 **Queue Management & Sing Next:** Priority "Sing Next" bump, instant "Play Now" on ready songs, retry failed downloads, track skipping, and queue persistence across server restarts.
- ⚡ **Persistent Song Cache:** Every processed song is stored under a stable content key (YouTube video id or file hash). Re-queueing a song that has been sung before skips downloading, AI separation, remuxing and analysis entirely — it is playable **instantly**. Interrupted jobs also resume per stage instead of starting over.
- 🗂️ **Library & Cache Manager:** Browse everything on disk from your phone with per-song size, subtitle/scoring availability, play counts and high scores. Delete individual songs, or purge unindexed leftovers from earlier sessions in one tap.
- 🎯 **Real-Time Vocal Scoring (out of 1,000,000):** The singer's microphone is pitch-tracked live and matched against the note track extracted from the song's AI-isolated vocal stem. Live judgements (`PERFECT` / `GREAT` / `GOOD` / `OK` / `MISS`), combos, letter grade and a final scorecard — with a scrolling pitch ribbon on the TV showing the melody against your voice.
- 🔊 **Native Audio Device Selection:** Pick the speaker/HDMI output and the microphone input directly in the web UI, with a live input-level meter. Output switching applies mid-song without interrupting playback.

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
                                  |  - Hardware AI Separator    |
                                  |  - FFmpeg Dual-Track Muxer  |
                                  |  - Reference Pitch Analyser |
                                  +--------------+--------------+
                                                 |
                        +------------------------+------------------------+
                        |                                                 |
            +-----------v-----------+                     +---------------v---------------+
            |   Song Cache/Library  |                     |   Live Scoring Engine         |
            | storage/library.json  |                     | ffmpeg mic capture -> YIN     |
            | keyed by video id or  |                     | vs. cached reference notes    |
            | file content hash     |                     | -> score out of 1,000,000     |
            +-----------------------+                     +-------------------------------+
```

### How caching works

Songs are stored by a **content key**, not by a random queue id:

| Source | Cache key |
|---|---|
| YouTube (any URL form: `watch?v=`, `youtu.be`, `shorts`, `embed`) | `yt_<video_id>` |
| Other direct URL | `url_<sha1 of URL>` |
| Uploaded file | `file_<hash of size + first 8 MB>` |

All artefacts for a song share that key (`yt_abc.mp4`, `yt_abc_vocals.wav`,
`yt_abc_karaoke.mkv`, `yt_abc_pitch.json`), so the pipeline can skip any stage whose
output already exists. A song sung last week starts in **milliseconds** instead of the
usual download + separation time.

### How scoring works

1. During processing, `pitch.py` runs a probabilistic YIN (pYIN) analysis over the
   **AI-isolated vocal stem** — not the full mix — producing a per-frame reference melody
   at 16 ms resolution plus discrete note events for the on-screen ribbon. Pitches far
   outside the lead vocalist's register are discarded as separator bleed.
2. During playback, `scoring.py` captures the selected microphone through ffmpeg and
   estimates the singer's pitch every 32 ms with an FFT-accelerated YIN detector
   (~0.3 ms per frame).
3. Each reference frame is worth `1,000,000 / (total sung frames)` points, awarded by how
   close the singer was in cents. Octave errors are ignored by default, so a bass can sing
   a soprano line. Scoring is anchored to MPV's real playback position and compensated for
   microphone delay.

> **Tip:** switch the audio mode to **KARAOKE** (or **LOWER**) while scoring. In **GUIDE**
> mode the original vocals play through the speakers and the microphone will hear and
> score *them* rather than you. The remote shows a warning when this happens.

---

## 📋 Requirements & Prerequisites

### Hardware
- **macOS:** Apple Silicon Mac (M1/M2/M3/M4/M5 series, `arm64`) with 16 GB+ unified memory.
  - Vocal Separation runs on the Neural Engine / GPU via **CoreML**.
  - Video decoding and encoding use **Apple VideoToolbox** hardware acceleration.
- **Linux:** Ubuntu 22.04 / 24.04 LTS with an NVIDIA GPU (e.g. GeForce RTX 3060 / 4060 / 4070 / etc.).
  - Vocal Separation runs on Tensor Cores via **NVIDIA CUDA**.
  - Video decoding uses **NVDEC / VAAPI**.
- **Display:** Primary HDMI / external TV display for MPV video playback.

### System Packages

#### macOS (via Homebrew):
```bash
brew install ffmpeg mpv node uv
```
- **FFmpeg:** Installed with `avfoundation` microphone capture and `h264_videotoolbox` acceleration.
- **MPV:** Media player with VideoToolbox hardware decoding support (`--hwdec=auto`).
- **Node.js:** Required by `yt-dlp` for YouTube signature deciphering.
- **uv:** Fast Python package and environment manager (selects Python 3.12).

#### Linux (Ubuntu):
```bash
sudo apt update && sudo apt install -y ffmpeg mpv socat nodejs npm
```
- **Python:** 3.10, 3.11, or 3.12
- **NVIDIA Drivers & CUDA:** Recommended driver 535+ / CUDA 12.x or 13.x

---

## 🚀 Quick Start Guide

### 1. Automated Setup

#### On macOS (Apple Silicon / CoreML):
```bash
brew install ffmpeg mpv node uv
chmod +x setup-macos.sh
./setup-macos.sh
```

#### On Linux (Ubuntu / NVIDIA RTX CUDA):
```bash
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

The launch command and both browser entry points are at the top of this file:
**[🚀 Run It](#-run-it)**.

### Changing the port

Set `KARAOKE_PORT` (and optionally `KARAOKE_HOST`) — no code edit needed:

```bash
KARAOKE_PORT=9000 ./venv/bin/python main.py
```

The startup banner, the join QR code and both entry-point URLs all derive from
`SERVER_PORT` in [main.py](main.py), so they follow automatically. The QR code is
regenerated from the host's live LAN address on every page load.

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
- **Search YouTube:** Type song name or artist into the **Search** tab. Tap **"Queue"** on any song. Results already in the cache are marked **⚡ CACHED** and start instantly.
- **Direct YouTube URL:** Open the **Add** tab and paste any YouTube link.
- **Local File Upload:** Also in the **Add** tab — upload MP3, WAV, FLAC, MP4, or MKV files directly from your phone.
- **Sing it again:** The **Library** tab re-queues any previously sung song with one tap, with no download or AI processing.

### 4. Background AI Processing
- As soon as a song is queued, the background worker downloads the video, runs hardware-accelerated AI vocal separation (CoreML on Apple Silicon, CUDA on Linux), and remuxes it into a dual-track container.
- Real-time progress bars (`DOWNLOADING 10%` $\rightarrow$ `SEPARATING 40%` $\rightarrow$ `REMUXING 85%` $\rightarrow$ `READY 100%`) appear live on all connected devices.

### 5. Playback & In-Song Controls
- **Auto-Play:** If the player is idle, songs start playing automatically as soon as they reach `READY` status.
- **Play Specific Song:** Tap the green **<i class="fa-solid fa-play"></i> Play Now** button on any ready song card in the queue.
- **Hero Vocal Guide Switch:** Toggle between **Full Vocals (Track 1)** and **Pure Instrumental (Track 2)** seamlessly without audio dropouts.
- **Sing Next:** Tap the **<i class="fa-solid fa-arrow-up"></i>** arrow to bump your song to the front of the line.
- **Scrubber & Volume:** Drag the seek bar to jump to specific points in the song or adjust master volume.
- **Skip Track:** Tap **<i class="fa-solid fa-forward-step"></i> Skip** to immediately transition to the next ready song.

### 6. Audio Devices (Audio tab)

Open the **Audio** tab on the remote to route sound natively — no `pavucontrol` needed:

- **Speaker / Output Device** — every device MPV can play to (HDMI, analog, Bluetooth,
  PipeWire sinks). Changing it applies instantly, even mid-song, and is remembered.
- **Microphone / Input Device** — the capture device used for scoring. Monitor sources
  are listed with a 🔁 icon so you can test scoring without a physical microphone.
- **Input Level** — tap *Start Test* and sing; the meter confirms the microphone is live
  before anyone starts a song.

### 7. Vocal Scoring

Once a microphone is selected, every song with a reference melody is scored live:

- The **remote** shows the running score, letter grade, judgement and how far off you are
  (`C#4 → D4 ▲ higher`).
- The **TV page** (`/tv`) draws a scrolling pitch ribbon: blue bars are the song's melody,
  the amber line is your voice. Keep the line inside the bars.
- The **score is also drawn over the video by MPV**, so it stays visible when MPV is
  fullscreen on the TV. Turn this off with *Show score on the TV*.
- At the end of the song a scorecard appears on both screens with accuracy, max combo and
  a grade from **S+** down to **E**. Personal bests are stored per song in the library.

Tuning options live in the same tab: **microphone delay** (raise it if scores lag behind
your singing) and **ignore octave errors** (on by default).

### 8. Managing the Cache (Library tab)

The **Library** tab lists every song already on disk with its size, whether it has
subtitles and scoring data, play count and high score:

- ⚡ — re-queue a cached song instantly (no download, no AI processing).
- 🗑 — delete that song and all of its files.
- **Purge** — remove "unindexed leftovers": files from earlier sessions that no library
  entry owns. The summary at the top shows total cache size and how much is reclaimable.

The currently playing song is protected from deletion.

---

## 📁 Project Directory Structure

```
Karaoke/
├── main.py                 # FastAPI application, WebSocket hub & MPV IPC controller
├── worker.py               # Background AI pipeline (yt-dlp, Separator, FFmpeg remux)
├── library.py              # Song cache index, content keys & disk housekeeping
├── pitch.py                # Reference melody extraction (pYIN) + live YIN detector
├── scoring.py              # Microphone capture & real-time scoring engine
├── backend.py              # Hardware acceleration probe (CoreML, CUDA, MPS)
├── devices.py              # Audio input/output device discovery (MPV, AVFoundation, PulseAudio, ALSA)
├── config.py               # Persistent app settings (devices, scoring preferences)
├── setup.sh                # Automated Linux setup script (GPU / CUDA dependencies)
├── setup-macos.sh          # Automated macOS setup script (Apple Silicon / CoreML)
├── requirements-base.txt   # Shared core application dependencies
├── requirements.txt        # Linux CUDA dependency manifest
├── requirements-macos.txt  # macOS CoreML dependency manifest
├── bin/
│   └── mpv                 # MPV execution wrapper script
├── static/
│   ├── css/
│   │   └── style.css       # Responsive Cyber-Dark KTV design tokens & animations
│   └── qr/                 # Dynamically generated Wi-Fi connection QR codes
├── templates/
│   ├── index.html          # Mobile Remote (Search, Queue, Library, Add, Audio)
│   └── tv.html             # TV Display (visualizer, QR splash & live pitch ribbon)
└── storage/
    ├── downloads/          # Raw downloaded video & audio streams
    ├── separated/          # Isolated vocal and instrumental stems
    ├── remuxed/            # Dual-track MKV karaoke video files
    ├── pitch/              # Cached reference melody tracks used for scoring
    ├── models/             # Downloaded ONNX AI vocal separation models
    ├── library.json        # Song cache index (titles, paths, high scores)
    ├── settings.json       # Saved audio device & scoring preferences
    └── queue.json          # Persistent song queue state
```

---

## ⚙️ Configuration & Customization

### Audio Separation Models
By default, the worker uses `UVR_MDXNET_KARA_2.onnx` for high-fidelity vocal isolation. You can configure alternative models supported by `audio-separator` in [worker.py](file:///home/teera/Documents/Github/Karaoke/worker.py):
- `UVR_MDXNET_KARA_2.onnx` *(Default - ultra-fast & optimized for karaoke)*
- `UVR-MDX-NET-Inst_HQ_3.onnx` *(High-fidelity instrumental isolation)*
- `Kim_Vocal_2.onnx` *(Optimized for complex vocal harmonies)*

### Scoring & Device Settings

Saved to `storage/settings.json` and editable from the **Audio** tab:

| Setting | Default | Meaning |
|---|---|---|
| `audio_output_device` | `""` (auto) | MPV output device name |
| `audio_input_device` | `""` (default) | PulseAudio source / ALSA device for the mic |
| `scoring_enabled` | `true` | Master switch for live vocal scoring |
| `mic_latency_ms` | `160` | Microphone delay compensation |
| `mic_gain` | `1.0` | Linear gain applied to captured mic samples |
| `score_octave_agnostic` | `true` | Ignore octave errors when comparing notes |
| `score_osd` | `true` | Draw the live score over the video via MPV's OSD |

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

### 2. Hardware Acceleration Diagnostics (CoreML vs CUDA)
- **On macOS (Apple Silicon):**
  - ONNX vocal separation uses **CoreML** (`CoreMLExecutionProvider`), while PyTorch models utilize Apple Metal Performance Shaders (**MPS**). CUDA is Linux/NVIDIA only.
  - Verify MPS and CoreML availability:
    ```bash
    ./venv/bin/python -c "import torch; print('MPS Available:', torch.backends.mps.is_available())"
    ./venv/bin/python -c "import onnxruntime as ort; print('ONNX Providers:', ort.get_available_providers())"
    # Expected output: ['CoreMLExecutionProvider', 'CPUExecutionProvider']
    ```
  - Verify environment info from audio-separator:
    ```bash
    ./venv/bin/audio-separator --env_info
    ```
- **On Linux (NVIDIA RTX):**
  - Verify NVIDIA driver and CUDA installation:
    ```bash
    nvidia-smi
    ./venv/bin/python -c "import torch; print('CUDA Available:', torch.cuda.is_available())"
    ./venv/bin/python -c "import onnxruntime as ort; print(ort.get_available_providers())"
    # Expected output: ['CUDAExecutionProvider', 'CPUExecutionProvider']
    ```

### 3. Scoring stays at zero / the microphone bar never moves
- **On macOS (AVFoundation):**
  - Ensure the Terminal / IDE (Terminal, iTerm, Codex, etc.) has microphone access under **System Settings > Privacy & Security > Microphone**.
  - Test AVFoundation capture directly:
    ```bash
    ffmpeg -f avfoundation -i ":default" -t 3 -f s16le -ac 1 -ar 16000 /tmp/mic.raw
    ```
- **On Linux (PulseAudio / ALSA):**
  - Confirm the device is readable:
    ```bash
    ffmpeg -f pulse -i default -t 3 -f s16le -ac 1 -ar 16000 /tmp/mic.raw
    ```
- Open the **Audio** tab, pick an explicit input device and tap *Start Test* — any ffmpeg capture error is reported directly under the meter.
- Songs processed before scoring existed have no reference melody. Look for the `SCORING` chip in the Library tab; if it is missing, delete that entry and re-queue the song so its melody is analysed.

### 4. Scores look too high even when nobody sings

The microphone is hearing the song's own vocals through the speakers. Switch the audio
mode to **KARAOKE** or **LOWER** while scoring — the remote warns about this in **GUIDE**
mode.

### 5. MPV player doesn't show video or audio
- Check if MPV is running: `pgrep -a mpv`
- Test the IPC socket: `echo '{ "command": ["get_property", "pause"] }' | socat - /tmp/mpv-karaoke.ipc`

---

## 📜 License
MIT License. Free for personal and party use! 🎶
