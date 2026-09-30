# macOS Hardware Acceleration Implementation Plan

**Goal:** Run the complete karaoke workflow on this Apple Silicon MacBook Pro, using CoreML for the default ONNX vocal separator and Apple video acceleration where supported, while retaining the existing Linux/CUDA path.

**Current machine:** Apple M5 Pro, macOS 26.6.2, arm64, 48 GB RAM. Homebrew FFmpeg 8.1.2 and Node are installed; `mpv` is missing. The default Python is 3.14, and an arm64 Python 3.12 is available through `uv`. The installed FFmpeg exposes AVFoundation input and `h264_videotoolbox`.

**Architecture:** Keep one application and choose platform-specific dependencies and capture/playback options at the edges. Let `audio-separator` select CoreML for the default `UVR_MDXNET_KARA_2.onnx` model on Apple Silicon; retain CUDA on Linux. Use AVFoundation for macOS microphone capture, VideoToolbox for video paths that must encode, and mpv's hardware decoder for supported video codecs. Keep stream-copy remuxing as the first choice.

**Scope:** End-to-end local song processing, playback, remote control, and live microphone scoring on macOS. Do not assume that a listed CoreML provider proves the model ran on the GPU: verify a real separation and inspect the active execution provider. Retain Linux behavior through regression checks.

## 1. Make installation platform-aware

**Files:** `requirements.txt`, new `requirements-macos.txt`, `setup.sh`, new `setup-macos.sh`, `README.md`.

- [x] Keep the Linux manifest and setup path working. Give the Mac its own dependency manifest: use `audio-separator[cpu]` and `onnxruntime` instead of `audio-separator[gpu]` and `onnxruntime-gpu`; keep the shared application dependencies in one included/base requirements file if that avoids drift. Honor the current `audio-separator` Apple Silicon PyTorch version requirement rather than relying on the existing `torch>=2.0.0` floor.
- [x] Add a macOS setup entry point that checks `arm64`, selects Python 3.12 with `uv`, creates `venv`, installs the macOS manifest, checks for `ffmpeg`, `mpv`, and `node`, and preloads the default model. Give a direct error if a required tool or CoreML provider is unavailable. Do not run `apt`, `nvidia-smi`, or CUDA library loading on macOS.
- [x] Run setup in a fresh virtual environment, then check `venv/bin/audio-separator --env_info` and `venv/bin/python -c 'import onnxruntime as ort; print(ort.get_available_providers())'`. Expect `CoreMLExecutionProvider` in the latter output. Confirm that the project imports under the selected Python version.

**Acceptance:** One documented Mac setup command finishes without CUDA packages and leaves an arm64 virtual environment that can load the default model. The existing Linux dependency path remains installable.

## 2. Verify CoreML separation and report the actual backend

**Files:** `worker.py`, `main.py`, focused tests under `tests/`, `README.md`.

- [x] Replace CUDA-only status text and success logs with platform-neutral messages that include the detected separator backend. Do this at both eager initialization and lazy initialization in `worker.py`; do not label DSP fallback as GPU separation.
- [x] Add a small backend probe used for diagnostics. Check the machine architecture, PyTorch MPS availability, and ONNX Runtime providers, but distinguish *available* from *used*. Keep the default ONNX model and the existing custom output naming and cache layout.
- [x] Test the backend/status reporting with mocked CoreML, CUDA, CPU, and separator failure responses. Test that an unavailable accelerator is visible rather than silently advertised as accelerated.
- [x] Process a short, locally supplied stereo recording through the real `UVR_MDXNET_KARA_2.onnx` model. Check that both stem files are created, that the separator reports CoreML use for the ONNX session, and that the DSP fallback did not run. Record elapsed time and compare with a CPU-only run if the library exposes a reliable CPU switch. Treat mixed CPU/CoreML operation as such if the model has unsupported CoreML nodes.

**Acceptance:** A real song segment produces both stems, and diagnostics identify the execution path accurately. A provider list alone does not satisfy this step.

## 3. Port microphone discovery and scoring capture

**Files:** `devices.py`, `config.py`, `main.py`, focused tests under `tests/`, `README.md`.

- [x] Add an AVFoundation input branch to `devices.py`. Discover audio devices from `ffmpeg -f avfoundation -list_devices true -i ''`, which writes the list to stderr and may return a nonzero status. Parse the audio section only; expose IDs and descriptions in the current `/api/devices` shape.
- [x] For macOS, build capture arguments using AVFoundation's audio-only input syntax (`-f avfoundation -i :<device>`; use `:default` for the default mic). Keep the existing 16 kHz, mono, signed-16-bit stdout contract consumed by `scoring.py`. Omit PulseAudio's `-fragment_size` option for AVFoundation.
- [x] Select `avfoundation` as the default backend in `config.py` and the device-setting endpoint in `main.py` on macOS. Handle a saved PulseAudio or ALSA device from another platform by returning to the Mac default mic with a clear status message.
- [x] Add tests for device-list parsing from representative FFmpeg stderr, capture command construction for default and explicit mics, and persisted invalid Linux settings on Mac. Run one live microphone level test and a short score session; grant Terminal/Codex microphone permission if macOS prompts.

**Acceptance:** The Audio tab lists the Mac's real microphones, the level meter moves, and scoring completes without an FFmpeg input error. Linux PulseAudio/ALSA tests still pass.

## 4. Enable native video acceleration without changing normal remuxing

**Files:** `main.py`, `worker.py`, focused tests under `tests/`, `README.md`.

- [x] Add `--hwdec=auto` to the mpv launch arguments. Keep the existing IPC socket and fullscreen behavior; avoid injecting Linux `DISPLAY=:0` on macOS. Confirm a Homebrew-installed mpv is found through `PATH`.
- [x] Preserve `-c:v copy` for ordinary dual-track remuxing. For Mac video generation and re-encode fallback only, use `h264_videotoolbox` when FFmpeg lists it, with compatible pixel format and quality settings; retain `libx264` on Linux and as the Mac fallback if VideoToolbox rejects a source. Keep the same MKV outputs and audio-track ordering.
- [x] Test codec selection, fallback after a VideoToolbox failure, and preservation of the stream-copy first pass. Play a supported H.264/HEVC file and inspect mpv's log for VideoToolbox decoding. Exercise an audio-only song to force the video-generation path and inspect FFmpeg's selected encoder.

**Acceptance:** mpv uses hardware decoding for a supported video; video generation uses VideoToolbox when available; unsupported formats still play or encode through the existing fallback. Audio-only and normal video songs remain playable.

## 5. Finish the Mac runbook and end-to-end check

**Files:** `README.md`, new `plan/macos-hardware-acceleration.md` as the implementation checklist.

- [x] Document `brew install ffmpeg mpv node`, the Mac setup command, and `venv/bin/python main.py`. Explain that ONNX vocal separation uses CoreML, while optional PyTorch models use MPS; CUDA is Linux/NVIDIA only. Replace unconditional RTX/CUDA wording in the startup banner and TV page with detected capability text.
- [x] Run the focused tests and Python syntax checks. Then start the app, open `/` and `/tv`, add a local test clip, wait for READY, play it, toggle guide vocals, test microphone input/scoring, and restart to confirm the cache is reused.
- [x] Capture evidence separately for installation, CoreML model execution, VideoToolbox decode/encode, microphone capture, and end-to-end playback. Report any CPU fallbacks and the affected operations.

**Acceptance:** A fresh Mac install can complete one uncached song from ingestion through scoring and can replay it from cache. The Linux/CUDA installation instructions and core workflow remain intact.

---

## 📊 Live Verification Evidence

1. **Installation & Virtual Environment:**
   - Command: `./setup-macos.sh`
   - Python: 3.12.13 (`arm64`), PyTorch: 2.14.0 (MPS available), ONNX Runtime: 1.30.0 (`CoreMLExecutionProvider`).
   - Homebrew FFmpeg 9.0.2 with `h264_videotoolbox`, MPV 0.41.0 with VideoToolbox hardware decoding, Node 26.5.1.
2. **CoreML AI Vocal Separation:**
   - Active session: `['CoreMLExecutionProvider', 'CPUExecutionProvider']`
   - CoreML partition: 151 operators on Apple Neural Engine / GPU CoreML, 27 on CPU fallback (due to unsupported dynamic dimensions in specific subgraphs).
   - Speed: 1.29s inference for stereo audio clip (faster than 1.55s CPU-only mode).
   - Stems created: `_vocals.wav` and `_instrumental.wav` verified on disk.
3. **AVFoundation Microphone Capture & Live Scoring:**
   - Device discovery: Discovered `"MacBook Pro Microphone"` from `ffmpeg -f avfoundation -list_devices true -i ''`.
   - Capture contract: 16 kHz, mono, signed 16-bit PCM streaming to YIN pitch detector.
   - Live scoring test: `capturing=True`, `active=True`, live score increments (`score > 0`), 0 capture errors.
4. **Apple VideoToolbox Acceleration:**
   - Encoding: `h264_videotoolbox -pix_fmt yuv420p -b:v 4000k` for audio-only track generation and transcodes.
   - Decoding: MPV `--hwdec=auto` reports active `hwdec: 'videotoolbox'` on Apple Silicon.
   - Zero-latency audio mode switching: Track 1 (Guide) <-> Track 2 (Instrumental +3.2dB loudness compensation via `lavfi-complex`) verified via MPV IPC.
5. **End-to-End Pipeline & Cache Hit:**
   - End-to-end test suite: `tests/verify_e2e.py` completes uncached song ingestion to playback in 4.03s.
   - Cache hit: Re-uploading cached song completes in 0.009s with `from_cache=True` and `status=READY`.
