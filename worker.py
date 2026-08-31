import os
import sys
import re
import time
import json
import asyncio
import logging
import subprocess
import shutil
import uuid
import ctypes
from pathlib import Path
from typing import Dict, List, Optional, Callable

def detect_song_language(title: str, artist: str = "") -> Optional[str]:
    """Detects target language based on Thai, Japanese, Korean, Chinese script patterns in title/artist."""
    text = f"{title} {artist}"
    if re.search(r"[\u0e00-\u0e7f]", text):
        return "th"
    if re.search(r"[\u3040-\u30ff\u31f0-\u31ff]", text):
        return "ja"
    if re.search(r"[\uac00-\ud7af\u1100-\u11ff]", text):
        return "ko"
    if re.search(r"[\u4e00-\u9fff]", text):
        return "zh"
    return None

# Dynamic NVIDIA CUDA & cuDNN library preloader for 100% GPU acceleration
_venv_nvidia = Path(__file__).resolve().parent / "venv" / "lib"
for _lib_dir in _venv_nvidia.glob("python*/site-packages/nvidia/*/lib"):
    if _lib_dir.is_dir():
        _lib_str = str(_lib_dir)
        _curr_ld = os.environ.get("LD_LIBRARY_PATH", "")
        if _lib_str not in _curr_ld:
            os.environ["LD_LIBRARY_PATH"] = f"{_lib_str}:{_curr_ld}" if _curr_ld else _lib_str
        for _so in sorted(_lib_dir.glob("*.so*"), key=lambda x: len(x.name)):
            try:
                ctypes.CDLL(str(_so), mode=ctypes.RTLD_GLOBAL)
            except Exception:
                pass

logger = logging.getLogger("karaoke.worker")
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] [Worker] %(message)s"))
    logger.addHandler(handler)

# Storage directories
BASE_DIR = Path(__file__).resolve().parent
STORAGE_DIR = BASE_DIR / "storage"
DOWNLOAD_DIR = STORAGE_DIR / "downloads"
SEPARATED_DIR = STORAGE_DIR / "separated"
REMUXED_DIR = STORAGE_DIR / "remuxed"
MODELS_DIR = STORAGE_DIR / "models"

for d in [DOWNLOAD_DIR, SEPARATED_DIR, REMUXED_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def find_node_binary() -> Optional[str]:
    """Finds node binary from PATH or NVM installation."""
    node = shutil.which("node")
    if node:
        return node
    nvm_dir = Path.home() / ".nvm" / "versions" / "node"
    if nvm_dir.exists():
        for p in nvm_dir.glob("*/bin/node"):
            if p.exists() and os.access(str(p), os.X_OK):
                return str(p)
    for p in ["/usr/bin/node", "/usr/local/bin/node", "/snap/bin/node"]:
        if os.path.exists(p) and os.access(p, os.X_OK):
            return p
    return None


def find_ytdlp_binary() -> str:
    """Finds modern yt-dlp binary from virtualenv before system PATH."""
    venv_ytdlp = Path(sys.executable).parent / "yt-dlp"
    if venv_ytdlp.exists() and os.access(str(venv_ytdlp), os.X_OK):
        return str(venv_ytdlp)
    return shutil.which("yt-dlp") or "yt-dlp"


class SongItem:
    def __init__(
        self,
        song_id: str,
        title: str,
        artist: str = "Unknown Artist",
        source_type: str = "youtube",  # "youtube", "url", "file"
        source_url: str = "",
        thumbnail: str = "",
        duration: str = "00:00",
        requested_by: str = "Guest",
    ):
        self.id = song_id
        self.title = title
        self.artist = artist
        self.source_type = source_type
        self.source_url = source_url
        self.thumbnail = thumbnail
        self.duration = duration
        self.requested_by = requested_by
        self.created_at = time.time()

        # Status states: PENDING, DOWNLOADING, SEPARATING, REMUXING, READY, PLAYING, COMPLETED, FAILED
        self.status = "PENDING"
        self.progress = 0  # 0 to 100
        self.status_text = "Queued in line..."
        self.error_message = ""

        # File paths
        self.raw_video_path = ""
        self.original_audio_path = ""
        self.instrumental_path = ""
        self.vocals_path = ""
        self.subtitle_path = ""
        self.remuxed_mkv_path = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "artist": self.artist,
            "source_type": self.source_type,
            "source_url": self.source_url,
            "thumbnail": self.thumbnail,
            "duration": self.duration,
            "requested_by": self.requested_by,
            "status": self.status,
            "progress": self.progress,
            "status_text": self.status_text,
            "error_message": self.error_message,
            "subtitle_path": self.subtitle_path,
            "has_subtitles": bool(self.subtitle_path and os.path.exists(self.subtitle_path)),
            "remuxed_mkv_path": self.remuxed_mkv_path,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'SongItem':
        item = cls(
            song_id=data.get("id", str(uuid.uuid4())[:8]),
            title=data.get("title", "Unknown"),
            artist=data.get("artist", "Unknown"),
            source_type=data.get("source_type", "youtube"),
            source_url=data.get("source_url", ""),
            thumbnail=data.get("thumbnail", ""),
            duration=data.get("duration", "00:00"),
            requested_by=data.get("requested_by", "Guest"),
        )
        item.status = data.get("status", "PENDING")
        item.progress = data.get("progress", 0)
        item.status_text = data.get("status_text", "")
        item.error_message = data.get("error_message", "")
        item.subtitle_path = data.get("subtitle_path", "")
        item.remuxed_mkv_path = data.get("remuxed_mkv_path", "")
        item.created_at = data.get("created_at", time.time())
        if item.remuxed_mkv_path and os.path.exists(item.remuxed_mkv_path):
            item.status = "READY"
            item.progress = 100
            item.status_text = "Ready for playback"
        return item


class KaraokeWorker:
    def __init__(self, broadcast_callback: Optional[Callable] = None):
        self.queue: List[SongItem] = []
        self.current_song: Optional[SongItem] = None
        self.broadcast_callback = broadcast_callback
        self.processing_lock = asyncio.Lock()
        self.queue_file = STORAGE_DIR / "queue.json"
        self._separator_instance = None
        self._current_model_name = "UVR_MDXNET_KARA_2.onnx"
        self._whisper_model_name = os.environ.get("WHISPER_MODEL", "large-v3-turbo")
        self._whisper_model = None
        self._load_queue()
        self._init_separator()

    def _load_queue(self):
        """Loads saved queue from JSON file."""
        try:
            if self.queue_file.exists():
                with open(self.queue_file, "r", encoding="utf-8") as f:
                    items = json.load(f)
                    for item in items:
                        song = SongItem.from_dict(item)
                        self.queue.append(song)
                logger.info(f"Loaded {len(self.queue)} songs from persistent queue storage.")
        except Exception as e:
            logger.error(f"Failed to load persistent queue: {e}")

    def _save_queue(self):
        """Persists current queue to JSON file."""
        try:
            with open(self.queue_file, "w", encoding="utf-8") as f:
                json.dump([s.to_dict() for s in self.queue], f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Failed to save persistent queue: {e}")

    def _init_separator(self):
        """Initializes and prewarms the audio-separator instance with CUDA."""
        try:
            from audio_separator.separator import Separator
            logger.info("Initializing persistent audio-separator on GPU/CUDA...")
            self._separator_instance = Separator(
                model_file_dir=str(MODELS_DIR),
                output_dir=str(SEPARATED_DIR),
                output_format="WAV",
                use_autocast=True,
            )
            # Preload default karaoke separation model
            self._separator_instance.load_model(model_filename=self._current_model_name)
            logger.info(f"Loaded audio separation model: {self._current_model_name}")
        except Exception as e:
            logger.error(f"Failed to initialize preloaded audio-separator: {e}. Will lazily initialize upon need.", exc_info=True)
            self._separator_instance = None

    def set_broadcast_callback(self, callback: Callable):
        self.broadcast_callback = callback

    async def notify_update(self):
        self._save_queue()
        if self.broadcast_callback:
            try:
                if asyncio.iscoroutinefunction(self.broadcast_callback):
                    await self.broadcast_callback()
                else:
                    self.broadcast_callback()
            except Exception as e:
                logger.error(f"Error executing broadcast callback: {e}")

    def add_song(self, song: SongItem) -> SongItem:
        self.queue.append(song)
        self._save_queue()
        logger.info(f"Added song: {song.title} ({song.id}) requested by {song.requested_by}")
        asyncio.create_task(self.notify_update())
        asyncio.create_task(self.process_next())
        return song

    def remove_song(self, song_id: str) -> bool:
        for idx, song in enumerate(self.queue):
            if song.id == song_id:
                removed = self.queue.pop(idx)
                self._save_queue()
                logger.info(f"Removed song: {removed.title} ({song_id})")
                asyncio.create_task(self.notify_update())
                return True
        return False

    def bump_song(self, song_id: str) -> bool:
        """Bumps a song to the front of the queue (Sing Next feature)."""
        target_idx = None
        for idx, song in enumerate(self.queue):
            if song.id == song_id:
                target_idx = idx
                break
        if target_idx is not None and target_idx > 0:
            song = self.queue.pop(target_idx)
            self.queue.insert(0, song)
            logger.info(f"Bumped song to top: {song.title} ({song_id})")
            asyncio.create_task(self.notify_update())
            return True
        return False

    def retry_song(self, song_id: str) -> bool:
        """Retries a failed song from the queue."""
        for song in self.queue:
            if song.id == song_id:
                logger.info(f"Retrying failed song: {song.title} ({song_id})")
                song.status = "PENDING"
                song.progress = 0
                song.status_text = "Retrying queued song..."
                song.error_message = ""
                asyncio.create_task(self.notify_update())
                asyncio.create_task(self.process_next())
                return True
        return False

    def get_queue_data(self) -> List[dict]:
        return [song.to_dict() for song in self.queue]

    def get_next_ready_song(self) -> Optional[SongItem]:
        for song in self.queue:
            if song.status == "READY":
                return song
        return None

    async def process_next(self):
        if self.processing_lock.locked():
            return

        async with self.processing_lock:
            target_song = None
            for song in self.queue:
                if song.status in ["PENDING", "DOWNLOADING", "SEPARATING", "REMUXING"]:
                    target_song = song
                    break

            if not target_song:
                return

            await self._process_song(target_song)

            # Continue processing next available song in queue
            asyncio.create_task(self.process_next())

    async def _process_song(self, song: SongItem):
        logger.info(f"==> Starting processing pipeline for: '{song.title}' [{song.id}]")

        try:
            # -------------------------------------------------------------
            # STEP A: Ingestion & Download
            # -------------------------------------------------------------
            song.status = "DOWNLOADING"
            song.progress = 10
            song.status_text = "Downloading media stream from YouTube..."
            await self.notify_update()

            raw_file = await self._download_media(song)
            song.raw_video_path = raw_file
            song.progress = 30
            song.status_text = "Extracting audio track..."
            await self.notify_update()

            # Ensure we have a video stream. If input is audio-only, generate visual backdrop
            song.raw_video_path = await self._ensure_video_stream(song.raw_video_path, song)

            # Extract 44.1kHz stereo PCM WAV for separation
            orig_audio = await self._extract_audio(song.raw_video_path, song.id)
            song.original_audio_path = orig_audio

            # -------------------------------------------------------------
            # STEP B: AI Vocal & Instrumental Isolation (CUDA Accelerated)
            # -------------------------------------------------------------
            song.status = "SEPARATING"
            song.progress = 40
            song.status_text = "AI Isolating instrumental track (CUDA RTX 4060)..."
            await self.notify_update()

            inst_audio, voc_audio = await self._isolate_vocal_and_instrumental(orig_audio, song.id)
            song.instrumental_path = inst_audio
            song.vocals_path = voc_audio
            song.progress = 80
            song.status_text = "Separation complete. Preparing dual-track remux..."
            await self.notify_update()

            # -------------------------------------------------------------
            # STEP C: Subtitles & Dual-Track MKV Remuxing
            #   Track 0 (aid 1): Original Guide Vocals
            #   Track 1 (aid 2): Separated Instrumental Track
            #   Track 2 (sid 1): Synchronized Karaoke Subtitles
            # -------------------------------------------------------------
            song.status = "REMUXING"
            song.progress = 85
            song.status_text = "Processing karaoke subtitles & remuxing container..."
            await self.notify_update()

            sub_path = await self._find_or_extract_subtitles(song.id, song.vocals_path, song.title, song.artist)
            song.subtitle_path = sub_path or ""

            mkv_path = await self._remux_dual_track(
                song.raw_video_path, song.original_audio_path, song.instrumental_path, song.id, song.subtitle_path
            )
            song.remuxed_mkv_path = mkv_path

            # Successfully completed!
            song.status = "READY"
            song.progress = 100
            song.status_text = "Ready for playback"
            logger.info(f"[SUCCESS] Song ready with subtitles ({bool(song.subtitle_path)}): '{song.title}' -> {mkv_path}")
            await self.notify_update()

        except Exception as e:
            logger.error(f"[ERROR] Failed processing song '{song.title}': {e}", exc_info=True)
            song.status = "FAILED"
            song.progress = 0
            song.status_text = f"Processing error: {str(e)}"
            song.error_message = str(e)
            await self.notify_update()

    async def _download_media(self, song: SongItem) -> str:
        """Downloads YouTube or external URL using yt-dlp with JavaScript runtime, video quality priority & subtitles."""
        if song.source_type == "file":
            if os.path.exists(song.source_url):
                return song.source_url
            raise FileNotFoundError(f"Local file not found: {song.source_url}")

        out_template = str(DOWNLOAD_DIR / f"{song.id}.%(ext)s")
        ytdlp_bin = find_ytdlp_binary()
        node_bin = find_node_binary()

        # Build resilient yt-dlp command prioritizing true MV / video streams and downloading subtitles
        cmd = [
            ytdlp_bin,
            "--no-playlist",
            "--ignore-errors",
            "--no-warnings",
            "--extractor-args", "youtube:player_client=android,web,ios",
            "--format", "bestvideo[vcodec!=none]+bestaudio/bestvideo+bestaudio/best[vcodec!=none]/best/ba/b",
            "--merge-output-format", "mp4",
            "--write-thumbnail",
            "--convert-thumbnails", "jpg",
            "--write-subs",
            "--sub-langs", "th,en",
            "--convert-subs", "srt",
        ]

        if node_bin:
            cmd.extend(["--js-runtimes", f"node:{node_bin}"])
            env = os.environ.copy()
            node_dir = str(Path(node_bin).parent)
            env["PATH"] = f"{node_dir}:{env.get('PATH', '')}"
        else:
            env = os.environ.copy()

        cmd.extend(["-o", out_template, song.source_url])

        logger.info(f"Downloading with yt-dlp: {' '.join(cmd)}")
        proc = await asyncio.create_subprocess_exec(
            *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, env=env
        )
        stdout, stderr = await proc.communicate()

        valid_media_exts = {".mp4", ".mkv", ".webm", ".avi", ".mov", ".flv", ".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac"}
        candidates = list(DOWNLOAD_DIR.glob(f"{song.id}.*"))
        media_files = [f for f in candidates if f.suffix.lower() in valid_media_exts]

        # If primary format failed and no media file was obtained, attempt audio-only fallback
        if not media_files:
            logger.warning(f"Primary format download did not yield media file. Trying fallback audio format...")
            fallback_cmd = [
                ytdlp_bin,
                "--no-playlist",
                "--ignore-errors",
                "--no-warnings",
                "--extractor-args", "youtube:player_client=android,web,ios",
                "--format", "ba/b/best",
                "--write-thumbnail",
                "--convert-thumbnails", "jpg",
                "--write-subs",
                "--sub-langs", "th,en",
                "--convert-subs", "srt",
            ]
            if node_bin:
                fallback_cmd.extend(["--js-runtimes", f"node:{node_bin}"])
            fallback_cmd.extend(["-o", out_template, song.source_url])

            proc_fb = await asyncio.create_subprocess_exec(
                *fallback_cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, env=env
            )
            stdout_fb, stderr_fb = await proc_fb.communicate()

            candidates = list(DOWNLOAD_DIR.glob(f"{song.id}.*"))
            media_files = [f for f in candidates if f.suffix.lower() in valid_media_exts]
            if not media_files:
                raise RuntimeError(f"yt-dlp download failed: {stderr_fb.decode() if stderr_fb else stderr.decode() if stderr else 'No file produced'}")

        # Prioritize video container files (.mp4, .mkv, .webm) over raw audio files
        media_files.sort(key=lambda f: 0 if f.suffix.lower() in [".mp4", ".mkv", ".webm", ".mov", ".avi"] else 1)

        # Check thumbnail
        thumb_files = [f for f in candidates if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]]
        if thumb_files and not song.thumbnail:
            song.thumbnail = f"/storage/downloads/{thumb_files[0].name}"

        return str(media_files[0])

    async def _ensure_video_stream(self, media_path: str, song: SongItem) -> str:
        """If media has no video track (e.g. pure audio / static audio), creates a video using still image cover or visual backdrop."""
        probe_cmd = [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=codec_type",
            "-of", "csv=p=0",
            media_path,
        ]
        proc = await asyncio.create_subprocess_exec(
            *probe_cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        stdout, _ = await proc.communicate()
        has_video = bool(stdout.decode().strip())

        if has_video:
            return media_path

        # Generate sleek 1080p visual backdrop using thumbnail still image or color backdrop
        video_out = str(DOWNLOAD_DIR / f"{song.id}_vid.mp4")
        
        # Check if local thumbnail image exists
        thumb_candidates = list(DOWNLOAD_DIR.glob(f"{song.id}*.jpg")) + list(DOWNLOAD_DIR.glob(f"{song.id}*.png")) + list(DOWNLOAD_DIR.glob(f"{song.id}*.webp"))
        thumb_path = str(thumb_candidates[0]) if thumb_candidates else None

        if thumb_path and os.path.exists(thumb_path):
            logger.info(f"Media '{media_path}' is audio-only. Using thumbnail still image '{thumb_path}' for video stream...")
            gen_cmd = [
                "ffmpeg",
                "-y",
                "-loop", "1",
                "-framerate", "2",
                "-i", thumb_path,
                "-i", media_path,
                "-filter_complex", "[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=0x0a0a1a[v]",
                "-map", "[v]",
                "-map", "1:a",
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-tune", "stillimage",
                "-pix_fmt", "yuv420p",
                "-c:a", "copy",
                "-shortest",
                video_out,
            ]
        else:
            logger.info(f"Media '{media_path}' is audio-only. Generating branded color visualizer stream...")
            safe_title = song.title.replace("'", "").replace(":", "-")[:40]
            safe_artist = song.artist.replace("'", "").replace(":", "-")[:40]
            gen_cmd = [
                "ffmpeg",
                "-y",
                "-f", "lavfi",
                "-i", "color=c=0x0a0a1a:s=1920x1080:r=30",
                "-i", media_path,
                "-vf", f"drawtext=text='{safe_title}':fontcolor=white:fontsize=48:x=(w-text_w)/2:y=(h-text_h)/2-40,drawtext=text='{safe_artist}':fontcolor=0x00f2fe:fontsize=32:x=(w-text_w)/2:y=(h-text_h)/2+40",
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-pix_fmt", "yuv420p",
                "-c:a", "copy",
                "-shortest",
                video_out,
            ]

        proc_gen = await asyncio.create_subprocess_exec(
            *gen_cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        await proc_gen.communicate()
        if os.path.exists(video_out):
            return video_out
        return media_path

    async def _extract_audio(self, video_path: str, song_id: str) -> str:
        """Extracts high quality 44.1kHz 16-bit stereo WAV for separation."""
        audio_out = str(DOWNLOAD_DIR / f"{song_id}_orig.wav")
        cmd = [
            "ffmpeg",
            "-y",
            "-i", video_path,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "44100",
            "-ac", "2",
            audio_out,
        ]
        proc = await asyncio.create_subprocess_exec(
            *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0 or not os.path.exists(audio_out):
            raise RuntimeError(f"FFmpeg audio extraction failed: {stderr.decode()}")
        return audio_out

    async def _isolate_vocal_and_instrumental(self, audio_path: str, song_id: str) -> (str, str):
        """Runs audio-separator with CUDA acceleration to isolate the instrumental track."""
        inst_target_path = str(SEPARATED_DIR / f"{song_id}_instrumental.wav")
        voc_target_path = str(SEPARATED_DIR / f"{song_id}_vocals.wav")

        def _run_separation_thread():
            try:
                from audio_separator.separator import Separator

                if self._separator_instance is None:
                    logger.info("Initializing audio-separator instance on GPU...")
                    self._separator_instance = Separator(
                        model_file_dir=str(MODELS_DIR),
                        output_dir=str(SEPARATED_DIR),
                        output_format="WAV",
                        use_autocast=True,
                    )
                    self._separator_instance.load_model(model_filename=self._current_model_name)

                logger.info(f"Running GPU AI separation on {audio_path} using model {self._current_model_name}...")
                
                output_files = self._separator_instance.separate(
                    audio_path,
                    custom_output_names={
                        "Vocals": f"{song_id}_vocals",
                        "Instrumental": f"{song_id}_instrumental",
                    }
                )
                logger.info(f"GPU separation produced outputs: {output_files}")

                # Locate files in output directory
                inst_file = None
                voc_file = None

                for f in output_files:
                    f_path = str(SEPARATED_DIR / f) if not os.path.isabs(f) else f
                    f_lower = os.path.basename(f).lower()
                    if "instrumental" in f_lower or "inst" in f_lower or "no_vocals" in f_lower:
                        inst_file = f_path
                    elif "vocals" in f_lower or "vocal" in f_lower:
                        voc_file = f_path

                if not inst_file and output_files:
                    inst_file = str(SEPARATED_DIR / output_files[-1])
                if not voc_file and output_files:
                    voc_file = str(SEPARATED_DIR / output_files[0])

                # Rename / standardize paths if needed
                if inst_file and os.path.exists(inst_file) and inst_file != inst_target_path:
                    shutil.move(inst_file, inst_target_path)
                if voc_file and os.path.exists(voc_file) and voc_file != voc_target_path:
                    shutil.move(voc_file, voc_target_path)

                return (inst_target_path if os.path.exists(inst_target_path) else None,
                        voc_target_path if os.path.exists(voc_target_path) else None)

            except Exception as ex:
                logger.error(f"audio-separator exception: {ex}", exc_info=True)
                return (None, None)

        # Run AI separation in thread executor to keep asyncio responsive
        loop = asyncio.get_running_loop()
        inst_path, voc_path = await loop.run_in_executor(None, _run_separation_thread)

        if inst_path and os.path.exists(inst_path):
            logger.info(f"CUDA AI separation successful: {inst_path}")
            return inst_path, (voc_path or audio_path)

        # -------------------------------------------------------------
        # Robust Fallback 1: DSP Center-Channel Vocal Cancellation
        # -------------------------------------------------------------
        logger.warning("AI separator fallback triggered: Running stereo phase cancellation filter...")
        cmd_dsp = [
            "ffmpeg",
            "-y",
            "-i", audio_path,
            "-af", "pan=stereo|c0=c0-c1|c1=c1-c0,volume=1.5",
            inst_target_path,
        ]
        proc = await asyncio.create_subprocess_exec(
            *cmd_dsp, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        await proc.communicate()

        if os.path.exists(inst_target_path):
            logger.info(f"DSP vocal cancellation generated fallback track: {inst_target_path}")
            return inst_target_path, audio_path

        # -------------------------------------------------------------
        # Robust Fallback 2: Pass-through original audio
        # -------------------------------------------------------------
        logger.warning("All vocal separation options exhausted. Using original audio as fallback.")
        shutil.copyfile(audio_path, inst_target_path)
        return inst_target_path, audio_path

    @staticmethod
    def _format_srt_timestamp(seconds: float) -> str:
        millis = int((seconds % 1) * 1000)
        seconds = int(seconds)
        mins, secs = divmod(seconds, 60)
        hrs, mins = divmod(mins, 60)
        return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"

    def _transcribe_vocals_to_srt(self, vocal_wav_path: str, song_id: str, language: Optional[str] = None) -> Optional[str]:
        """Generates synchronized SRT subtitles from isolated vocal audio using faster-whisper on CUDA."""
        if not vocal_wav_path or not os.path.exists(vocal_wav_path):
            return None
        try:
            from faster_whisper import WhisperModel
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if not hasattr(self, "_whisper_model") or self._whisper_model is None:
                model_choice = getattr(self, "_whisper_model_name", "large-v3-turbo")
                logger.info(f"Loading high-accuracy faster-whisper ({model_choice}) on {device}...")
                self._whisper_model = WhisperModel(model_choice, device=device, compute_type="float16" if device == "cuda" else "int8")

            logger.info(f"🎤 Running STT strictly on isolated vocals stem: {vocal_wav_path} (language={language or 'auto'})")
            transcribe_kwargs = {
                "beam_size": 5,
                "word_timestamps": True,
                "vad_filter": True,
                "vad_parameters": dict(min_silence_duration_ms=400),
                "condition_on_previous_text": False,
            }
            if language:
                transcribe_kwargs["language"] = language
                logger.info(f"Whisper transcription constrained to language: '{language}'")

            segments, info = self._whisper_model.transcribe(vocal_wav_path, **transcribe_kwargs)
            srt_path = DOWNLOAD_DIR / f"{song_id}_ai_karaoke.srt"

            written_lines = 0
            with open(srt_path, "w", encoding="utf-8") as f:
                idx = 1
                for seg in segments:
                    text = seg.text.strip()
                    if not text:
                        continue
                    start_str = self._format_srt_timestamp(seg.start)
                    end_str = self._format_srt_timestamp(seg.end)
                    f.write(f"{idx}\n{start_str} --> {end_str}\n{text}\n\n")
                    idx += 1
                    written_lines += 1

            if written_lines > 0:
                logger.info(f"AI subtitle transcription successful ({info.language}): {srt_path} ({written_lines} lines)")
                return str(srt_path)
            return None
        except Exception as e:
            logger.warning(f"AI subtitle generation skipped or failed: {e}")
            return None

    async def _find_or_extract_subtitles(self, song_id: str, vocal_path: str, title: str = "", artist: str = "") -> Optional[str]:
        """
        Locates downloaded YouTube subtitles or runs faster-whisper AI vocal transcription.
        Prioritizes the native song language (e.g. Thai subtitles for Thai songs).
        """
        target_lang = detect_song_language(title, artist)
        logger.info(f"Target language detected for '{title}': {target_lang or 'auto'}")

        # 1. Search for downloaded subtitle files (.srt, .vtt, .ass)
        candidates = (
            list(DOWNLOAD_DIR.glob(f"{song_id}.*.srt"))
            + list(DOWNLOAD_DIR.glob(f"{song_id}.*.vtt"))
            + list(DOWNLOAD_DIR.glob(f"{song_id}.*.ass"))
        )

        # Convert .vtt to .srt if found
        for non_srt in candidates:
            if non_srt.suffix.lower() in [".vtt", ".ass"]:
                out_srt = DOWNLOAD_DIR / f"{non_srt.stem}.srt"
                if not out_srt.exists():
                    cmd = ["ffmpeg", "-y", "-i", str(non_srt), str(out_srt)]
                    proc = await asyncio.create_subprocess_exec(
                        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
                    )
                    await proc.communicate()

        # All available .srt files for this song
        srt_files = list(DOWNLOAD_DIR.glob(f"{song_id}.*.srt"))
        if srt_files:
            # Language ranking function
            def srt_rank(f: Path) -> tuple:
                fname = f.name.lower()
                # If Thai song: prioritize Thai captions
                if target_lang == "th":
                    if any(k in fname for k in [".th.", ".tha.", "thai", "-th."]):
                        return (0, -os.path.getsize(f))
                    if any(k in fname for k in [".en.", "english", "-en."]):
                        return (3, -os.path.getsize(f))  # Strongly de-prioritize English for Thai songs
                    return (1, -os.path.getsize(f))
                elif target_lang == "ja":
                    if any(k in fname for k in [".ja.", ".jpn.", "japanese", "-ja."]):
                        return (0, -os.path.getsize(f))
                    return (1, -os.path.getsize(f))
                elif target_lang == "ko":
                    if any(k in fname for k in [".ko.", ".kor.", "korean", "-ko."]):
                        return (0, -os.path.getsize(f))
                    return (1, -os.path.getsize(f))
                elif target_lang == "zh":
                    if any(k in fname for k in [".zh.", ".chi.", "chinese", "-zh."]):
                        return (0, -os.path.getsize(f))
                    return (1, -os.path.getsize(f))
                else:
                    return (0, -os.path.getsize(f))

            srt_files.sort(key=srt_rank)
            top_srt = srt_files[0]
            top_name = top_srt.name.lower()

            # If it's a Thai song and only English subtitles were found on YouTube, skip and use AI Thai transcription
            if target_lang == "th" and any(k in top_name for k in [".en.", "english", "-en."]):
                logger.info(f"Only English YouTube captions found for Thai song. Falling back to AI Thai vocal transcription...")
            else:
                logger.info(f"Selected matching YouTube subtitle file: {top_srt}")
                return str(top_srt)

        # 2. Fallback: Run AI vocal transcription on isolated vocal stem constrained to target language
        if vocal_path and os.path.exists(vocal_path):
            logger.info(f"Running faster-whisper AI vocal transcription (language='{target_lang or 'auto'}')...")
            loop = asyncio.get_running_loop()
            ai_srt = await loop.run_in_executor(None, self._transcribe_vocals_to_srt, vocal_path, song_id, target_lang)
            return ai_srt
        return None

    async def _remux_dual_track(
        self,
        video_path: str,
        orig_audio_path: str,
        inst_audio_path: str,
        song_id: str,
        subtitle_path: Optional[str] = None,
    ) -> str:
        """
        Muxes original video with dual audio tracks and subtitles into an MKV container:
          - Video Stream: 0:v:0
          - Audio Stream 0 (aid 1): Original Stereo Audio (Guide Vocals)
          - Audio Stream 1 (aid 2): Separated Instrumental Track
          - Subtitle Stream (sid 1): Synchronized Karaoke Subtitles
        """
        mkv_output = str(REMUXED_DIR / f"{song_id}_karaoke.mkv")

        cmd = [
            "ffmpeg",
            "-y",
            "-i", video_path,
            "-i", orig_audio_path,
            "-i", inst_audio_path,
        ]

        has_sub = subtitle_path and os.path.exists(subtitle_path)
        if has_sub:
            cmd.extend(["-i", subtitle_path])

        cmd.extend([
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-map", "2:a:0",
        ])

        if has_sub:
            cmd.extend([
                "-map", "3:s:0",
                "-c:s", "srt",
                "-metadata:s:s:0", "title=Karaoke Subtitles",
                "-disposition:s:0", "default",
            ])

        cmd.extend([
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "320k",
            "-metadata:s:a:0", "title=Guide Vocals",
            "-metadata:s:a:0", "language=eng",
            "-metadata:s:a:1", "title=Instrumental (Karaoke)",
            "-metadata:s:a:1", "language=und",
            mkv_output,
        ])

        logger.info(f"Remuxing dual-track MKV container (subtitles: {has_sub}): {mkv_output}")
        proc = await asyncio.create_subprocess_exec(
            *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        stdout, stderr = await proc.communicate()

        if proc.returncode != 0 or not os.path.exists(mkv_output):
            logger.warning(f"Direct stream copy remux failed ({stderr.decode()}). Retrying with video re-encode...")
            cmd_reencode = [
                "ffmpeg",
                "-y",
                "-i", video_path,
                "-i", orig_audio_path,
                "-i", inst_audio_path,
            ]
            if has_sub:
                cmd_reencode.extend(["-i", subtitle_path])

            cmd_reencode.extend([
                "-map", "0:v:0?",
                "-map", "1:a:0",
                "-map", "2:a:0",
            ])
            if has_sub:
                cmd_reencode.extend([
                    "-map", "3:s:0?",
                    "-c:s", "srt",
                    "-metadata:s:s:0", "title=Karaoke Subtitles",
                    "-disposition:s:0", "default",
                ])

            cmd_reencode.extend([
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "20",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-b:a", "320k",
                "-metadata:s:a:0", "title=Guide Vocals",
                "-metadata:s:a:1", "title=Instrumental (Karaoke)",
                mkv_output,
            ])
            proc_re = await asyncio.create_subprocess_exec(
                *cmd_reencode, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )
            await proc_re.communicate()

        if not os.path.exists(mkv_output):
            raise RuntimeError(f"Failed to generate remuxed karaoke MKV: {mkv_output}")

        return mkv_output
