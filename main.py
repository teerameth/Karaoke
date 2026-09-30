import os
import sys
import json
import time
import socket
import asyncio
import logging
import threading
import subprocess
import shutil
import uuid
import ctypes
from typing import Dict, List, Optional, Set
from pathlib import Path

# Dynamic NVIDIA CUDA & cuDNN library preloader for Linux GPU acceleration
if sys.platform != "darwin":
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

from backend import probe_backend

import qrcode
import uvicorn
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect, HTTPException, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

import devices
from config import config
from library import library, make_cache_key
from scoring import ScoringEngine, MAX_SCORE
from worker import KaraokeWorker, SongItem, find_node_binary, find_ytdlp_binary, BASE_DIR, STORAGE_DIR, DOWNLOAD_DIR, REMUXED_DIR

# Configure Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("karaoke.main")

app = FastAPI(title="AI Karaoke Web App & Player")

# Both entry points (mobile remote "/" and TV display "/tv"), the startup banner and the
# join QR code are all derived from this, so changing it moves the whole app.
SERVER_HOST = os.environ.get("KARAOKE_HOST", "0.0.0.0")
SERVER_PORT = int(os.environ.get("KARAOKE_PORT", "8000"))

# Static & Templates setup
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"
QR_DIR = STATIC_DIR / "qr"
BIN_DIR = BASE_DIR / "bin"

STATIC_DIR.mkdir(exist_ok=True)
TEMPLATES_DIR.mkdir(exist_ok=True)
QR_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/storage", StaticFiles(directory=str(STORAGE_DIR)), name="storage")

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def get_local_ip() -> str:
    """Finds local LAN IP address of the host."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip


def generate_qr_code(server_url: str) -> str:
    """Generates QR code image pointing to server remote URL."""
    qr_path = QR_DIR / "remote_qr.png"
    qr = qrcode.QRCode(
        version=1,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=10,
        border=2,
    )
    qr.add_data(server_url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#070714", back_color="white")
    img.save(str(qr_path))
    return f"/static/qr/remote_qr.png"


def find_mpv_binary() -> Optional[str]:
    """Finds mpv executable from local wrapper or system path."""
    local_mpv = BIN_DIR / "mpv"
    if local_mpv.exists() and os.access(str(local_mpv), os.X_OK):
        return str(local_mpv)
    return shutil.which("mpv")


# --- MPV IPC Controller ---
class MPVController:
    """
    Drives the MPV player over its JSON IPC socket.

    The connection is kept open and reused: playback position is polled several times a
    second by the scoring engine, and opening a fresh Unix socket per property read adds
    up quickly. Responses are matched by request id so that MPV's asynchronous event
    stream cannot be mistaken for a command result.
    """

    def __init__(self, ipc_socket_path: str = "/tmp/mpv-karaoke.ipc"):
        self.ipc_path = ipc_socket_path
        self.process: Optional[subprocess.Popen] = None
        self.current_aid = 1  # 1 = Guide Vocals, 2 = Instrumental Track
        self.audio_mode = "guide"  # "guide" | "instrumental" | "lower"
        self.vocal_level = 50  # percentage 0..100 for "lower" vocal mode (50% default)
        self.sub_visibility = True
        self.last_spawn_time = 0
        self.current_volume = 100
        self.alive = False

        self._sock: Optional[socket.socket] = None
        self._sock_lock = threading.RLock()
        self._recv_buffer = b""
        self._request_id = 0

    # -- connection handling ---------------------------------------------

    def _disconnect(self):
        if self._sock:
            try:
                self._sock.close()
            except Exception:
                pass
        self._sock = None
        self._recv_buffer = b""

    def _ensure_connected(self) -> bool:
        if self._sock is not None:
            return True
        if not os.path.exists(self.ipc_path):
            return False
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(2.0)
            sock.connect(self.ipc_path)
            self._sock = sock
            self._recv_buffer = b""
            return True
        except Exception:
            self._disconnect()
            return False

    def _read_line(self) -> Optional[bytes]:
        while b"\n" not in self._recv_buffer:
            try:
                chunk = self._sock.recv(8192)
            except socket.timeout:
                return None
            except Exception:
                return None
            if not chunk:
                return None
            self._recv_buffer += chunk
        line, self._recv_buffer = self._recv_buffer.split(b"\n", 1)
        return line

    def send_command(self, command_list: list) -> Optional[dict]:
        """Sends a command to MPV and returns its reply (None when MPV is unreachable)."""
        with self._sock_lock:
            for attempt in (1, 2):  # one silent retry across a dropped socket
                if not self._ensure_connected():
                    self.alive = False
                    return None

                self._request_id += 1
                request_id = self._request_id
                payload = json.dumps({"command": command_list, "request_id": request_id}) + "\n"

                try:
                    self._sock.sendall(payload.encode("utf-8"))
                except Exception:
                    self._disconnect()
                    continue

                deadline = time.time() + 2.0
                while time.time() < deadline:
                    line = self._read_line()
                    if line is None:
                        self._disconnect()
                        break
                    if not line.strip():
                        continue
                    try:
                        message = json.loads(line.decode("utf-8"))
                    except Exception:
                        continue
                    if "event" in message:
                        continue  # asynchronous notification, not our reply
                    if message.get("request_id") == request_id:
                        self.alive = True
                        return message
                else:
                    self._disconnect()
                    break
            self.alive = False
            return None

    def ensure_mpv_running(self):
        """Spawns MPV player process with IPC server enabled if not already active."""
        now = time.time()
        mpv_bin = find_mpv_binary()
        if not mpv_bin:
            logger.warning("MPV executable not found. Please ensure mpv is installed.")
            return

        # Check if socket is active and responsive
        if os.path.exists(self.ipc_path):
            test_res = self.send_command(["get_property", "idle-active"])
            if test_res is not None:
                return

        # Clean stale socket
        self._disconnect()
        if os.path.exists(self.ipc_path):
            try:
                os.remove(self.ipc_path)
            except Exception:
                pass

        if now - self.last_spawn_time > 5.0:
            self.last_spawn_time = now
            logger.info(f"Spawning MPV player ({mpv_bin}) on primary display with karaoke subtitles...")

            env = os.environ.copy()
            if sys.platform != "darwin" and "DISPLAY" not in env:
                env["DISPLAY"] = ":0"

            cmd = [
                mpv_bin,
                "--idle=yes",
                "--hwdec=auto",
                f"--input-ipc-server={self.ipc_path}",
                "--fs",
                "--keep-open=yes",
                "--no-terminal",
                "--force-window=yes",
                "--title=AI Karaoke Player",
                "--volume=100",
                "--sub-auto=fuzzy",
                "--sub-visibility=yes",
                "--sub-font=sans-serif",
                "--sub-font-size=44",
                "--sub-bold=yes",
                "--sub-color=#FFE600",
                "--sub-border-color=#000000",
                "--sub-border-size=3.5",
                "--sub-shadow-offset=2",
                "--sub-pos=92",
                "--sub-margin-y=40",
                # OSD styling for the live score overlay drawn on top of the video
                "--osd-font=sans-serif",
                "--osd-font-size=30",
                "--osd-bold=yes",
                "--osd-border-size=2.5",
                "--osd-align-x=right",
                "--osd-align-y=top",
                "--osd-margin-x=40",
                "--osd-margin-y=30",
            ]

            output_device = config.get("audio_output_device", "")
            if output_device:
                cmd.append(f"--audio-device={output_device}")

            try:
                self.process = subprocess.Popen(cmd, env=env)
                time.sleep(1.0)
            except Exception as e:
                logger.error(f"Failed to spawn mpv process: {e}")

    # -- playback --------------------------------------------------------

    def load_file(self, file_path: str):
        logger.info(f"MPV loading file: {file_path}")
        self.send_command(["loadfile", file_path, "replace"])
        time.sleep(0.2)
        self.apply_audio_mode()
        self.set_subtitles(on=self.sub_visibility)

    def play(self):
        self.send_command(["set_property", "pause", False])

    def pause(self):
        self.send_command(["set_property", "pause", True])

    def toggle_pause(self):
        self.send_command(["cycle", "pause"])

    def stop(self):
        self.send_command(["stop"])

    def restart(self):
        self.send_command(["seek", 0, "absolute"])
        self.play()

    def seek(self, seconds: float, absolute: bool = False):
        mode = "absolute" if absolute else "relative"
        self.send_command(["seek", seconds, mode])

    def set_volume(self, volume: int):
        self.current_volume = max(0, min(100, volume))
        self.send_command(["set_property", "volume", self.current_volume])

    def show_osd(self, text: str, duration_ms: int = 900):
        """Draws a short message over the video (used for the live score readout)."""
        self.send_command(["show-text", text, duration_ms])

    def get_time_pos(self) -> Optional[float]:
        """Current playback position in seconds, or None when nothing is playing."""
        res = self.send_command(["get_property", "time-pos"])
        if res and res.get("data") is not None:
            paused = self.send_command(["get_property", "pause"])
            if paused and paused.get("data") is True:
                return None
            return float(res["data"])
        return None

    # -- audio routing ---------------------------------------------------

    def get_audio_device_list(self) -> Optional[list]:
        res = self.send_command(["get_property", "audio-device-list"])
        return res.get("data") if res else None

    def set_audio_device(self, device_name: str) -> bool:
        """Switches the physical output device without interrupting playback."""
        target = device_name or "auto"
        res = self.send_command(["set_property", "audio-device", target])
        ok = bool(res and res.get("error") == "success")
        logger.info(f"MPV IPC: Audio output device -> {target} ({'ok' if ok else 'failed'})")
        return ok

    def get_audio_device(self) -> str:
        res = self.send_command(["get_property", "audio-device"])
        return res.get("data", "") if res else ""

    # -- audio mode ------------------------------------------------------

    def apply_audio_mode(self):
        """Applies current audio mode (guide, instrumental, or lower vocal mix) to MPV with loudness compensation."""
        if self.audio_mode == "guide":
            self.current_aid = 1
            r_l = self.send_command(["set_property", "lavfi-complex", ""])
            r_a = self.send_command(["set_property", "aid", 1])
            logger.info(f"MPV IPC: Audio mode -> Full Vocal Guide (aid 1) [lavfi={r_l}, aid={r_a}]")
        elif self.audio_mode == "instrumental":
            self.current_aid = 2
            # Apply +3.2dB (1.45x) gain compensation so non-vocal instrumental loudness matches the original commercial mix
            self.send_command(["set_property", "lavfi-complex", "[aid2]volume=1.45[ao]"])
            logger.info("MPV IPC: Audio mode -> Karaoke Instrumental (aid 2 + gain-compensated)")
        elif self.audio_mode == "lower":
            vocal_pct = max(0, min(100, int(self.vocal_level)))
            w1 = vocal_pct / 100.0
            w2 = (1.0 - w1) * 1.45  # Compensate instrumental loudness loss
            lavfi = f"[aid1]volume={w1:.2f}[a1];[aid2]volume={w2:.2f}[a2];[a1][a2]amix=inputs=2:normalize=0[ao]"
            self.send_command(["set_property", "lavfi-complex", lavfi])
            logger.info(f"MPV IPC: Audio mode -> Lower Vocal ({vocal_pct}%) [w1={w1:.2f}, w2={w2:.2f}]")

    def set_audio_mode(self, mode: str, vocal_level: Optional[int] = None):
        if mode in ["guide", "instrumental", "lower"]:
            self.audio_mode = mode
        if vocal_level is not None:
            self.vocal_level = max(0, min(100, int(vocal_level)))
        self.apply_audio_mode()

    def set_vocal_level(self, level: int):
        self.vocal_level = max(0, min(100, int(level)))
        if self.audio_mode == "lower":
            self.apply_audio_mode()

    def set_vocal_guide(self, on: bool):
        self.set_audio_mode("guide" if on else "instrumental")

    def cycle_audio_mode(self):
        """Cycles guide -> lower -> instrumental -> guide."""
        order = {"guide": "lower", "lower": "instrumental", "instrumental": "guide"}
        self.set_audio_mode(order.get(self.audio_mode, "guide"))

    # -- subtitles -------------------------------------------------------

    def toggle_subtitles(self):
        self.sub_visibility = not self.sub_visibility
        logger.info(f"MPV IPC: Toggling subtitle visibility -> {self.sub_visibility}")
        return self.send_command(["set_property", "sub-visibility", "yes" if self.sub_visibility else "no"])

    def set_subtitles(self, on: bool):
        self.sub_visibility = on
        logger.info(f"MPV IPC: Setting subtitle visibility -> {self.sub_visibility}")
        return self.send_command(["set_property", "sub-visibility", "yes" if on else "no"])

    # -- status ----------------------------------------------------------

    def get_status(self) -> dict:
        """Query MPV player status. `responding` reports whether MPV answered at all."""
        time_pos = self.send_command(["get_property", "time-pos"])
        responding = time_pos is not None
        duration = self.send_command(["get_property", "duration"])
        paused = self.send_command(["get_property", "pause"])
        idle = self.send_command(["get_property", "idle-active"])
        eof = self.send_command(["get_property", "eof-reached"])
        aid = self.send_command(["get_property", "aid"])
        vol = self.send_command(["get_property", "volume"])
        sub_vis = self.send_command(["get_property", "sub-visibility"])

        return {
            "time_pos": time_pos.get("data", 0) if time_pos and time_pos.get("data") is not None else 0,
            "duration": duration.get("data", 0) if duration and duration.get("data") is not None else 0,
            "paused": paused.get("data", True) if paused and paused.get("data") is not None else True,
            "idle": idle.get("data", True) if idle and idle.get("data") is not None else True,
            "eof_reached": eof.get("data", False) if eof and eof.get("data") is not None else False,
            "aid": aid.get("data", self.current_aid) if aid and aid.get("data") is not None else self.current_aid,
            "volume": vol.get("data", self.current_volume) if vol and vol.get("data") is not None else self.current_volume,
            "audio_mode": self.audio_mode,
            "vocal_level": self.vocal_level,
            "vocal_guide_on": (self.audio_mode == "guide"),
            "sub_visibility": (sub_vis.get("data") in [True, "yes"] if sub_vis and "data" in sub_vis else self.sub_visibility),
            "responding": responding,
            "audio_device": config.get("audio_output_device", ""),
        }


mpv_player = MPVController()
worker = KaraokeWorker()
scorer = ScoringEngine(config, mpv_player.get_time_pos)


# --- Connection & WebSocket Manager ---
class ConnectionManager:
    def __init__(self):
        self.active_connections: Set[WebSocket] = set()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.add(websocket)
        logger.info(f"WebSocket client connected. Total clients: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        self.active_connections.discard(websocket)
        logger.info(f"WebSocket client disconnected. Remaining: {len(self.active_connections)}")

    async def broadcast(self, message: dict):
        if not self.active_connections:
            return
        dead_sockets = set()
        for connection in list(self.active_connections):
            try:
                await connection.send_json(message)
            except Exception:
                dead_sockets.add(connection)
        for dead in dead_sockets:
            self.active_connections.discard(dead)


manager = ConnectionManager()


async def broadcast_state():
    """Broadcasts combined queue and player state to all connected WebSockets."""
    payload = {
        "type": "STATE_UPDATE",
        "queue": worker.get_queue_data(),
        "current_song": worker.current_song.to_dict() if worker.current_song else None,
        "player": mpv_player.get_status(),
        "active_clients": len(manager.active_connections),
    }
    await manager.broadcast(payload)


worker.set_broadcast_callback(broadcast_state)


# --- Playback coordination (shared by REST, WebSocket and the auto-advance loop) ---

_playback_started_at = 0.0
PLAYBACK_GRACE_SEC = 3.0  # ignore "idle/eof" right after loading a file


def start_playback(song: SongItem):
    """Loads a song into MPV and opens a scoring session for its singer."""
    global _playback_started_at

    if worker.current_song and worker.current_song.id != song.id:
        if worker.current_song.status == "PLAYING":
            worker.current_song.status = "READY"
        finish_scoring(record=True)

    worker.current_song = song
    song.status = "PLAYING"
    _playback_started_at = time.time()

    mpv_player.load_file(song.remuxed_mkv_path)
    mpv_player.play()

    if song.cache_key:
        library.mark_played(song.cache_key)

    scorer.start_song(
        song_id=song.id,
        cache_key=song.cache_key,
        title=song.title,
        singer=song.requested_by,
        pitch_path=song.pitch_path,
    )


_pending_results: List[dict] = []


def finish_scoring(record: bool = True):
    """Closes the scoring session and stores the scorecard for broadcasting."""
    result = scorer.end_song(record=record)
    if not result:
        return None
    if result.get("cache_key"):
        result["is_high_score"] = library.record_score(
            result["cache_key"], result["score"], result["singer"]
        )
    _pending_results.append(result)
    return result


async def flush_score_results():
    while _pending_results:
        result = _pending_results.pop(0)
        await manager.broadcast({"type": "SCORE_RESULT", "result": result})


def advance_to_next_ready() -> Optional[SongItem]:
    next_song = worker.get_next_ready_song()
    if next_song:
        start_playback(next_song)
    return next_song


# --- Background Task: MPV Event / Auto-play Monitor ---
async def mpv_monitor_loop():
    """Monitors MPV playback and auto-advances queue when track ends or when idle with ready tracks."""
    while True:
        try:
            await asyncio.sleep(1.0)
            mpv_player.ensure_mpv_running()
            status = mpv_player.get_status()

            # Never advance the queue on a dead player: when MPV is not answering, every
            # property read falls back to "idle", which would silently drain the queue.
            if not status.get("responding"):
                await broadcast_state()
                continue

            within_grace = (time.time() - _playback_started_at) < PLAYBACK_GRACE_SEC
            finished = status.get("eof_reached") or status.get("idle")

            # Case 1: Current song finished playing (EOF reached or MPV became idle)
            if worker.current_song and finished and not within_grace:
                logger.info(f"Playback finished for: {worker.current_song.title}")
                finish_scoring(record=True)
                worker.current_song.status = "COMPLETED"
                worker.remove_song(worker.current_song.id)
                worker.current_song = None
                await flush_score_results()
                await broadcast_state()

            # Case 2: No song playing and MPV is idle -> auto-start next READY song
            if not worker.current_song and status.get("idle"):
                next_song = worker.get_next_ready_song()
                if next_song:
                    logger.info(f"Auto-playing ready song: {next_song.title}")
                    start_playback(next_song)
                    await broadcast_state()
            else:
                # Actively playing track, periodic telemetry broadcast
                if worker.current_song and worker.current_song.status == "PLAYING":
                    await broadcast_state()

        except Exception as e:
            logger.error(f"Error in mpv monitor loop: {e}")


async def score_broadcast_loop():
    """Pushes live scoring telemetry at ~10 Hz on its own lightweight message type."""
    last_osd = 0.0
    while True:
        try:
            await asyncio.sleep(0.1)
            snapshot = scorer.snapshot()
            if not (snapshot.get("active") or snapshot.get("capturing")):
                await asyncio.sleep(0.4)
                continue

            await manager.broadcast({"type": "SCORE_UPDATE", "score": snapshot})
            await flush_score_results()

            # MPV runs fullscreen on top of the TV page, so the score is also drawn
            # straight onto the video through MPV's own OSD.
            now = time.time()
            if snapshot.get("active") and config.get("score_osd", True) and now - last_osd >= 0.25:
                last_osd = now
                judgement = snapshot.get("judgement") or ""
                combo = snapshot.get("combo") or 0
                line = f"{snapshot['score']:,}  {snapshot.get('grade', '')}"
                if judgement:
                    line += f"\n{judgement}"
                if combo > 25:
                    line += f"  x{combo}"
                mpv_player.show_osd(line, 600)

        except Exception as e:
            logger.error(f"Error in score broadcast loop: {e}")
            await asyncio.sleep(1.0)


@app.on_event("startup")
async def startup_event():
    mpv_player.ensure_mpv_running()
    if config.get("audio_output_device"):
        mpv_player.set_audio_device(config.get("audio_output_device"))
    asyncio.create_task(mpv_monitor_loop())
    asyncio.create_task(score_broadcast_loop())


@app.on_event("shutdown")
async def shutdown_event():
    scorer.stop_capture()


# --- REST API Endpoints ---

@app.get("/", response_class=HTMLResponse)
async def get_mobile_remote(request: Request):
    local_ip = get_local_ip()
    remote_url = f"http://{local_ip}:{SERVER_PORT}/"
    qr_img_url = generate_qr_code(remote_url)
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"local_ip": local_ip, "remote_url": remote_url, "qr_code_url": qr_img_url},
    )


@app.get("/tv", response_class=HTMLResponse)
async def get_tv_splash(request: Request):
    local_ip = get_local_ip()
    remote_url = f"http://{local_ip}:{SERVER_PORT}/"
    qr_img_url = generate_qr_code(remote_url)
    backend_info = probe_backend()
    if backend_info["detected_backend"] == "CoreML":
        hardware_title = f"Apple Silicon ({backend_info['machine']}) • CoreML Instrumental Separation & MPV Player"
        hardware_badge = "Apple CoreML / MPS Engine"
    elif backend_info["detected_backend"] == "CUDA":
        hardware_title = "NVIDIA RTX GPU • CUDA Instrumental Separation & MPV Player"
        hardware_badge = "NVIDIA CUDA 12.x / 13.x"
    else:
        hardware_title = f"CPU Mode ({backend_info['machine']}) • AI Instrumental Separation & MPV Player"
        hardware_badge = f"CPU Engine ({backend_info['machine']})"

    return templates.TemplateResponse(
        request=request,
        name="tv.html",
        context={
            "local_ip": local_ip,
            "remote_url": remote_url,
            "qr_code_url": qr_img_url,
            "hardware_title": hardware_title,
            "hardware_badge": hardware_badge,
        },
    )


@app.get("/api/search")
async def search_youtube(q: str):
    """Searches YouTube prioritizing Official MV & Karaoke video versions."""
    if not q or len(q.strip()) == 0:
        return []

    query = q.strip()
    ytdlp_bin = find_ytdlp_binary()
    node_bin = find_node_binary()

    # Smart query refinement: If user didn't specify MV or Karaoke, search for MV as well
    q_lower = query.lower()
    queries_to_run = []
    if any(kw in q_lower for kw in ["mv", "karaoke", "official video", "official mv", "คาราโอเกะ"]):
        queries_to_run.append((query, 10))
    else:
        # Query 1: Official MV version (prioritized)
        queries_to_run.append((f"{query} Official MV", 6))
        # Query 2: Direct query
        queries_to_run.append((query, 6))

    results_map = {}

    for search_q, count in queries_to_run:
        cmd = [
            ytdlp_bin,
            "--dump-json",
            "--flat-playlist",
            "--extractor-args", "youtube:player_client=android,web,ios",
            "--default-search", f"ytsearch{count}",
        ]

        if node_bin:
            cmd.extend(["--js-runtimes", f"node:{node_bin}"])
            env = os.environ.copy()
            node_dir = str(Path(node_bin).parent)
            env["PATH"] = f"{node_dir}:{env.get('PATH', '')}"
        else:
            env = os.environ.copy()

        cmd.append(search_q)

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, env=env
            )
            stdout, _ = await proc.communicate()

            if proc.returncode == 0:
                for line in stdout.decode("utf-8").strip().split("\n"):
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        vid_id = data.get("id")
                        if not vid_id or vid_id in results_map:
                            continue

                        title = data.get("title", "Unknown Song")
                        duration_secs = int(data.get("duration") or 0)
                        mins, secs = divmod(duration_secs, 60)
                        dur_str = f"{mins:02d}:{secs:02d}"
                        title_lower = title.lower()

                        # Classify video type & badge
                        badge = "Video"
                        score = 50
                        if any(k in title_lower for k in ["official music video", "official mv", "[mv]", "(mv)", "official video"]):
                            badge = "OFFICIAL MV"
                            score = 100
                        elif any(k in title_lower for k in ["karaoke", "คาราโอเกะ"]):
                            badge = "KARAOKE MV"
                            score = 90
                        elif any(k in title_lower for k in ["lyrics", "lyric video"]):
                            badge = "LYRIC VIDEO"
                            score = 70
                        elif any(k in title_lower for k in ["official audio", "audio only"]):
                            badge = "OFFICIAL AUDIO"
                            score = 40

                        url = data.get("webpage_url") or f"https://www.youtube.com/watch?v={vid_id}"
                        cache_key = make_cache_key("youtube", url)
                        cached_entry = library.get_ready(cache_key)

                        results_map[vid_id] = {
                            "id": vid_id,
                            "title": title,
                            "artist": data.get("uploader", "YouTube"),
                            "url": url,
                            "thumbnail": data.get("thumbnail") or f"https://i.ytimg.com/vi/{vid_id}/hqdefault.jpg",
                            "duration": dur_str,
                            "badge": badge,
                            # Tell the UI this one is already processed and will start instantly
                            "cached": bool(cached_entry),
                            "_score": score + (25 if cached_entry else 0),
                        }
                    except Exception:
                        continue
        except Exception as e:
            logger.error(f"Search query '{search_q}' failed: {e}")

    # Sort by priority score (cached and Official MVs first)
    sorted_results = sorted(results_map.values(), key=lambda x: x["_score"], reverse=True)
    for item in sorted_results:
        item.pop("_score", None)

    return sorted_results[:12]


@app.get("/api/queue")
async def get_queue():
    return {
        "queue": worker.get_queue_data(),
        "current_song": worker.current_song.to_dict() if worker.current_song else None,
        "player": mpv_player.get_status(),
        "active_clients": len(manager.active_connections),
    }


@app.post("/api/queue/add")
async def add_to_queue(payload: dict):
    title = payload.get("title", "Karaoke Track")
    artist = payload.get("artist", "YouTube")
    source_url = payload.get("url", "")
    source_type = payload.get("source_type", "youtube")
    thumbnail = payload.get("thumbnail", "")
    duration = payload.get("duration", "00:00")
    requested_by = payload.get("requested_by", "Mobile Singer")

    if not source_url:
        raise HTTPException(status_code=400, detail="Missing source URL")

    song_id = str(uuid.uuid4())[:8]
    song = SongItem(
        song_id=song_id,
        title=title,
        artist=artist,
        source_type=source_type,
        source_url=source_url,
        thumbnail=thumbnail,
        duration=duration,
        requested_by=requested_by,
    )
    worker.add_song(song)
    await broadcast_state()
    return {"status": "ok", "song": song.to_dict(), "cached": song.from_cache}


@app.post("/api/queue/upload")
async def upload_local_file(file: UploadFile = File(...), requested_by: str = Form("Mobile Singer")):
    song_id = str(uuid.uuid4())[:8]
    ext = file.filename.split(".")[-1] if "." in file.filename else "mp4"
    dest_path = DOWNLOAD_DIR / f"upload_{song_id}.{ext}"

    with open(dest_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    cache_key = make_cache_key("file", str(dest_path))
    song = SongItem(
        song_id=song_id,
        title=file.filename.rsplit(".", 1)[0],
        artist="Local Upload",
        source_type="file",
        source_url=str(dest_path),
        thumbnail="",
        duration="Local",
        requested_by=requested_by,
        cache_key=cache_key,
    )
    worker.add_song(song)
    await broadcast_state()
    return {"status": "ok", "song": song.to_dict(), "cached": song.from_cache}


@app.delete("/api/queue/{song_id}")
async def remove_from_queue(song_id: str):
    if worker.current_song and worker.current_song.id == song_id:
        finish_scoring(record=True)
        worker.current_song = None
        mpv_player.stop()
    success = worker.remove_song(song_id)
    if success:
        await flush_score_results()
        await broadcast_state()
        return {"status": "ok"}
    raise HTTPException(status_code=404, detail="Song not found in queue")


@app.post("/api/queue/bump/{song_id}")
async def bump_song_to_top(song_id: str):
    success = worker.bump_song(song_id)
    if success:
        await broadcast_state()
        return {"status": "ok"}
    raise HTTPException(status_code=404, detail="Song not found in queue")


@app.post("/api/queue/retry/{song_id}")
async def retry_queued_song(song_id: str):
    success = worker.retry_song(song_id)
    if success:
        await broadcast_state()
        return {"status": "ok"}
    raise HTTPException(status_code=404, detail="Song not found in queue")


@app.post("/api/queue/skip")
async def skip_song():
    logger.info("Skip song command received.")
    if worker.current_song:
        finish_scoring(record=True)
        worker.current_song.status = "COMPLETED"
        worker.remove_song(worker.current_song.id)
        worker.current_song = None

    if not advance_to_next_ready():
        mpv_player.stop()

    await flush_score_results()
    await broadcast_state()
    return {"status": "ok"}


@app.post("/api/player/play/{song_id}")
async def play_specific_song(song_id: str):
    """Directly loads and starts playback of a specific ready song."""
    target = None
    for song in worker.queue:
        if song.id == song_id:
            target = song
            break
    if not target:
        raise HTTPException(status_code=404, detail="Song not found in queue")
    if target.status not in ("READY", "PLAYING"):
        raise HTTPException(status_code=400, detail=f"Song is not ready yet (status: {target.status})")

    logger.info(f"Direct play command for song: {target.title} ({target.id})")
    start_playback(target)
    await flush_score_results()
    await broadcast_state()
    return {"status": "ok", "song": target.to_dict()}


async def apply_player_action(action: str, payload: dict) -> dict:
    """
    Single implementation of every transport/audio command, shared by the REST endpoint
    and the WebSocket handler so the two can never drift apart.
    """
    value = payload.get("value")

    if action in ("play", "toggle_pause"):
        if not worker.current_song:
            if advance_to_next_ready():
                await broadcast_state()
                return {"status": "ok", "player": mpv_player.get_status()}
        if action == "play":
            mpv_player.play()
        else:
            mpv_player.toggle_pause()

    elif action == "pause":
        mpv_player.pause()

    elif action == "play_song":
        song_id = payload.get("song_id")
        if song_id:
            await play_specific_song(song_id)
            return {"status": "ok", "player": mpv_player.get_status()}

    elif action == "skip":
        await skip_song()
        return {"status": "ok", "player": mpv_player.get_status()}

    elif action == "restart":
        mpv_player.restart()

    elif action == "seek":
        try:
            mpv_player.seek(float(value), absolute=True)
        except (TypeError, ValueError):
            pass

    elif action == "volume":
        try:
            mpv_player.set_volume(int(value))
        except (TypeError, ValueError):
            pass

    elif action == "set_audio_mode":
        mode = payload.get("mode") or value or "guide"
        mpv_player.set_audio_mode(mode, payload.get("vocal_level"))

    elif action == "set_vocal_level":
        try:
            mpv_player.set_vocal_level(int(payload.get("level") or value or 50))
        except (TypeError, ValueError):
            pass

    elif action == "toggle_vocal_guide":
        mpv_player.cycle_audio_mode()

    elif action == "set_vocal_guide":
        mpv_player.set_vocal_guide(on=value in [True, "on", 1, "1"])

    elif action == "toggle_subtitles":
        mpv_player.toggle_subtitles()

    elif action == "set_subtitles":
        mpv_player.set_subtitles(on=value in [True, "on", 1, "1"])

    else:
        return {"status": "unknown_action", "action": action}

    await broadcast_state()
    return {"status": "ok", "player": mpv_player.get_status()}


@app.post("/api/player/control")
async def player_control(payload: dict):
    action = payload.get("action")
    return await apply_player_action(action, payload)


# --- Song Library / Cache Management ---

@app.get("/api/library")
async def get_library(q: str = ""):
    """Browsable list of every cached song plus reclaimable disk usage."""
    entries = [e.to_api_dict() for e in library.all_entries()]
    if q:
        needle = q.strip().lower()
        entries = [e for e in entries
                   if needle in (e.get("title", "") or "").lower()
                   or needle in (e.get("artist", "") or "").lower()]
    for entry in entries:
        entry["queued"] = worker.queue_contains_key(entry["key"])
    return {
        "entries": entries,
        "stats": library.stats(),
        "orphans": library.orphan_groups(),
    }


@app.post("/api/library/{key}/queue")
async def queue_from_library(key: str, payload: dict = None):
    """Re-queues a cached song instantly (no download, no AI separation)."""
    requested_by = (payload or {}).get("requested_by", "Guest Singer")
    song = worker.queue_cached_song(key, requested_by)
    if not song:
        raise HTTPException(status_code=404, detail="Song is not in the cache any more")
    await broadcast_state()
    return {"status": "ok", "song": song.to_dict()}


@app.delete("/api/library/{key}")
async def delete_library_entry(key: str):
    """Deletes a cached song and every file belonging to it."""
    if worker.current_song and worker.current_song.cache_key == key:
        raise HTTPException(status_code=409, detail="Cannot delete the song that is currently playing")

    for song in list(worker.queue):
        if song.cache_key == key:
            worker.remove_song(song.id)

    result = library.delete(key)
    await broadcast_state()
    return {"status": "ok", **result}


@app.post("/api/library/{key}/prune")
async def prune_library_entry(key: str):
    """Frees the intermediate working files of a cached song, keeping it playable."""
    freed = library.prune_intermediates(key)
    return {"status": "ok", "freed_bytes": freed}


@app.post("/api/library/purge-orphans")
async def purge_orphans():
    """Removes storage files that no cached song claims (leftovers from earlier runs)."""
    result = library.delete_orphans()
    return {"status": "ok", **result}


@app.get("/api/pitch/{song_id}")
async def get_pitch_track(song_id: str):
    """Serves the reference note track so the TV can draw the pitch ribbon."""
    song = None
    if worker.current_song and worker.current_song.id == song_id:
        song = worker.current_song
    else:
        for item in worker.queue:
            if item.id == song_id:
                song = item
                break
    if not song or not song.pitch_path or not os.path.exists(song.pitch_path):
        raise HTTPException(status_code=404, detail="No pitch reference for this song")
    return FileResponse(song.pitch_path, media_type="application/json")


# --- Audio Devices & Settings ---

@app.get("/api/devices")
async def get_audio_devices():
    return {
        "inputs": devices.list_input_devices(),
        "outputs": devices.list_output_devices(mpv_player.get_audio_device_list),
        "settings": config.to_dict(),
        "mpv_current_output": mpv_player.get_audio_device(),
        "scoring": scorer.snapshot(),
        "backend": probe_backend(),
    }


@app.post("/api/devices")
async def set_audio_devices(payload: dict):
    """Applies an output and/or input device selection immediately."""
    changed = {}

    if "audio_output_device" in payload:
        device_name = payload.get("audio_output_device") or ""
        config.set("audio_output_device", device_name)
        mpv_player.set_audio_device(device_name)
        changed["audio_output_device"] = device_name

    if "audio_input_device" in payload or "audio_input_backend" in payload:
        device_id = payload.get("audio_input_device", config.get("audio_input_device", ""))
        default_backend = "avfoundation" if sys.platform == "darwin" else "pulse"
        backend = payload.get("audio_input_backend") or default_backend
        if sys.platform == "darwin" and backend in ("pulse", "alsa"):
            logger.info(
                f"Audio input backend '{backend}' not supported on macOS. "
                "Returning to system default microphone ('avfoundation')."
            )
            backend = "avfoundation"
            device_id = ""
        config.update({"audio_input_device": device_id, "audio_input_backend": backend})
        changed["audio_input_device"] = device_id
        changed["audio_input_backend"] = backend
        # Reopen the capture stream on the newly chosen microphone
        scorer.restart_capture()

    await broadcast_state()
    return {"status": "ok", "changed": changed, "settings": config.to_dict()}


@app.get("/api/settings")
async def get_settings():
    return {"settings": config.to_dict(), "scoring": scorer.snapshot()}


@app.post("/api/settings")
async def update_settings(payload: dict):
    config.update(payload)
    if "scoring_enabled" in payload and not payload["scoring_enabled"]:
        scorer.end_song(record=False)
        scorer.stop_capture()
    if "mic_gain" in payload or "audio_input_device" in payload:
        scorer.restart_capture()
    return {"status": "ok", "settings": config.to_dict()}


@app.get("/api/score")
async def get_score():
    return {"score": scorer.snapshot(), "last_result": scorer.last_result}


@app.post("/api/score/mic-monitor")
async def toggle_mic_monitor(payload: dict):
    """Starts/stops microphone capture on its own, for level metering in Settings."""
    on = payload.get("on", True)
    if on:
        started = scorer.start_capture()
        await asyncio.sleep(0.6)  # let ffmpeg open the device so errors surface here
        return {"status": "ok" if started else "disabled", "scoring": scorer.snapshot()}
    if not scorer.session:
        scorer.stop_capture()
    return {"status": "ok", "scoring": scorer.snapshot()}


# --- WebSocket Endpoint ---
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    # Immediately send initial state
    await websocket.send_json(
        {
            "type": "INITIAL_STATE",
            "queue": worker.get_queue_data(),
            "current_song": worker.current_song.to_dict() if worker.current_song else None,
            "player": mpv_player.get_status(),
            "score": scorer.snapshot(),
            "active_clients": len(manager.active_connections),
        }
    )

    try:
        while True:
            data = await websocket.receive_json()
            action = data.get("action")

            if action == "ping":
                await websocket.send_json({"type": "PONG"})
                continue

            await apply_player_action(action, data)

    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"WebSocket communication error: {e}")
        manager.disconnect(websocket)


if __name__ == "__main__":
    host_ip = get_local_ip()
    backend_info = probe_backend()
    label = backend_info.get("device_label", "CPU Mode")
    print(f"\n=======================================================")
    print(f"   🎤 AI Karaoke Web App & Player")
    print(f"   ⚡ Acceleration      : {label}")
    print(f"   📱 Mobile Remote UI : http://{host_ip}:{SERVER_PORT}/")
    print(f"   📺 TV Splash Display : http://{host_ip}:{SERVER_PORT}/tv")
    print(f"=======================================================\n")
    uvicorn.run("main:app", host=SERVER_HOST, port=SERVER_PORT, reload=False)
