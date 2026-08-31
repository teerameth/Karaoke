import os
import sys
import json
import time
import socket
import asyncio
import logging
import subprocess
import shutil
import uuid
import ctypes
from typing import Dict, List, Optional, Set
from pathlib import Path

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

import qrcode
import uvicorn
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect, HTTPException, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from worker import KaraokeWorker, SongItem, find_node_binary, find_ytdlp_binary, BASE_DIR, STORAGE_DIR, DOWNLOAD_DIR, REMUXED_DIR

# Configure Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("karaoke.main")

app = FastAPI(title="AI Karaoke Web App & Player")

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
    def __init__(self, ipc_socket_path: str = "/tmp/mpv-karaoke.ipc"):
        self.ipc_path = ipc_socket_path
        self.process: Optional[subprocess.Popen] = None
        self.current_aid = 1  # 1 = Guide Vocals, 2 = Instrumental Track
        self.audio_mode = "guide"  # "guide" | "instrumental" | "lower"
        self.vocal_level = 50  # percentage 0..100 for "lower" vocal mode (50% default)
        self.sub_visibility = True
        self.last_spawn_time = 0
        self.current_volume = 100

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
        if os.path.exists(self.ipc_path):
            try:
                os.remove(self.ipc_path)
            except Exception:
                pass

        if now - self.last_spawn_time > 5.0:
            self.last_spawn_time = now
            logger.info(f"Spawning MPV player ({mpv_bin}) on primary display with karaoke subtitles...")

            env = os.environ.copy()
            if "DISPLAY" not in env:
                env["DISPLAY"] = ":0"

            cmd = [
                mpv_bin,
                "--idle=yes",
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
            ]
            try:
                self.process = subprocess.Popen(cmd, env=env)
                time.sleep(1.0)
            except Exception as e:
                logger.error(f"Failed to spawn mpv process: {e}")

    def send_command(self, command_list: list) -> Optional[dict]:
        """Sends JSON command list to MPV IPC socket."""
        if not os.path.exists(self.ipc_path):
            return None

        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(1.5)
            sock.connect(self.ipc_path)
            message = json.dumps({"command": command_list}) + "\n"
            sock.sendall(message.encode("utf-8"))

            response_data = sock.recv(4096)
            sock.close()
            if response_data:
                return json.loads(response_data.decode("utf-8"))
        except Exception:
            pass
        return None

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

    def restart(self):
        self.send_command(["seek", 0, "absolute"])
        self.play()

    def seek(self, seconds: float, absolute: bool = False):
        mode = "absolute" if absolute else "relative"
        self.send_command(["seek", seconds, mode])

    def set_volume(self, volume: int):
        self.current_volume = max(0, min(100, volume))
        self.send_command(["set_property", "volume", self.current_volume])

    def apply_audio_mode(self):
        """Applies current audio mode (guide, instrumental, or lower vocal mix) to MPV with loudness compensation."""
        if self.audio_mode == "guide":
            self.current_aid = 1
            self.send_command(["set_property", "lavfi-complex", ""])
            self.send_command(["set_property", "aid", 1])
            logger.info("MPV IPC: Audio mode -> Full Vocal Guide (aid 1)")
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

    def toggle_subtitles(self):
        self.sub_visibility = not self.sub_visibility
        logger.info(f"MPV IPC: Toggling subtitle visibility -> {self.sub_visibility}")
        return self.send_command(["set_property", "sub-visibility", "yes" if self.sub_visibility else "no"])

    def set_subtitles(self, on: bool):
        self.sub_visibility = on
        logger.info(f"MPV IPC: Setting subtitle visibility -> {self.sub_visibility}")
        return self.send_command(["set_property", "sub-visibility", "yes" if on else "no"])

    def get_status(self) -> dict:
        """Query MPV player status."""
        time_pos = self.send_command(["get_property", "time-pos"])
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
        }


mpv_player = MPVController()
worker = KaraokeWorker()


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
    player_status = mpv_player.get_status()
    payload = {
        "type": "STATE_UPDATE",
        "queue": worker.get_queue_data(),
        "current_song": worker.current_song.to_dict() if worker.current_song else None,
        "player": player_status,
        "active_clients": len(manager.active_connections),
    }
    await manager.broadcast(payload)


worker.set_broadcast_callback(broadcast_state)


# --- Background Task: MPV Event / Auto-play Monitor ---
async def mpv_monitor_loop():
    """Monitors MPV playback and auto-advances queue when track ends or when idle with ready tracks."""
    while True:
        try:
            await asyncio.sleep(1.0)
            mpv_player.ensure_mpv_running()
            status = mpv_player.get_status()

            # Case 1: Current song finished playing (EOF reached or MPV became idle)
            if worker.current_song and (status.get("eof_reached") or status.get("idle")):
                logger.info(f"Playback finished for: {worker.current_song.title}")
                worker.current_song.status = "COMPLETED"
                worker.remove_song(worker.current_song.id)
                worker.current_song = None
                await broadcast_state()

            # Case 2: No song playing and MPV is idle -> auto-start next READY song
            if not worker.current_song and status.get("idle"):
                next_song = worker.get_next_ready_song()
                if next_song:
                    logger.info(f"Auto-playing ready song: {next_song.title}")
                    worker.current_song = next_song
                    next_song.status = "PLAYING"
                    mpv_player.load_file(next_song.remuxed_mkv_path)
                    mpv_player.play()
                    await broadcast_state()
            else:
                # Actively playing track, periodic telemetry broadcast
                if worker.current_song and worker.current_song.status == "PLAYING":
                    await broadcast_state()

        except Exception as e:
            logger.error(f"Error in mpv monitor loop: {e}")


@app.on_event("startup")
async def startup_event():
    mpv_player.ensure_mpv_running()
    asyncio.create_task(mpv_monitor_loop())


# --- REST API Endpoints ---

@app.get("/", response_class=HTMLResponse)
async def get_mobile_remote(request: Request):
    local_ip = get_local_ip()
    remote_url = f"http://{local_ip}:8000/"
    qr_img_url = generate_qr_code(remote_url)
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"local_ip": local_ip, "remote_url": remote_url, "qr_code_url": qr_img_url},
    )


@app.get("/tv", response_class=HTMLResponse)
async def get_tv_splash(request: Request):
    local_ip = get_local_ip()
    remote_url = f"http://{local_ip}:8000/"
    qr_img_url = generate_qr_code(remote_url)
    return templates.TemplateResponse(
        request=request,
        name="tv.html",
        context={"local_ip": local_ip, "remote_url": remote_url, "qr_code_url": qr_img_url},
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

                        results_map[vid_id] = {
                            "id": vid_id,
                            "title": title,
                            "artist": data.get("uploader", "YouTube"),
                            "url": data.get("webpage_url") or f"https://www.youtube.com/watch?v={vid_id}",
                            "thumbnail": data.get("thumbnail") or f"https://i.ytimg.com/vi/{vid_id}/hqdefault.jpg",
                            "duration": dur_str,
                            "badge": badge,
                            "_score": score,
                        }
                    except Exception:
                        continue
        except Exception as e:
            logger.error(f"Search query '{search_q}' failed: {e}")

    # Sort by priority score (Official MVs first)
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
    return {"status": "ok", "song": song.to_dict()}


@app.post("/api/queue/upload")
async def upload_local_file(file: UploadFile = File(...), requested_by: str = Form("Mobile Singer")):
    song_id = str(uuid.uuid4())[:8]
    ext = file.filename.split(".")[-1] if "." in file.filename else "mp4"
    dest_path = DOWNLOAD_DIR / f"{song_id}.{ext}"

    with open(dest_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    song = SongItem(
        song_id=song_id,
        title=file.filename.rsplit(".", 1)[0],
        artist="Local Upload",
        source_type="file",
        source_url=str(dest_path),
        thumbnail="",
        duration="Local",
        requested_by=requested_by,
    )
    worker.add_song(song)
    await broadcast_state()
    return {"status": "ok", "song": song.to_dict()}


@app.delete("/api/queue/{song_id}")
async def remove_from_queue(song_id: str):
    success = worker.remove_song(song_id)
    if success:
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
        worker.current_song.status = "COMPLETED"
        worker.remove_song(worker.current_song.id)
        worker.current_song = None

    next_ready = worker.get_next_ready_song()
    if next_ready:
        worker.current_song = next_ready
        next_ready.status = "PLAYING"
        mpv_player.load_file(next_ready.remuxed_mkv_path)
        mpv_player.play()
    else:
        mpv_player.send_command(["stop"])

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
    if target.status != "READY":
        raise HTTPException(status_code=400, detail=f"Song is not ready yet (status: {target.status})")

    if worker.current_song and worker.current_song.id != target.id:
        worker.current_song.status = "READY"

    logger.info(f"Direct play command for song: {target.title} ({target.id})")
    worker.current_song = target
    target.status = "PLAYING"
    mpv_player.load_file(target.remuxed_mkv_path)
    mpv_player.play()
    await broadcast_state()
    return {"status": "ok", "song": target.to_dict()}


@app.post("/api/player/control")
async def player_control(payload: dict):
    action = payload.get("action")
    value = payload.get("value")

    if action in ["play", "toggle_pause"]:
        if not worker.current_song:
            next_ready = worker.get_next_ready_song()
            if next_ready:
                logger.info(f"Play triggered with idle player. Starting: {next_ready.title}")
                worker.current_song = next_ready
                next_ready.status = "PLAYING"
                mpv_player.load_file(next_ready.remuxed_mkv_path)
                mpv_player.play()
                await broadcast_state()
                return {"status": "ok", "player": mpv_player.get_status()}
        if action == "play":
            mpv_player.play()
        else:
            mpv_player.toggle_pause()
    elif action == "pause":
        mpv_player.pause()
    elif action == "restart":
        mpv_player.restart()
    elif action == "seek":
        mpv_player.seek(float(value), absolute=True)
    elif action == "volume":
        mpv_player.set_volume(int(value))
    elif action == "set_audio_mode":
        mode = payload.get("mode") or value or "guide"
        vocal_lvl = payload.get("vocal_level")
        mpv_player.set_audio_mode(mode, vocal_lvl)
    elif action == "set_vocal_level":
        level = int(payload.get("level") or value or 50)
        mpv_player.set_vocal_level(level)
    elif action == "toggle_vocal_guide":
        # Cycle between guide -> lower -> instrumental
        if mpv_player.audio_mode == "guide":
            mpv_player.set_audio_mode("lower")
        elif mpv_player.audio_mode == "lower":
            mpv_player.set_audio_mode("instrumental")
        else:
            mpv_player.set_audio_mode("guide")
    elif action == "set_vocal_guide":
        on_flag = True if value in [True, "on", 1, "1"] else False
        mpv_player.set_vocal_guide(on=on_flag)
    elif action == "toggle_subtitles":
        mpv_player.toggle_subtitles()
    elif action == "set_subtitles":
        on_flag = True if value in [True, "on", 1, "1"] else False
        mpv_player.set_subtitles(on=on_flag)

    await broadcast_state()
    return {"status": "ok", "player": mpv_player.get_status()}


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
            "active_clients": len(manager.active_connections),
        }
    )

    try:
        while True:
            data = await websocket.receive_json()
            action = data.get("action")
            value = data.get("value")

            if action == "play_song":
                song_id = data.get("song_id")
                if song_id:
                    await play_specific_song(song_id)
            elif action in ["toggle_pause", "play"]:
                if not worker.current_song:
                    next_ready = worker.get_next_ready_song()
                    if next_ready:
                        logger.info(f"WebSocket play triggered. Starting: {next_ready.title}")
                        worker.current_song = next_ready
                        next_ready.status = "PLAYING"
                        mpv_player.load_file(next_ready.remuxed_mkv_path)
                        mpv_player.play()
                        await broadcast_state()
                        continue
                if action == "play":
                    mpv_player.play()
                else:
                    mpv_player.toggle_pause()
                await broadcast_state()
            elif action == "set_audio_mode":
                mode = data.get("mode") or value or "guide"
                vocal_lvl = data.get("vocal_level")
                mpv_player.set_audio_mode(mode, vocal_lvl)
                await broadcast_state()
            elif action == "set_vocal_level":
                level = int(data.get("level") or value or 50)
                mpv_player.set_vocal_level(level)
                await broadcast_state()
            elif action == "toggle_vocal_guide":
                if mpv_player.audio_mode == "guide":
                    mpv_player.set_audio_mode("lower")
                elif mpv_player.audio_mode == "lower":
                    mpv_player.set_audio_mode("instrumental")
                else:
                    mpv_player.set_audio_mode("guide")
                await broadcast_state()
            elif action == "set_vocal_guide":
                on_flag = True if value in [True, "on", 1, "1"] else False
                mpv_player.set_vocal_guide(on=on_flag)
                await broadcast_state()
            elif action == "toggle_subtitles":
                mpv_player.toggle_subtitles()
                await broadcast_state()
            elif action == "set_subtitles":
                on_flag = True if value in [True, "on", 1, "1"] else False
                mpv_player.set_subtitles(on=on_flag)
                await broadcast_state()
            elif action == "skip":
                await skip_song()
            elif action == "restart":
                mpv_player.restart()
                await broadcast_state()
            elif action == "seek":
                mpv_player.seek(float(value), absolute=True)
                await broadcast_state()
            elif action == "volume":
                mpv_player.set_volume(int(value))
                await broadcast_state()
            elif action == "ping":
                await websocket.send_json({"type": "PONG"})

    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"WebSocket communication error: {e}")
        manager.disconnect(websocket)


if __name__ == "__main__":
    host_ip = get_local_ip()
    print(f"\n=======================================================")
    print(f"   🎤 AI Karaoke Web App & Player (RTX 4060 CUDA)")
    print(f"   📱 Mobile Remote UI : http://{host_ip}:8000/")
    print(f"   📺 TV Splash Display : http://{host_ip}:8000/tv")
    print(f"=======================================================\n")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
