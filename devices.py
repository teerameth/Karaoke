"""
Native audio device discovery for the karaoke host.

Outputs are enumerated through MPV itself (`audio-device-list`), because MPV is what
actually plays the song and its device ids are what `--audio-device` accepts.
Inputs are enumerated through PulseAudio/PipeWire (`pactl`), falling back to raw ALSA
(`arecord -l`) on systems without a sound server.
"""
import re
import sys
import shutil
import logging
import subprocess
from typing import Callable, List, Optional

logger = logging.getLogger("karaoke.devices")


def _run(cmd: List[str], timeout: float = 4.0) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return proc.stdout if proc.returncode == 0 else ""
    except Exception as e:
        logger.debug(f"Command {cmd[0]} failed: {e}")
        return ""


def _have(binary: str) -> bool:
    return shutil.which(binary) is not None


# ---------------------------------------------------------------------------
# Inputs (microphones)
# ---------------------------------------------------------------------------

def _pulse_default_source() -> str:
    out = _run(["pactl", "get-default-source"])
    return out.strip()


def _friendly(description: str, name: str) -> str:
    desc = (description or "").strip()
    if desc and desc.lower() not in ("", "null"):
        return desc
    # Turn "alsa_input.pci-0000_00_1f.3...analog-stereo" into something readable
    tail = name.split(".")[-1] if "." in name else name
    return tail.replace("_", " ").replace("-", " ").title() or name


def _pulse_sources() -> List[dict]:
    """Parses `pactl list sources` into structured input devices."""
    out = _run(["pactl", "list", "sources"])
    if not out:
        return []

    default_source = _pulse_default_source()
    devices: List[dict] = []
    name: Optional[str] = None
    description = ""
    monitor_of: Optional[str] = None
    state = ""

    def flush():
        if not name:
            return
        is_monitor = monitor_of not in (None, "", "n/a")
        devices.append({
            "id": name,
            "name": name,
            "description": _friendly(description, name),
            "backend": "pulse",
            "is_monitor": is_monitor,
            "is_default": name == default_source,
            "state": state,
        })

    for line in out.splitlines():
        stripped = line.strip()
        if stripped.startswith("Source #"):
            flush()
            name, description, monitor_of, state = None, "", None, ""
        elif stripped.startswith("Name:"):
            name = stripped.split(":", 1)[1].strip()
        elif stripped.startswith("Description:"):
            description = stripped.split(":", 1)[1].strip()
        elif stripped.startswith("Monitor of Sink:"):
            monitor_of = stripped.split(":", 1)[1].strip()
        elif stripped.startswith("State:"):
            state = stripped.split(":", 1)[1].strip()
    flush()
    return devices


def _alsa_sources() -> List[dict]:
    """Fallback device list straight from ALSA when no sound server is present."""
    out = _run(["arecord", "-l"])
    devices: List[dict] = []
    for match in re.finditer(r"card (\d+): (\S+) \[([^\]]+)\], device (\d+): ([^\[]+)", out):
        card, _cid, card_label, dev, dev_label = match.groups()
        devices.append({
            "id": f"hw:{card},{dev}",
            "name": f"hw:{card},{dev}",
            "description": f"{card_label.strip()} - {dev_label.strip()}",
            "backend": "alsa",
            "is_monitor": False,
            "is_default": False,
            "state": "",
        })
    return devices


def _avfoundation_sources(raw_output: Optional[str] = None) -> List[dict]:
    """Parses `ffmpeg -f avfoundation -list_devices true -i ''` into structured input devices."""
    if raw_output is None:
        cmd = ["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""]
        try:
            # ffmpeg writes device list to stderr and exits with a nonzero status
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=4.0)
            raw_output = (proc.stderr or "") + "\n" + (proc.stdout or "")
        except Exception as e:
            logger.debug(f"Failed to query AVFoundation devices: {e}")
            return []

    devices: List[dict] = []
    in_audio_section = False

    for line in raw_output.splitlines():
        line_clean = line.strip()
        if "AVFoundation audio devices:" in line_clean:
            in_audio_section = True
            continue
        elif "AVFoundation video devices:" in line_clean or line_clean.startswith("Error opening"):
            in_audio_section = False
            continue

        if in_audio_section:
            match = re.search(r"\[(\d+)\]\s+(.+)$", line_clean)
            if match:
                dev_idx, dev_name = match.group(1), match.group(2).strip()
                devices.append({
                    "id": dev_idx,
                    "name": dev_name,
                    "description": dev_name,
                    "backend": "avfoundation",
                    "is_monitor": False,
                    "is_default": dev_idx == "0",
                    "state": "",
                })

    return devices


def list_input_devices(include_monitors: bool = True) -> List[dict]:
    """
    Returns every capture device the host can record from, real microphones first.
    Monitor sources (loopback of an output) are included but flagged, since they are
    useful for testing scoring without a physical mic plugged in.
    """
    devices: List[dict] = []
    if sys.platform == "darwin":
        devices = _avfoundation_sources()
    else:
        if _have("pactl"):
            devices = _pulse_sources()
        if not devices and _have("arecord"):
            devices = _alsa_sources()

    if not include_monitors:
        devices = [d for d in devices if not d["is_monitor"]]

    devices.sort(key=lambda d: (d["is_monitor"], not d["is_default"], d["description"].lower()))

    default_backend = "avfoundation" if sys.platform == "darwin" else ("pulse" if _have("pactl") else "alsa")
    system_default = {
        "id": "",
        "name": "",
        "description": "System Default Microphone",
        "backend": default_backend,
        "is_monitor": False,
        "is_default": True,
        "state": "",
    }
    return [system_default] + devices


def capture_command(device_id: str, backend: str = "pulse", sample_rate: int = 16000,
                    channels: int = 1) -> List[str]:
    """Builds the ffmpeg command that streams raw mono PCM from a capture device."""
    extra_flags: List[str] = []

    if backend == "avfoundation" or (backend not in ("pulse", "alsa") and sys.platform == "darwin"):
        if not device_id or device_id in ("", "default", ":default"):
            target_input = ":default"
        elif device_id.startswith(":"):
            target_input = device_id
        else:
            target_input = f":{device_id}"
        input_args = ["-f", "avfoundation", "-i", target_input]
    elif backend == "alsa" or (backend != "pulse" and not _have("pactl")):
        extra_flags = ["-fragment_size", "1024"]
        input_args = ["-f", "alsa", "-i", device_id or "default"]
    else:
        extra_flags = ["-fragment_size", "1024"]
        input_args = ["-f", "pulse", "-i", device_id or "default"]

    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",
        *extra_flags,
        *input_args,
        "-ac", str(channels),
        "-ar", str(sample_rate),
        "-f", "s16le",
        "-acodec", "pcm_s16le",
        "-",
    ]


# ---------------------------------------------------------------------------
# Outputs (speakers / TV)
# ---------------------------------------------------------------------------

def _pulse_sinks() -> List[dict]:
    out = _run(["pactl", "list", "sinks"])
    default_sink = _run(["pactl", "get-default-sink"]).strip()
    devices: List[dict] = []
    name, description = None, ""

    def flush():
        if name:
            devices.append({
                "id": f"pulse/{name}",
                "name": name,
                "description": _friendly(description, name),
                "driver": "pulse",
                "is_default": name == default_sink,
            })

    for line in out.splitlines():
        stripped = line.strip()
        if stripped.startswith("Sink #"):
            flush()
            name, description = None, ""
        elif stripped.startswith("Name:"):
            name = stripped.split(":", 1)[1].strip()
        elif stripped.startswith("Description:"):
            description = stripped.split(":", 1)[1].strip()
    flush()
    return devices


def list_output_devices(mpv_device_list: Optional[Callable[[], Optional[list]]] = None) -> List[dict]:
    """
    Returns MPV-compatible output devices. `mpv_device_list` should return MPV's
    `audio-device-list` property when the player is running; otherwise the PulseAudio
    sink list is used and mapped onto MPV's `pulse/<sink>` naming.
    """
    devices: List[dict] = []

    if mpv_device_list:
        try:
            raw = mpv_device_list()
        except Exception as e:
            logger.debug(f"MPV device list unavailable: {e}")
            raw = None
        for item in raw or []:
            dev_name = item.get("name", "")
            if dev_name == "auto":
                continue
            devices.append({
                "id": dev_name,
                "name": dev_name,
                "description": item.get("description") or _friendly("", dev_name),
                "driver": dev_name.split("/")[0] if "/" in dev_name else "",
                "is_default": False,
            })

    if not devices and _have("pactl"):
        devices = _pulse_sinks()

    auto = {
        "id": "",
        "name": "auto",
        "description": "System Default Output (auto)",
        "driver": "auto",
        "is_default": True,
    }
    return [auto] + devices
