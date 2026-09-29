"""Persistent application settings (audio devices, scoring preferences)."""
import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict

import sys

logger = logging.getLogger("karaoke.config")

BASE_DIR = Path(__file__).resolve().parent
SETTINGS_FILE = BASE_DIR / "storage" / "settings.json"

DEFAULTS: Dict[str, Any] = {
    # Audio routing
    "audio_output_device": "",      # mpv audio-device name ("" = mpv autodetect)
    "audio_input_device": "",       # pulse source name / alsa hw id / avfoundation index ("" = system default)
    "audio_input_backend": "avfoundation" if sys.platform == "darwin" else "pulse",  # "pulse" | "alsa" | "avfoundation"

    # Live vocal scoring
    "scoring_enabled": True,
    "mic_latency_ms": 160,          # capture + buffering delay compensation
    "mic_gain": 1.0,                # linear gain applied to captured mic samples
    "score_octave_agnostic": True,  # ignore octave errors (Tesla-style scoring)
    "score_osd": True,              # draw the live score over the video via MPV's OSD

    # Cache management
    "cache_keep_raw_video": False,  # keep the pre-remux download after processing
    "cache_max_gb": 0,              # 0 = unlimited; otherwise auto-prune oldest
}


class AppConfig:
    def __init__(self, path: Path = SETTINGS_FILE):
        self.path = path
        self._lock = threading.Lock()
        self._data: Dict[str, Any] = dict(DEFAULTS)
        self.load()

    def load(self):
        try:
            if self.path.exists():
                with open(self.path, "r", encoding="utf-8") as f:
                    stored = json.load(f)
                if isinstance(stored, dict):
                    self._data.update({k: v for k, v in stored.items() if k in DEFAULTS})
                if sys.platform == "darwin" and self._data.get("audio_input_backend") in ("pulse", "alsa"):
                    logger.info(
                        f"Detected persisted Linux audio backend '{self._data.get('audio_input_backend')}' "
                        f"on macOS. Resetting to macOS default microphone ('avfoundation')."
                    )
                    self._data["audio_input_backend"] = "avfoundation"
                    self._data["audio_input_device"] = ""
                logger.info(f"Loaded settings from {self.path}")
        except Exception as e:
            logger.error(f"Failed to load settings: {e}")

    def save(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(self._data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Failed to save settings: {e}")

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, DEFAULTS.get(key, default))

    def set(self, key: str, value: Any):
        if key not in DEFAULTS:
            return
        with self._lock:
            self._data[key] = value
        self.save()

    def update(self, values: Dict[str, Any]):
        with self._lock:
            for k, v in values.items():
                if k in DEFAULTS:
                    self._data[k] = v
        self.save()

    def to_dict(self) -> Dict[str, Any]:
        return dict(self._data)


config = AppConfig()
