"""
Persistent karaoke song library / processing cache.

Every processed song is stored under a *stable content key* derived from its source
(YouTube video id, URL hash, or local file hash) instead of a random queue id.
Re-queueing the same song therefore reuses the already downloaded media, the already
separated stems, the already remuxed MKV and the already analysed pitch track, so the
second request is instant.
"""
import os
import re
import json
import time
import hashlib
import logging
import threading
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger("karaoke.library")

BASE_DIR = Path(__file__).resolve().parent
STORAGE_DIR = BASE_DIR / "storage"
DOWNLOAD_DIR = STORAGE_DIR / "downloads"
SEPARATED_DIR = STORAGE_DIR / "separated"
REMUXED_DIR = STORAGE_DIR / "remuxed"
PITCH_DIR = STORAGE_DIR / "pitch"
LIBRARY_FILE = STORAGE_DIR / "library.json"

CACHE_DIRS = [DOWNLOAD_DIR, SEPARATED_DIR, REMUXED_DIR, PITCH_DIR]

_YT_ID_PATTERNS = [
    r"(?:youtube\.com|youtube-nocookie\.com)/watch\?(?:.*&)?v=([A-Za-z0-9_-]{11})",
    r"youtu\.be/([A-Za-z0-9_-]{11})",
    r"youtube\.com/shorts/([A-Za-z0-9_-]{11})",
    r"youtube\.com/embed/([A-Za-z0-9_-]{11})",
    r"youtube\.com/live/([A-Za-z0-9_-]{11})",
]


def extract_youtube_id(url: str) -> Optional[str]:
    """Extracts the canonical 11-character YouTube video id from any YouTube URL form."""
    if not url:
        return None
    for pattern in _YT_ID_PATTERNS:
        m = re.search(pattern, url)
        if m:
            return m.group(1)
    # A bare video id passed directly
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url.strip()):
        return url.strip()
    return None


def _hash_file(path: str, limit: int = 8 * 1024 * 1024) -> str:
    """Content hash of a local file (first `limit` bytes + size) for cache identity."""
    h = hashlib.sha1()
    try:
        size = os.path.getsize(path)
        h.update(str(size).encode())
        with open(path, "rb") as f:
            h.update(f.read(limit))
    except Exception:
        h.update(str(path).encode())
    return h.hexdigest()[:12]


def make_cache_key(source_type: str, source_url: str) -> str:
    """Derives a stable, filesystem-safe cache key for a media source."""
    if source_type == "file":
        return f"file_{_hash_file(source_url)}"

    vid = extract_youtube_id(source_url)
    if vid:
        return f"yt_{vid}"

    return f"url_{hashlib.sha1((source_url or '').encode()).hexdigest()[:12]}"


def dir_key_of(filename: str) -> str:
    """
    Recovers the cache key that owns a storage filename.

    Files are named `<key>.<ext>` or `<key>_<suffix>.<ext>`, and keys themselves contain
    a single underscore (`yt_xxx`), so we keep the first two underscore-separated parts.
    """
    stem = Path(filename).stem
    parts = stem.split("_")
    if len(parts) >= 2 and parts[0] in ("yt", "url", "file", "upload"):
        return f"{parts[0]}_{parts[1]}"
    return parts[0]


class LibraryEntry:
    """One cached, fully-processed song."""

    FIELDS = [
        "key", "title", "artist", "thumbnail", "duration", "source_type", "source_url",
        "video_id", "raw_video_path", "original_audio_path", "vocals_path",
        "instrumental_path", "subtitle_path", "remuxed_mkv_path", "pitch_path",
        "created_at", "last_played", "play_count", "best_score", "best_singer",
    ]

    def __init__(self, key: str, **kwargs):
        self.key = key
        self.title = kwargs.get("title", "Unknown")
        self.artist = kwargs.get("artist", "Unknown")
        self.thumbnail = kwargs.get("thumbnail", "")
        self.duration = kwargs.get("duration", "00:00")
        self.source_type = kwargs.get("source_type", "youtube")
        self.source_url = kwargs.get("source_url", "")
        self.video_id = kwargs.get("video_id", "")
        self.raw_video_path = kwargs.get("raw_video_path", "")
        self.original_audio_path = kwargs.get("original_audio_path", "")
        self.vocals_path = kwargs.get("vocals_path", "")
        self.instrumental_path = kwargs.get("instrumental_path", "")
        self.subtitle_path = kwargs.get("subtitle_path", "")
        self.remuxed_mkv_path = kwargs.get("remuxed_mkv_path", "")
        self.pitch_path = kwargs.get("pitch_path", "")
        self.created_at = kwargs.get("created_at", time.time())
        self.last_played = kwargs.get("last_played", 0)
        self.play_count = kwargs.get("play_count", 0)
        self.best_score = kwargs.get("best_score", 0)
        self.best_singer = kwargs.get("best_singer", "")

    def is_ready(self) -> bool:
        return bool(self.remuxed_mkv_path) and os.path.exists(self.remuxed_mkv_path)

    def has_pitch(self) -> bool:
        return bool(self.pitch_path) and os.path.exists(self.pitch_path)

    def files(self) -> List[Path]:
        """All storage files belonging to this cache key."""
        found: List[Path] = []
        for d in CACHE_DIRS:
            if not d.exists():
                continue
            for f in d.iterdir():
                if f.is_file() and f.name.startswith(self.key):
                    found.append(f)
        return found

    def size_bytes(self) -> int:
        total = 0
        for f in self.files():
            try:
                total += f.stat().st_size
            except OSError:
                pass
        return total

    def to_dict(self) -> dict:
        return {f: getattr(self, f) for f in self.FIELDS}

    def to_api_dict(self) -> dict:
        data = self.to_dict()
        data["ready"] = self.is_ready()
        data["has_subtitles"] = bool(self.subtitle_path and os.path.exists(self.subtitle_path))
        data["has_pitch"] = self.has_pitch()
        data["size_bytes"] = self.size_bytes()
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "LibraryEntry":
        payload = dict(data)
        key = payload.pop("key", "")
        return cls(key, **payload)


class SongLibrary:
    """JSON-backed index of every cached song, plus cache housekeeping helpers."""

    def __init__(self, path: Path = LIBRARY_FILE):
        self.path = path
        self._lock = threading.RLock()
        self.entries: Dict[str, LibraryEntry] = {}
        for d in CACHE_DIRS:
            d.mkdir(parents=True, exist_ok=True)
        self.load()

    def load(self):
        try:
            if self.path.exists():
                with open(self.path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                for key, data in (raw or {}).items():
                    self.entries[key] = LibraryEntry.from_dict({**data, "key": key})
                logger.info(f"Loaded {len(self.entries)} cached songs from library index.")
        except Exception as e:
            logger.error(f"Failed to load library index: {e}")

    def save(self):
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                payload = {k: v.to_dict() for k, v in self.entries.items()}
                with open(self.path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2, ensure_ascii=False)
            except Exception as e:
                logger.error(f"Failed to save library index: {e}")

    def get(self, key: str) -> Optional[LibraryEntry]:
        return self.entries.get(key)

    def get_ready(self, key: str) -> Optional[LibraryEntry]:
        """Returns the entry only if its remuxed MKV still exists on disk."""
        entry = self.entries.get(key)
        if entry and entry.is_ready():
            return entry
        if entry:
            logger.warning(f"Cache entry '{key}' lost its media file; will reprocess.")
        return None

    def put(self, entry: LibraryEntry) -> LibraryEntry:
        with self._lock:
            existing = self.entries.get(entry.key)
            if existing:
                # Preserve accumulated play statistics across reprocessing
                entry.play_count = existing.play_count
                entry.last_played = existing.last_played
                entry.created_at = existing.created_at
                if existing.best_score > entry.best_score:
                    entry.best_score = existing.best_score
                    entry.best_singer = existing.best_singer
            self.entries[entry.key] = entry
        self.save()
        return entry

    def mark_played(self, key: str):
        entry = self.entries.get(key)
        if entry:
            entry.play_count += 1
            entry.last_played = time.time()
            self.save()

    def record_score(self, key: str, score: int, singer: str) -> bool:
        """Stores a new high score. Returns True when it beat the previous record."""
        entry = self.entries.get(key)
        if not entry:
            return False
        if score > entry.best_score:
            entry.best_score = int(score)
            entry.best_singer = singer or "Guest"
            self.save()
            return True
        return False

    def delete(self, key: str) -> dict:
        """Removes an entry and every storage file belonging to it."""
        with self._lock:
            entry = self.entries.pop(key, None)
        removed, freed = [], 0
        target_files = entry.files() if entry else self._files_for_key(key)
        for f in target_files:
            try:
                freed += f.stat().st_size
                f.unlink()
                removed.append(f.name)
            except OSError as e:
                logger.warning(f"Could not delete {f}: {e}")
        self.save()
        logger.info(f"Deleted cache entry '{key}': {len(removed)} files, {freed / 1e6:.1f} MB freed.")
        return {"key": key, "removed_files": removed, "freed_bytes": freed}

    def _files_for_key(self, key: str) -> List[Path]:
        found = []
        for d in CACHE_DIRS:
            if d.exists():
                found.extend(f for f in d.iterdir() if f.is_file() and f.name.startswith(key))
        return found

    def prune_intermediates(self, key: str) -> int:
        """
        Drops files that are only needed while processing (raw download, extracted WAV,
        instrumental stem) but keeps the playable MKV, vocals stem and pitch track.
        """
        entry = self.entries.get(key)
        if not entry or not entry.is_ready():
            return 0
        keep = {entry.remuxed_mkv_path, entry.subtitle_path, entry.pitch_path, entry.vocals_path}
        freed = 0
        for f in entry.files():
            if str(f) in keep or f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".srt"):
                continue
            try:
                freed += f.stat().st_size
                f.unlink()
            except OSError:
                pass
        entry.raw_video_path = ""
        entry.original_audio_path = ""
        entry.instrumental_path = ""
        self.save()
        return freed

    def all_entries(self) -> List[LibraryEntry]:
        return sorted(self.entries.values(), key=lambda e: e.last_played or e.created_at, reverse=True)

    def orphan_groups(self) -> List[dict]:
        """
        Storage files that no library entry claims — leftovers from older runs or from
        songs deleted from the index. Grouped by their inferred key so they can be
        removed as a unit.
        """
        groups: Dict[str, dict] = {}
        for d in CACHE_DIRS:
            if not d.exists():
                continue
            for f in d.iterdir():
                if not f.is_file() or f.name.startswith("."):
                    continue
                key = dir_key_of(f.name)
                if key in self.entries:
                    continue
                g = groups.setdefault(key, {"key": key, "files": [], "size_bytes": 0})
                g["files"].append(str(f.relative_to(STORAGE_DIR)))
                try:
                    g["size_bytes"] += f.stat().st_size
                except OSError:
                    pass
        return sorted(groups.values(), key=lambda g: g["size_bytes"], reverse=True)

    def delete_orphans(self) -> dict:
        removed, freed = 0, 0
        for group in self.orphan_groups():
            for rel in group["files"]:
                f = STORAGE_DIR / rel
                try:
                    freed += f.stat().st_size
                    f.unlink()
                    removed += 1
                except OSError:
                    pass
        logger.info(f"Purged {removed} orphaned cache files ({freed / 1e6:.1f} MB).")
        return {"removed_files": removed, "freed_bytes": freed}

    def stats(self) -> dict:
        entry_bytes = sum(e.size_bytes() for e in self.entries.values())
        orphans = self.orphan_groups()
        orphan_bytes = sum(g["size_bytes"] for g in orphans)
        return {
            "song_count": len(self.entries),
            "ready_count": sum(1 for e in self.entries.values() if e.is_ready()),
            "entry_bytes": entry_bytes,
            "orphan_count": len(orphans),
            "orphan_bytes": orphan_bytes,
            "total_bytes": entry_bytes + orphan_bytes,
        }


library = SongLibrary()
