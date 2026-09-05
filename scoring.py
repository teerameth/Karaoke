"""
Real-time karaoke vocal scoring.

The host captures the singer's microphone through ffmpeg, estimates their pitch every
32 ms, and compares it against the reference note track extracted from the song's
AI-isolated vocal stem. Points are distributed across the song's sung frames so that a
flawless performance lands exactly on 1,000,000.
"""
import time
import queue
import logging
import threading
import subprocess
from collections import deque
from typing import Callable, Deque, Dict, List, Optional

import numpy as np

import devices
from pitch import (
    ANALYSIS_SR,
    LivePitchDetector,
    load_pitch_track,
    midi_to_name,
    note_distance_cents,
)

logger = logging.getLogger("karaoke.scoring")

MAX_SCORE = 1_000_000
LIVE_HOP = 512            # 32 ms between live analyses
LIVE_FRAME = 1024         # 64 ms analysis window
POSITION_POLL_SEC = 0.25  # how often the engine asks MPV where playback is
MAX_FRAMES_PER_TICK = 64  # cap awards after a seek so scrubbing cannot farm points

# (max |cents| error, credit fraction, label)
JUDGEMENTS = [
    (35, 1.00, "PERFECT"),
    (70, 0.85, "GREAT"),
    (120, 0.60, "GOOD"),
    (250, 0.25, "OK"),
]
MISS_LABEL = "MISS"
HIT_CREDIT = 0.60  # minimum credit that counts as a landed note for accuracy/combo

GRADES = [
    (950_000, "S+"), (880_000, "S"), (780_000, "A"),
    (650_000, "B"), (500_000, "C"), (320_000, "D"),
]


def grade_for(score: int) -> str:
    for threshold, label in GRADES:
        if score >= threshold:
            return label
    return "E"


def judge(cents: float) -> tuple:
    for limit, credit, label in JUDGEMENTS:
        if abs(cents) <= limit:
            return credit, label
    return 0.0, MISS_LABEL


class ScoreSession:
    """Scoring state for a single performance of a single song."""

    def __init__(self, song_id: str, cache_key: str, title: str, singer: str, track: dict):
        self.song_id = song_id
        self.cache_key = cache_key
        self.title = title
        self.singer = singer or "Guest"
        self.started_at = time.time()

        self.track = track
        self.midi_array: np.ndarray = track["midi_array"]
        self.hop_sec: float = float(track["hop_sec"])
        self.total_frames = int(track["frames"])
        self.total_voiced = max(1, int(track["voiced_frames"]))
        self.points_per_frame = MAX_SCORE / self.total_voiced

        self.awarded = np.zeros(self.total_frames, dtype=bool)
        self.score = 0.0
        self.scored_frames = 0
        self.hit_frames = 0
        self.combo = 0
        self.max_combo = 0
        self.counts: Dict[str, int] = {label: 0 for _, _, label in JUDGEMENTS}
        self.counts[MISS_LABEL] = 0

        # Rolling window of what the singer just produced, for the TV pitch ribbon
        self.trail: Deque[dict] = deque(maxlen=220)
        self.last_judgement = ""
        self.last_cents = 0.0
        self.last_ref_midi = 0.0
        self.last_sung_midi = 0.0
        self.mic_rms = 0.0
        self.finished = False

    # -- scoring ---------------------------------------------------------

    def ref_midi_at(self, seconds: float) -> float:
        idx = int(seconds / self.hop_sec)
        if 0 <= idx < self.total_frames:
            return float(self.midi_array[idx])
        return 0.0

    def award(self, t_start: float, t_end: float, sung_midi: float, confidence: float,
              rms: float, octave_agnostic: bool = True) -> Optional[dict]:
        """
        Credits every reference frame in [t_start, t_end) that has not been scored yet.
        Returns an event dict when something was scored, else None.
        """
        if self.finished or t_end <= 0:
            return None

        i0 = max(0, int(t_start / self.hop_sec))
        i1 = min(self.total_frames, int(t_end / self.hop_sec) + 1)
        if i1 <= i0:
            return None
        i1 = min(i1, i0 + MAX_FRAMES_PER_TICK)

        window = slice(i0, i1)
        pending = (~self.awarded[window]) & (self.midi_array[window] > 0)
        pending_count = int(pending.sum())
        if pending_count == 0:
            return None

        ref_values = self.midi_array[window][pending]

        singing = sung_midi > 0 and confidence >= 0.35
        if singing:
            # A live analysis window can straddle a note change. Grade against whichever
            # reference pitch inside the window the singer matched best, so transitions
            # are not punished -- exactly how arcade karaoke machines behave.
            errors = np.array([
                note_distance_cents(sung_midi, float(r), octave_agnostic) for r in ref_values
            ])
            best = int(np.argmin(np.abs(errors)))
            cents = float(errors[best])
            ref_midi = float(ref_values[best])
            credit, label = judge(cents)
        else:
            ref_midi = float(np.median(ref_values))
            cents, credit, label = 0.0, 0.0, MISS_LABEL

        self.awarded[window] |= pending
        self.score += credit * self.points_per_frame * pending_count
        self.scored_frames += pending_count
        if credit >= HIT_CREDIT:
            # "Accuracy" means notes actually landed (GOOD or better); scraping an OK on a
            # quarter-tone-flat note earns points but is not a hit.
            self.hit_frames += pending_count
            self.combo += pending_count
            self.max_combo = max(self.max_combo, self.combo)
        elif credit <= 0:
            self.combo = 0
        self.counts[label] = self.counts.get(label, 0) + pending_count

        self.last_judgement = label
        self.last_cents = cents
        self.last_ref_midi = ref_midi
        self.last_sung_midi = sung_midi
        self.mic_rms = rms

        self.trail.append({
            "t": round(t_end, 3),
            "m": round(sung_midi, 2) if singing else 0,
            "r": round(ref_midi, 2),
            "j": label,
        })

        return {
            "judgement": label,
            "cents": cents,
            "ref_midi": ref_midi,
            "sung_midi": sung_midi,
        }

    def register_silence(self, rms: float, sung_midi: float = 0.0):
        """Keeps the live pitch indicator alive between scored reference notes."""
        self.mic_rms = rms
        self.last_sung_midi = sung_midi

    # -- reporting -------------------------------------------------------

    @property
    def accuracy(self) -> float:
        if self.scored_frames == 0:
            return 0.0
        return 100.0 * self.hit_frames / self.scored_frames

    @property
    def progress(self) -> float:
        return 100.0 * self.scored_frames / self.total_voiced

    def snapshot(self) -> dict:
        return {
            "active": True,
            "song_id": self.song_id,
            "title": self.title,
            "singer": self.singer,
            "score": int(round(self.score)),
            "max_score": MAX_SCORE,
            "percent": round(100.0 * self.score / MAX_SCORE, 2),
            "accuracy": round(self.accuracy, 1),
            "combo": self.combo,
            "max_combo": self.max_combo,
            "grade": grade_for(int(self.score)),
            "judgement": self.last_judgement,
            "cents": round(self.last_cents, 1),
            "ref_midi": round(self.last_ref_midi, 2),
            "ref_note": midi_to_name(self.last_ref_midi),
            "sung_midi": round(self.last_sung_midi, 2),
            "sung_note": midi_to_name(self.last_sung_midi),
            "mic_level": round(min(1.0, self.mic_rms * 6.0), 3),
            "counts": dict(self.counts),
            "coverage": round(self.progress, 1),
        }

    def result(self) -> dict:
        """
        Final scorecard. The raw score is normalised by how much of the song was actually
        performed, so quitting halfway does not silently look like a bad performance --
        the unsung portion is reported separately instead.
        """
        final = int(round(self.score))
        return {
            "song_id": self.song_id,
            "cache_key": self.cache_key,
            "title": self.title,
            "singer": self.singer,
            "score": final,
            "max_score": MAX_SCORE,
            "percent": round(100.0 * final / MAX_SCORE, 2),
            "grade": grade_for(final),
            "accuracy": round(self.accuracy, 1),
            "max_combo": self.max_combo,
            "counts": dict(self.counts),
            "coverage": round(self.progress, 1),
            "duration": round(time.time() - self.started_at, 1),
        }


class ScoringEngine:
    """
    Owns the microphone capture thread and the active scoring session.

    `time_provider` must return the current MPV playback position in seconds (or None
    when nothing is playing); it is polled a few times a second and interpolated with a
    monotonic clock in between so scoring stays sample-accurate without hammering IPC.
    """

    def __init__(self, app_config, time_provider: Callable[[], Optional[float]]):
        self.config = app_config
        self.time_provider = time_provider
        self.detector = LivePitchDetector(sr=ANALYSIS_SR, frame_length=LIVE_FRAME)

        self.session: Optional[ScoreSession] = None
        self.last_result: Optional[dict] = None
        self._lock = threading.RLock()

        self._capture_thread: Optional[threading.Thread] = None
        self._process: Optional[subprocess.Popen] = None
        self._stop_flag = threading.Event()
        self.capture_error = ""
        self.capturing = False
        self.mic_level = 0.0
        self.events: "queue.Queue[dict]" = queue.Queue(maxsize=64)

    # -- capture lifecycle ----------------------------------------------

    def start_capture(self) -> bool:
        """Starts (or restarts) the microphone reader thread."""
        self.stop_capture()
        if not self.config.get("scoring_enabled", True):
            return False

        self._stop_flag.clear()
        self.capture_error = ""
        self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True,
                                                name="karaoke-mic")
        self._capture_thread.start()
        return True

    def stop_capture(self):
        self._stop_flag.set()
        proc = self._process
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._process = None
        thread = self._capture_thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2)
        self._capture_thread = None
        self.capturing = False
        self.mic_level = 0.0

    def restart_capture(self):
        if self.session or self.capturing:
            self.start_capture()

    def _capture_loop(self):
        device_id = self.config.get("audio_input_device", "")
        backend = self.config.get("audio_input_backend", "pulse")
        cmd = devices.capture_command(device_id, backend, ANALYSIS_SR, 1)
        logger.info(f"Starting microphone capture: {' '.join(cmd)}")

        try:
            self._process = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0
            )
        except Exception as e:
            self.capture_error = f"Could not start microphone capture: {e}"
            logger.error(self.capture_error)
            return

        self.capturing = True
        buffer = np.zeros(0, dtype=np.float32)
        read_bytes = LIVE_HOP * 2  # int16 mono

        # Playback position tracking
        pos_value: Optional[float] = None
        pos_wall = 0.0
        last_poll = 0.0
        last_scored_time: Optional[float] = None

        gain = float(self.config.get("mic_gain", 1.0) or 1.0)

        try:
            while not self._stop_flag.is_set():
                chunk = self._process.stdout.read(read_bytes)
                if not chunk:
                    if self._process.poll() is not None:
                        stderr = (self._process.stderr.read() or b"").decode(errors="replace")
                        self.capture_error = stderr.strip().splitlines()[-1] if stderr.strip() else \
                            "Microphone capture stopped unexpectedly."
                        logger.error(f"Mic capture ended: {self.capture_error}")
                        break
                    continue

                samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
                if gain != 1.0:
                    samples = samples * gain
                buffer = np.concatenate([buffer, samples])
                if buffer.size > LIVE_FRAME * 4:
                    buffer = buffer[-LIVE_FRAME * 4:]
                if buffer.size < LIVE_FRAME:
                    continue

                midi, confidence, rms = self.detector.detect(buffer)
                self.mic_level = min(1.0, rms * 6.0)

                session = self.session
                if session is None or session.finished:
                    last_scored_time = None
                    continue

                # Refresh the playback anchor a few times a second, interpolate in between
                now = time.monotonic()
                if now - last_poll >= POSITION_POLL_SEC:
                    last_poll = now
                    try:
                        polled = self.time_provider()
                    except Exception:
                        polled = None

                    if polled is None:
                        # Paused, stopped, or MPV unreachable. Drop the anchor rather than
                        # extrapolating: a stale clock would march through the reference
                        # melody and score misses for notes the singer never heard.
                        pos_value = None
                        last_scored_time = None
                    else:
                        paused = (pos_value is not None
                                  and abs(polled - pos_value) < 0.05
                                  and (now - pos_wall) > 0.5)
                        pos_value = polled
                        pos_wall = now
                        if paused:
                            last_scored_time = None
                            continue

                if pos_value is None:
                    continue

                # Never trust an anchor older than a couple of poll intervals
                if now - pos_wall > POSITION_POLL_SEC * 3:
                    continue

                playback_pos = pos_value + (now - pos_wall)
                latency = float(self.config.get("mic_latency_ms", 160)) / 1000.0
                ref_time = playback_pos - latency
                if ref_time <= 0:
                    continue

                if last_scored_time is None or ref_time < last_scored_time - 1.0:
                    # First frame, or the user seeked backwards: restart the window
                    last_scored_time = max(0.0, ref_time - LIVE_HOP / ANALYSIS_SR)

                event = session.award(
                    last_scored_time,
                    ref_time,
                    midi,
                    confidence,
                    rms,
                    octave_agnostic=bool(self.config.get("score_octave_agnostic", True)),
                )
                last_scored_time = ref_time

                if event is None:
                    session.register_silence(rms, midi if confidence >= 0.35 else 0.0)
                else:
                    try:
                        self.events.put_nowait(event)
                    except queue.Full:
                        pass

        except Exception as e:
            self.capture_error = str(e)
            logger.error(f"Microphone capture loop error: {e}", exc_info=True)
        finally:
            self.capturing = False
            self.mic_level = 0.0
            logger.info("Microphone capture stopped.")

    # -- session lifecycle ----------------------------------------------

    def start_song(self, song_id: str, cache_key: str, title: str, singer: str,
                   pitch_path: str) -> Optional[dict]:
        """Begins scoring a performance. Returns the session snapshot, or None."""
        self.end_song(record=False)

        if not self.config.get("scoring_enabled", True):
            return None

        track = load_pitch_track(pitch_path)
        if not track:
            logger.info(f"No pitch reference for '{title}'; scoring disabled for this song.")
            return None
        if track.get("voiced_frames", 0) < 40:
            logger.info(f"Pitch reference for '{title}' has too few sung notes; skipping scoring.")
            return None

        with self._lock:
            self.session = ScoreSession(song_id, cache_key, title, singer, track)
            # `last_result` deliberately survives into the next song: after a skip the
            # next track starts immediately, and a client polling /api/score would
            # otherwise never get to see the scorecard that was just earned.

        if not self.capturing:
            self.start_capture()

        logger.info(
            f"Scoring started for '{title}' [{singer}]: {track['voiced_frames']} sung frames, "
            f"{round(self.session.points_per_frame, 1)} points each."
        )
        return self.session.snapshot()

    def end_song(self, record: bool = True) -> Optional[dict]:
        """Finishes the current performance and returns its scorecard."""
        with self._lock:
            session = self.session
            self.session = None

        if not session:
            return None
        session.finished = True

        if not record or session.scored_frames == 0:
            return None

        result = session.result()
        self.last_result = result
        logger.info(
            f"Scoring finished: '{session.title}' by {session.singer} -> "
            f"{result['score']:,} ({result['grade']}, {result['accuracy']}% accurate, "
            f"{result['coverage']}% of song sung)"
        )
        return result

    def set_singer(self, singer: str):
        session = self.session
        if session and singer:
            session.singer = singer

    # -- reporting -------------------------------------------------------

    def snapshot(self) -> dict:
        session = self.session
        if session and not session.finished:
            data = session.snapshot()
        else:
            data = {"active": False, "score": 0, "max_score": MAX_SCORE, "percent": 0.0}
        data.update({
            "enabled": bool(self.config.get("scoring_enabled", True)),
            "capturing": self.capturing,
            "mic_level": round(self.mic_level, 3),
            "mic_error": self.capture_error,
            "latency_ms": int(self.config.get("mic_latency_ms", 160)),
        })
        return data

    def trail(self) -> List[dict]:
        session = self.session
        return list(session.trail) if session else []
