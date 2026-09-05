"""
Pitch analysis for karaoke scoring.

Two halves:
  * `extract_reference_pitch` runs once per song (offline, in the worker pipeline) on the
    AI-isolated vocal stem and caches a compact note track to storage/pitch/<key>.json.
  * `LivePitchDetector` runs in real time on microphone frames while the singer performs.
"""
import os
import json
import math
import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger("karaoke.pitch")

PITCH_VERSION = 2

# Analysis constants (shared by reference and live detection so notes line up)
ANALYSIS_SR = 16000
REF_HOP = 256           # 16 ms between reference frames
FMIN = 65.41            # C2 - low male voice
FMAX = 1046.5           # C6 - high female voice
VOCAL_RANGE_SEMITONES = 15  # max deviation from the median pitch a single singer covers


def hz_to_midi(hz: float) -> float:
    if hz is None or hz <= 0 or not math.isfinite(hz):
        return 0.0
    return 69.0 + 12.0 * math.log2(hz / 440.0)


def midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi_to_name(midi: float) -> str:
    if not midi:
        return "--"
    m = int(round(midi))
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def note_distance_cents(sung_midi: float, ref_midi: float, octave_agnostic: bool = True) -> float:
    """Signed distance in cents; optionally folded to the nearest octave."""
    diff = sung_midi - ref_midi
    if octave_agnostic:
        diff -= 12.0 * round(diff / 12.0)
    return diff * 100.0


# ---------------------------------------------------------------------------
# Offline reference extraction
# ---------------------------------------------------------------------------

def _segment_notes(times: np.ndarray, midi: np.ndarray, voiced: np.ndarray,
                   hop_sec: float) -> List[dict]:
    """
    Collapses per-frame pitches into discrete note events for the on-screen ribbon:
    consecutive frames rounded to the same semitone merge into one bar.
    """
    notes: List[dict] = []
    start_idx: Optional[int] = None
    current_semitone: Optional[int] = None

    def flush(end_idx: int):
        nonlocal start_idx, current_semitone
        if start_idx is None or current_semitone is None:
            return
        dur = (end_idx - start_idx) * hop_sec
        if dur >= 0.11:  # ignore sub-100ms flickers
            seg = midi[start_idx:end_idx]
            seg = seg[seg > 0]
            notes.append({
                "t": round(float(times[start_idx]), 3),
                "d": round(float(dur), 3),
                "m": round(float(np.median(seg)) if seg.size else float(current_semitone), 2),
            })
        start_idx = None
        current_semitone = None

    for i in range(len(midi)):
        if not voiced[i]:
            flush(i)
            continue
        semitone = int(round(midi[i]))
        if current_semitone is None:
            start_idx, current_semitone = i, semitone
        elif semitone != current_semitone:
            flush(i)
            start_idx, current_semitone = i, semitone
    flush(len(midi))

    # Bridge tiny gaps between identical adjacent notes (breath / vibrato dropouts)
    merged: List[dict] = []
    for n in notes:
        if merged:
            prev = merged[-1]
            gap = n["t"] - (prev["t"] + prev["d"])
            if gap <= 0.09 and abs(round(prev["m"]) - round(n["m"])) < 1:
                prev["d"] = round(n["t"] + n["d"] - prev["t"], 3)
                continue
        merged.append(n)
    return merged


def extract_reference_pitch(vocals_path: str, out_json_path: str) -> Optional[dict]:
    """
    Analyses the isolated vocal stem and writes the reference note track used for scoring.
    Returns the track dict, or None if analysis was not possible.
    """
    if not vocals_path or not os.path.exists(vocals_path):
        logger.warning(f"Cannot analyse pitch: vocals file missing ({vocals_path})")
        return None

    try:
        import librosa
    except ImportError:
        logger.error("librosa is unavailable; pitch scoring will be disabled for this song.")
        return None

    try:
        y, sr = librosa.load(vocals_path, sr=ANALYSIS_SR, mono=True)
        if y.size < ANALYSIS_SR // 2:
            logger.warning("Vocal stem too short for pitch analysis.")
            return None

        # Normalise so quiet stems still register as voiced
        peak = float(np.max(np.abs(y))) or 1.0
        y = y / peak

        hop = REF_HOP
        frame_length = 1024

        f0, voiced_flag, voiced_prob = librosa.pyin(
            y,
            fmin=FMIN,
            fmax=FMAX,
            sr=sr,
            frame_length=frame_length,
            hop_length=hop,
            fill_na=np.nan,
        )

        rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop)[0]
        n = min(len(f0), len(rms))
        f0, voiced_flag, rms = f0[:n], voiced_flag[:n], rms[:n]

        # A frame counts as sung when pyin's Viterbi voicing decision agrees with real
        # signal energy. (pyin's `voiced_prob` is a raw HMM emission probability, not a
        # per-frame confidence -- it sits near zero even on clearly voiced frames, so it
        # must not be used as a threshold here.)
        rms_gate = max(0.008, float(np.percentile(rms, 95)) * 0.15)
        voiced = np.asarray(voiced_flag, dtype=bool) & (rms > rms_gate)

        midi = np.zeros(n, dtype=np.float32)
        finite = np.isfinite(f0) & voiced
        midi[finite] = 69.0 + 12.0 * np.log2(np.clip(f0[finite], 1e-6, None) / 440.0)
        voiced = finite & (midi > 0)

        # Discard pitches far outside the lead vocalist's register. The separator leaves
        # faint bass/percussion bleed in the stem which pyin happily tracks as sub-bass
        # notes; scoring against those would penalise a singer for notes nobody sang.
        if voiced.any():
            median_midi = float(np.median(midi[voiced]))
            voiced &= np.abs(midi - median_midi) <= VOCAL_RANGE_SEMITONES
            midi = np.where(voiced, midi, 0.0)

        # Median-smooth the pitch contour to suppress octave jumps from the separator
        smoothed = midi.copy()
        for i in range(n):
            lo, hi = max(0, i - 2), min(n, i + 3)
            window = midi[lo:hi][voiced[lo:hi]]
            if window.size:
                smoothed[i] = float(np.median(window))
        midi = np.where(voiced, smoothed, 0.0)

        hop_sec = hop / float(sr)
        times = np.arange(n) * hop_sec
        notes = _segment_notes(times, midi, voiced, hop_sec)

        track = {
            "version": PITCH_VERSION,
            "sr": sr,
            "hop_sec": round(hop_sec, 6),
            "frames": n,
            "voiced_frames": int(voiced.sum()),
            "duration": round(float(n * hop_sec), 3),
            "midi_min": round(float(midi[voiced].min()), 2) if voiced.any() else 0,
            "midi_max": round(float(midi[voiced].max()), 2) if voiced.any() else 0,
            # Per-frame track (scoring): 0 means "not sung here"
            "midi": [round(float(v), 2) for v in midi],
            # Note events (TV ribbon rendering)
            "notes": notes,
        }

        Path(out_json_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_json_path, "w", encoding="utf-8") as f:
            json.dump(track, f, separators=(",", ":"))

        logger.info(
            f"Pitch reference extracted: {n} frames, {track['voiced_frames']} voiced, "
            f"{len(notes)} notes, range {midi_to_name(track['midi_min'])}-{midi_to_name(track['midi_max'])}"
        )
        return track

    except Exception as e:
        logger.error(f"Pitch extraction failed for {vocals_path}: {e}", exc_info=True)
        return None


def load_pitch_track(path: str) -> Optional[dict]:
    """Loads a cached reference track, rejecting tracks written by an older analyser."""
    try:
        if not path or not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            track = json.load(f)
        if track.get("version") != PITCH_VERSION:
            logger.info(f"Pitch track {path} has outdated version; ignoring.")
            return None
        track["midi_array"] = np.asarray(track.get("midi", []), dtype=np.float32)
        return track
    except Exception as e:
        logger.error(f"Failed to load pitch track {path}: {e}")
        return None


# ---------------------------------------------------------------------------
# Real-time detection
# ---------------------------------------------------------------------------

class LivePitchDetector:
    """
    Lightweight YIN estimator for live microphone frames.

    Uses the cumulative-mean-normalised difference function with an FFT-accelerated
    autocorrelation, plus parabolic interpolation of the chosen lag. Fast enough to run
    every 32 ms on a single core while the GPU is busy elsewhere.
    """

    def __init__(self, sr: int = ANALYSIS_SR, frame_length: int = 1024,
                 fmin: float = FMIN, fmax: float = FMAX, threshold: float = 0.15):
        self.sr = sr
        self.frame_length = frame_length
        self.tau_min = max(2, int(sr / fmax))
        self.tau_max = min(frame_length - 2, int(sr / fmin))
        self.threshold = threshold
        self._window = np.hanning(frame_length).astype(np.float32)

    def detect(self, frame: np.ndarray) -> Tuple[float, float, float]:
        """
        Returns (midi, confidence, rms). midi == 0 means "no pitch detected".
        """
        if frame.size < self.frame_length:
            return 0.0, 0.0, 0.0

        x = frame[-self.frame_length:].astype(np.float32)
        x = x - float(np.mean(x))
        rms = float(np.sqrt(np.mean(x * x)))
        if rms < 1e-4:
            return 0.0, 0.0, rms

        w = x * self._window

        # Autocorrelation via FFT
        size = 1
        while size < 2 * self.frame_length:
            size *= 2
        spec = np.fft.rfft(w, size)
        acf = np.fft.irfft(spec * np.conjugate(spec), size)[: self.frame_length]

        # Cumulative mean normalised difference (YIN steps 2-3)
        diff = 2.0 * (acf[0] - acf)  # difference function for a windowed frame
        diff[0] = 0.0

        cumulative = np.ones_like(diff)
        running = 0.0
        for tau in range(1, len(diff)):
            running += diff[tau]
            cumulative[tau] = diff[tau] * tau / running if running > 0 else 1.0

        search = cumulative[self.tau_min:self.tau_max]
        if search.size == 0:
            return 0.0, 0.0, rms

        # First local minimum below the threshold, else the global minimum
        below = np.where(search < self.threshold)[0]
        if below.size:
            tau = int(below[0]) + self.tau_min
            while tau + 1 < self.tau_max and cumulative[tau + 1] < cumulative[tau]:
                tau += 1
        else:
            tau = int(np.argmin(search)) + self.tau_min

        # Parabolic interpolation around the minimum for sub-sample accuracy
        if 1 <= tau < len(cumulative) - 1:
            a, b, c = cumulative[tau - 1], cumulative[tau], cumulative[tau + 1]
            denom = a + c - 2.0 * b
            shift = 0.5 * (a - c) / denom if abs(denom) > 1e-9 else 0.0
            tau_refined = tau + float(np.clip(shift, -1.0, 1.0))
        else:
            tau_refined = float(tau)

        if tau_refined <= 0:
            return 0.0, 0.0, rms

        freq = self.sr / tau_refined
        if freq < FMIN or freq > FMAX:
            return 0.0, 0.0, rms

        confidence = float(np.clip(1.0 - cumulative[tau], 0.0, 1.0))
        return hz_to_midi(freq), confidence, rms
