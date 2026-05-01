from __future__ import annotations

import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class AudioWindow:
    """A slice of audio with explicit streaming boundary metadata."""

    samples: np.ndarray
    sample_rate: int
    start_sample: int
    end_sample: int
    current_sample: int

    def assert_streaming_safe(self, consumer: str) -> None:
        assert self.start_sample >= 0, f"{consumer} received a negative start sample"
        assert self.start_sample <= self.end_sample, f"{consumer} received an invalid window"
        assert (
            self.end_sample <= self.current_sample
        ), f"{consumer} input extends beyond current playback time"
        assert len(self.samples) == self.end_sample - self.start_sample, (
            f"{consumer} window metadata does not match sample length"
        )

    @property
    def start_sec(self) -> float:
        return self.start_sample / self.sample_rate

    @property
    def end_sec(self) -> float:
        return self.end_sample / self.sample_rate

    @property
    def current_sec(self) -> float:
        return self.current_sample / self.sample_rate


def extract_wav_if_needed(mp4_path: Path, wav_path: Path, sample_rate: int = 16000) -> Path:
    """Extract mono 16 kHz WAV from an MP4 only when the WAV is absent."""

    mp4_path = Path(mp4_path)
    wav_path = Path(wav_path)
    if wav_path.exists():
        return wav_path
    if not mp4_path.exists():
        raise FileNotFoundError(f"Missing input video: {mp4_path}")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            "ffmpeg was not found on PATH. Install ffmpeg and rerun audio extraction."
        )

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(mp4_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "wav",
        str(wav_path),
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            "ffmpeg failed while extracting audio from "
            f"{mp4_path}:\n{completed.stderr.strip()}"
        )
    return wav_path


def load_wav_mono_float32(wav_path: Path, expected_sample_rate: int = 16000) -> tuple[np.ndarray, int]:
    """Load WAV audio as mono float32.

    The soundfile package is used when available. A small stdlib WAV fallback
    keeps the project usable in minimal Windows environments after ffmpeg emits
    PCM WAV files.
    """

    wav_path = Path(wav_path)
    if not wav_path.exists():
        raise FileNotFoundError(f"Missing WAV file: {wav_path}")

    try:
        import soundfile as sf  # type: ignore

        audio, sample_rate = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
    except ImportError:
        audio, sample_rate = _load_wav_with_wave(wav_path)

    if sample_rate != expected_sample_rate:
        raise RuntimeError(
            f"{wav_path} has sample rate {sample_rate}; expected {expected_sample_rate}. "
            "Re-extract the WAV with ffmpeg."
        )

    return np.asarray(audio, dtype=np.float32), sample_rate


def _load_wav_with_wave(wav_path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wav:
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        sample_width = wav.getsampwidth()
        frames = wav.readframes(wav.getnframes())

    if sample_width == 2:
        data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        data = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise RuntimeError(
            f"Unsupported WAV sample width {sample_width} bytes in {wav_path}. "
            "Install soundfile for broader audio support."
        )

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return np.asarray(data, dtype=np.float32), sample_rate


def make_audio_window(
    audio: np.ndarray,
    sample_rate: int,
    start_sample: int,
    end_sample: int,
    current_sample: int,
) -> AudioWindow:
    start_sample = max(0, int(start_sample))
    end_sample = max(start_sample, int(end_sample))
    current_sample = int(current_sample)
    samples = np.asarray(audio[start_sample:end_sample], dtype=np.float32)
    window = AudioWindow(
        samples=samples,
        sample_rate=sample_rate,
        start_sample=start_sample,
        end_sample=end_sample,
        current_sample=current_sample,
    )
    window.assert_streaming_safe("audio window")
    return window


def round_seconds(value: float) -> float:
    return round(float(value) + 1e-8, 2)

