from __future__ import annotations

import logging

import numpy as np

from .audio_utils import AudioWindow

LOGGER = logging.getLogger(__name__)


class SileroVAD:
    def __init__(self, sample_rate: int = 16000, threshold: float = 0.5) -> None:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("torch is required for Silero VAD.") from exc

        self.torch = torch
        self.sample_rate = sample_rate
        self.threshold = threshold
        LOGGER.info("Loading Silero VAD")
        loaded = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            trust_repo=True,
            verbose=False,
        )
        self.model = loaded[0] if isinstance(loaded, tuple) else loaded
        self.model.eval()

    def is_speech(self, window: AudioWindow) -> tuple[bool, float]:
        window.assert_streaming_safe("VAD")
        if window.samples.size == 0:
            return False, 0.0

        samples = np.asarray(window.samples, dtype=np.float32)
        frame_samples = 512 if self.sample_rate == 16000 else 256
        frames = self._to_silero_frames(samples, frame_samples)
        if hasattr(self.model, "reset_states"):
            self.model.reset_states()
        with self.torch.no_grad():
            probs = [
                float(self.model(self.torch.from_numpy(frame), self.sample_rate).item())
                for frame in frames
            ]
        prob = max(probs) if probs else 0.0
        return prob >= self.threshold, prob

    @staticmethod
    def _to_silero_frames(samples: np.ndarray, frame_samples: int) -> list[np.ndarray]:
        """Convert any streaming-safe chunk into exact-size Silero frames."""

        if len(samples) <= frame_samples:
            if len(samples) < frame_samples:
                samples = np.pad(samples, (0, frame_samples - len(samples)))
            return [np.asarray(samples, dtype=np.float32)]

        frames: list[np.ndarray] = []
        starts = list(range(0, len(samples) - frame_samples + 1, frame_samples))
        for start in starts:
            frames.append(np.asarray(samples[start : start + frame_samples], dtype=np.float32))

        tail_start = len(samples) - frame_samples
        if not starts or starts[-1] != tail_start:
            frames.append(np.asarray(samples[tail_start:], dtype=np.float32))
        return frames
