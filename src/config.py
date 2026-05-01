from __future__ import annotations

from dataclasses import dataclass


TARGET_CLIPS = tuple(f"clip{i:02d}" for i in range(5))


@dataclass
class StreamingConfig:
    chunk_sec: float = 0.5
    decode_interval_sec: float = 0.5
    vad_interval_sec: float = 0.05
    speaker_interval_sec: float = 0.5
    max_buffer_sec: float = 12.0
    endpoint_silence_sec: float = 0.8
    local_agreement_n: int = 2
    model_size: str = "small.en"
    sample_rate: int = 16000
    vad_threshold: float = 0.5
    speaker_window_sec: float = 2.0
    min_speaker_window_sec: float = 1.0
    flush_partial_on_finalize: bool = True
    debug_speaker_fallback: bool = False
    pyannote_model: str = "pyannote/embedding"
    asr_device: str = "auto"
    asr_compute_type: str | None = None

    def validate(self) -> None:
        if self.model_size == "small.en" and self.decode_interval_sec < 0.5:
            raise ValueError("small.en requires decode_interval_sec >= 0.5")
        if self.model_size == "medium.en" and self.decode_interval_sec < 1.0:
            raise ValueError("medium.en requires decode_interval_sec >= 1.0")
        if self.model_size not in {"small.en", "medium.en"}:
            raise ValueError("model_size must be either 'small.en' or 'medium.en'")
        if self.vad_interval_sec < 0.05:
            raise ValueError("VAD execution frequency must be at most 20 Hz")
        if self.speaker_interval_sec < 0.2:
            raise ValueError("Speaker embedding frequency must be at most 5 Hz")
        if self.min_speaker_window_sec <= 0:
            raise ValueError("min_speaker_window_sec must be positive")
        if self.speaker_window_sec < self.min_speaker_window_sec:
            raise ValueError("speaker_window_sec must be >= min_speaker_window_sec")
        if self.chunk_sec <= 0:
            raise ValueError("chunk_sec must be positive")
        if self.max_buffer_sec <= 0:
            raise ValueError("max_buffer_sec must be positive")
        if self.endpoint_silence_sec <= 0:
            raise ValueError("endpoint_silence_sec must be positive")
        if self.local_agreement_n < 1:
            raise ValueError("local_agreement_n must be >= 1")
        if self.asr_device not in {"auto", "cuda", "cpu"}:
            raise ValueError("asr_device must be one of: auto, cuda, cpu")
