from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio_utils import AudioWindow
from .config import StreamingConfig
from .stabilizer import normalize_text

LOGGER = logging.getLogger(__name__)


def _add_windows_dll_search_dirs() -> None:
    if sys.platform != "win32":
        return

    candidates = [
        Path(sys.prefix) / "Library" / "bin",
    ]
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        candidates.append(Path(conda_prefix) / "Library" / "bin")
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        candidates.append(Path(cuda_path) / "bin")

    for path in candidates:
        if not path.exists():
            continue
        path_text = str(path)
        try:
            os.add_dll_directory(path_text)
        except (AttributeError, OSError):
            pass
        current_path = os.environ.get("PATH", "")
        if path_text.lower() not in current_path.lower():
            os.environ["PATH"] = path_text + os.pathsep + current_path


@dataclass(frozen=True)
class WordTiming:
    word: str
    start: float | None
    end: float | None


@dataclass(frozen=True)
class ASRSegment:
    text: str
    start: float
    end: float
    words: list[WordTiming]


@dataclass(frozen=True)
class ASRResult:
    text: str
    segments: list[ASRSegment]


class WhisperASR:
    def __init__(self, config: StreamingConfig) -> None:
        try:
            _add_windows_dll_search_dirs()
            import torch
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper and torch are required for ASR. "
                "Install requirements.txt before running generation."
            ) from exc

        self.config = config
        if config.asr_device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = config.asr_device

        if config.asr_compute_type:
            self.compute_type = config.asr_compute_type
        else:
            self.compute_type = "float16" if self.device == "cuda" else "int8"
        LOGGER.info(
            "Loading faster-whisper model=%s device=%s compute_type=%s",
            config.model_size,
            self.device,
            self.compute_type,
        )
        self.model = WhisperModel(
            config.model_size,
            device=self.device,
            compute_type=self.compute_type,
        )

    def transcribe(self, window: AudioWindow) -> ASRResult:
        window.assert_streaming_safe("ASR")
        if window.samples.size == 0:
            return ASRResult(text="", segments=[])

        audio = np.asarray(window.samples, dtype=np.float32)
        try:
            segments_iter, _info = self.model.transcribe(
                audio,
                language="en",
                beam_size=1,
                best_of=1,
                temperature=0.0,
                word_timestamps=True,
                vad_filter=False,
                condition_on_previous_text=False,
            )
        except RuntimeError as exc:
            message = str(exc)
            if "cublas64_12.dll" in message or "CUDA" in message:
                raise RuntimeError(
                    "faster-whisper CUDA execution failed. Your CTranslate2 install needs "
                    "CUDA runtime DLLs that are not available on PATH. Re-run with "
                    "--asr_device cpu --asr_compute_type int8, or install a CUDA runtime "
                    "compatible with your ctranslate2/faster-whisper build."
                ) from exc
            raise

        segments: list[ASRSegment] = []
        texts: list[str] = []
        for segment in segments_iter:
            text = normalize_text(segment.text)
            if not text:
                continue
            texts.append(text)
            words: list[WordTiming] = []
            for word in getattr(segment, "words", None) or []:
                words.append(
                    WordTiming(
                        word=normalize_text(word.word),
                        start=None if word.start is None else window.start_sec + float(word.start),
                        end=None if word.end is None else window.start_sec + float(word.end),
                    )
                )
            segments.append(
                ASRSegment(
                    text=text,
                    start=window.start_sec + float(segment.start),
                    end=window.start_sec + float(segment.end),
                    words=words,
                )
            )

        return ASRResult(text=normalize_text(" ".join(texts)), segments=segments)
