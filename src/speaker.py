from __future__ import annotations

import logging
import os
from functools import wraps
from importlib import import_module
from inspect import signature
from pathlib import Path

import numpy as np

from .audio_utils import AudioWindow

LOGGER = logging.getLogger(__name__)


def _normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(embedding))
    if norm == 0.0:
        raise ValueError("Speaker embedding has zero norm")
    return embedding / norm


def _patch_hf_hub_download_compat() -> None:
    """Support pyannote versions that still pass use_auth_token to HF Hub.

    Newer huggingface_hub releases use token= instead. pyannote.audio 3.1.x can
    still call hf_hub_download(use_auth_token=...), so this small compatibility
    wrapper maps the old name to the new one when needed.
    """

    try:
        import huggingface_hub
    except ImportError:
        return

    current = huggingface_hub.hf_hub_download
    if "use_auth_token" in signature(current).parameters:
        return
    if getattr(current, "_slp_use_auth_token_compat", False):
        compat = current
    else:
        original = current

        @wraps(original)
        def compat(*args, **kwargs):
            if "use_auth_token" in kwargs:
                token = kwargs.pop("use_auth_token")
                if token is not None and "token" not in kwargs:
                    kwargs["token"] = token
            return original(*args, **kwargs)

        compat._slp_use_auth_token_compat = True  # type: ignore[attr-defined]

    huggingface_hub.hf_hub_download = compat
    for module_name in ("huggingface_hub.file_download", "pyannote.audio.core.model"):
        try:
            module = import_module(module_name)
        except ImportError:
            continue
        if hasattr(module, "hf_hub_download"):
            setattr(module, "hf_hub_download", compat)


class SpeakerAttributor:
    def __init__(
        self,
        clip: str,
        data_dir: Path,
        sample_rate: int = 16000,
        model_name: str = "pyannote/embedding",
        debug_fallback: bool = False,
        min_window_sec: float = 1.0,
    ) -> None:
        self.clip = clip
        self.sample_rate = sample_rate
        self.debug_fallback = debug_fallback
        self.min_samples = max(1, int(round(min_window_sec * sample_rate)))
        self.last_speaker = "A"
        self.embedding_a = _normalize_embedding(np.load(Path(data_dir) / f"{clip}_spkA_embedding.npy"))
        self.embedding_b = _normalize_embedding(np.load(Path(data_dir) / f"{clip}_spkB_embedding.npy"))
        self.inference = self._load_pyannote(model_name)

    def _load_pyannote(self, model_name: str):
        try:
            import torch

            _patch_hf_hub_download_compat()
            from pyannote.audio import Inference
            _patch_hf_hub_download_compat()
        except ImportError as exc:
            if self.debug_fallback:
                LOGGER.warning(
                    "pyannote.audio is unavailable; debug speaker fallback will label all speech as A"
                )
                return None
            raise RuntimeError(
                "pyannote.audio is required for normal speaker attribution. "
                "Install requirements.txt and configure Hugging Face access, or pass "
                "--debug_speaker_fallback only for debugging."
            ) from exc

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
        if token and "HF_TOKEN" not in os.environ:
            os.environ["HF_TOKEN"] = token

        try:
            inference = Inference(model_name, window="whole")
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            inference.to(device)
            LOGGER.info("Loaded pyannote speaker embedding model=%s device=%s", model_name, device)
            return inference
        except Exception as exc:
            if self.debug_fallback:
                LOGGER.warning(
                    "Could not load pyannote speaker model; debug speaker fallback will label all speech as A: %s",
                    exc,
                )
                return None
            raise RuntimeError(
                f"Failed to load pyannote speaker embedding model '{model_name}'. "
                "Check that HF_TOKEN/HUGGINGFACE_TOKEN is set, that you accepted the "
                "model terms on Hugging Face if the repo is gated, and that your "
                f"pyannote.audio/huggingface_hub versions are compatible. Original error: {exc!r}"
            ) from exc

    def identify(self, window: AudioWindow) -> tuple[str, float, float]:
        window.assert_streaming_safe("speaker")
        if self.inference is None:
            self.last_speaker = "A"
            return "A", 0.0, 0.0
        if window.samples.size == 0:
            return self.last_speaker, 0.0, 0.0
        if window.samples.size < self.min_samples:
            LOGGER.debug(
                "Skipping speaker embedding for %s: %.3fs is shorter than minimum %.3fs",
                self.clip,
                window.samples.size / self.sample_rate,
                self.min_samples / self.sample_rate,
            )
            return self.last_speaker, 0.0, 0.0

        try:
            import torch

            waveform = torch.from_numpy(np.asarray(window.samples, dtype=np.float32)).unsqueeze(0)
            payload = {"waveform": waveform, "sample_rate": self.sample_rate}
            embedding = self.inference(payload)
        except Exception as exc:
            if self.debug_fallback:
                LOGGER.warning("Speaker embedding failed; debug fallback labels this window as A: %s", exc)
                self.last_speaker = "A"
                return "A", 0.0, 0.0
            raise RuntimeError("pyannote speaker embedding failed during streaming inference.") from exc

        data = getattr(embedding, "data", embedding)
        data = np.asarray(data, dtype=np.float32)
        if data.ndim > 1:
            data = data.reshape(-1, data.shape[-1]).mean(axis=0)
        current = _normalize_embedding(data)
        sim_a = float(np.dot(current, self.embedding_a))
        sim_b = float(np.dot(current, self.embedding_b))
        self.last_speaker = "A" if sim_a >= sim_b else "B"
        return self.last_speaker, sim_a, sim_b
