from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

from .asr import WhisperASR
from .audio_utils import (
    extract_wav_if_needed,
    load_wav_mono_float32,
    make_audio_window,
    round_seconds,
)
from .config import TARGET_CLIPS, StreamingConfig
from .renderer import SubtitleSnapshot, render_subtitled_video
from .speaker import SpeakerAttributor
from .stabilizer import LocalAgreementStabilizer
from .vad import SileroVAD

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class SegmentRecord:
    clip: str
    speaker: str
    start: float
    end: float
    commit: float
    text: str

    def to_json(self) -> dict:
        row = asdict(self)
        row["start"] = round_seconds(row["start"])
        row["end"] = round_seconds(row["end"])
        row["commit"] = round_seconds(row["commit"])
        return row


class StreamingClipProcessor:
    def __init__(
        self,
        clip: str,
        data_dir: Path,
        output_dir: Path,
        config: StreamingConfig,
        vad: SileroVAD,
        asr: WhisperASR,
    ) -> None:
        self.clip = clip
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.config = config
        self.vad = vad
        self.asr = asr
        self.speaker = SpeakerAttributor(
            clip=clip,
            data_dir=data_dir,
            sample_rate=config.sample_rate,
            model_name=config.pyannote_model,
            debug_fallback=config.debug_speaker_fallback,
            min_window_sec=config.min_speaker_window_sec,
        )
        self.stabilizer = LocalAgreementStabilizer(config.local_agreement_n)
        self.snapshots: list[SubtitleSnapshot] = []
        self.segments: list[SegmentRecord] = []

        self.current_speaker = "A"
        self.active_start_sample: int | None = None
        self.last_speech_sample: int | None = None
        self.last_decode_time = -1e9
        self.last_snapshot_time = -1e9
        self.silence_duration = 0.0

    def process(self) -> tuple[list[SegmentRecord], list[SubtitleSnapshot]]:
        mp4_path = self.data_dir / f"{self.clip}_raw.mp4"
        wav_path = self.data_dir / f"{self.clip}.wav"
        validate_clip_inputs(self.clip, self.data_dir)
        extract_wav_if_needed(mp4_path, wav_path, self.config.sample_rate)
        audio, sample_rate = load_wav_mono_float32(wav_path, self.config.sample_rate)

        total_samples = len(audio)
        step_samples = max(1, int(round(self.config.vad_interval_sec * sample_rate)))
        decode_interval_samples = int(round(self.config.decode_interval_sec * sample_rate))
        speaker_interval_samples = int(round(self.config.speaker_interval_sec * sample_rate))
        snapshot_interval_samples = int(round(self.config.chunk_sec * sample_rate))
        max_buffer_samples = int(round(self.config.max_buffer_sec * sample_rate))

        next_decode_sample = decode_interval_samples
        next_speaker_sample = speaker_interval_samples
        next_snapshot_sample = 0
        current_sample = 0
        LOGGER.info("Starting streaming simulation for %s duration=%.2fs", self.clip, total_samples / sample_rate)

        while current_sample < total_samples:
            current_sample = min(total_samples, current_sample + step_samples)
            current_time = current_sample / sample_rate

            vad_start = max(0, current_sample - step_samples)
            vad_window = make_audio_window(audio, sample_rate, vad_start, current_sample, current_sample)
            speech, vad_prob = self.vad.is_speech(vad_window)
            self._update_speech_state(speech, vad_start, current_sample, sample_rate)
            LOGGER.debug(
                "%s t=%.2f vad=%s prob=%.3f silence=%.2f",
                self.clip,
                current_time,
                speech,
                vad_prob,
                self.silence_duration,
            )

            if current_sample >= next_speaker_sample and self.active_start_sample is not None:
                self._run_speaker(audio, sample_rate, current_sample)
                next_speaker_sample += speaker_interval_samples

            if current_sample >= next_decode_sample:
                should_decode = self.active_start_sample is not None and (
                    speech or self.stabilizer.has_committed or self.stabilizer.has_partial
                )
                if should_decode:
                    self._run_asr(audio, sample_rate, current_sample, max_buffer_samples)
                next_decode_sample += decode_interval_samples

            self._maybe_finalize(audio, sample_rate, current_sample, max_buffer_samples)

            if current_sample >= next_snapshot_sample:
                self._snapshot(current_time)
                next_snapshot_sample += snapshot_interval_samples

        if self.active_start_sample is not None and (
            self.stabilizer.has_committed or self.stabilizer.has_partial
        ):
            self._finalize("end_of_clip", total_samples / sample_rate)

        self._snapshot(total_samples / sample_rate)
        return self.segments, self.snapshots

    def _update_speech_state(
        self,
        speech: bool,
        vad_start: int,
        current_sample: int,
        sample_rate: int,
    ) -> None:
        if speech:
            if self.active_start_sample is None:
                self.active_start_sample = vad_start
            self.last_speech_sample = current_sample
            self.silence_duration = 0.0
            return

        if self.active_start_sample is not None and self.last_speech_sample is not None:
            self.silence_duration = max(0.0, (current_sample - self.last_speech_sample) / sample_rate)

    def _run_speaker(self, audio, sample_rate: int, current_sample: int) -> None:
        assert self.active_start_sample is not None
        window_samples = int(round(self.config.speaker_window_sec * sample_rate))
        min_window_samples = int(round(self.config.min_speaker_window_sec * sample_rate))
        start = max(self.active_start_sample, current_sample - window_samples)
        if current_sample - start < min_window_samples:
            LOGGER.debug(
                "%s t=%.2f skipping speaker embedding: %.2fs window is shorter than %.2fs minimum",
                self.clip,
                current_sample / sample_rate,
                (current_sample - start) / sample_rate,
                self.config.min_speaker_window_sec,
            )
            return
        window = make_audio_window(audio, sample_rate, start, current_sample, current_sample)
        speaker, sim_a, sim_b = self.speaker.identify(window)
        if speaker != self.current_speaker and self.stabilizer.has_committed:
            self._finalize("speaker_change", current_sample / sample_rate)
            self.active_start_sample = start
        self.current_speaker = speaker
        LOGGER.debug(
            "%s t=%.2f speaker=%s sim_a=%.3f sim_b=%.3f",
            self.clip,
            current_sample / sample_rate,
            speaker,
            sim_a,
            sim_b,
        )

    def _run_asr(self, audio, sample_rate: int, current_sample: int, max_buffer_samples: int) -> None:
        assert self.active_start_sample is not None
        start = max(self.active_start_sample, current_sample - max_buffer_samples)
        window = make_audio_window(audio, sample_rate, start, current_sample, current_sample)
        result = self.asr.transcribe(window)
        state = self.stabilizer.update(result.text)
        self.last_decode_time = current_sample / sample_rate
        LOGGER.info(
            "%s t=%.2f speaker=%s asr=%r committed=%r partial=%r",
            self.clip,
            current_sample / sample_rate,
            self.current_speaker,
            result.text,
            state.committed_text,
            state.partial_text,
        )

    def _maybe_finalize(self, audio, sample_rate: int, current_sample: int, max_buffer_samples: int) -> None:
        if self.active_start_sample is None:
            return
        current_time = current_sample / sample_rate
        active_len = current_sample - self.active_start_sample
        committed = self.stabilizer.committed_text

        if active_len >= max_buffer_samples:
            if self.config.flush_partial_on_finalize and self.stabilizer.has_partial:
                state = self.stabilizer.flush_partial()
                LOGGER.info(
                    "%s t=%.2f flushed partial before max_buffer finalize: %r",
                    self.clip,
                    current_time,
                    state.newly_committed_text,
                )
            if self.stabilizer.has_committed:
                self._finalize("max_buffer", current_time)
            else:
                LOGGER.warning("%s t=%.2f resetting uncommitted overlong buffer", self.clip, current_time)
                self._reset_active_state()
            return

        if not committed:
            return

        if self.silence_duration >= self.config.endpoint_silence_sec:
            if current_time - self.last_decode_time >= self.config.decode_interval_sec:
                self._run_asr(audio, sample_rate, current_sample, max_buffer_samples)
            if self.config.flush_partial_on_finalize and self.stabilizer.has_partial:
                state = self.stabilizer.flush_partial()
                LOGGER.info(
                    "%s t=%.2f flushed partial before endpoint finalize: %r",
                    self.clip,
                    current_time,
                    state.newly_committed_text,
                )
            self._finalize("endpoint_silence", current_time)
            return

        if self.silence_duration > 0.2 and committed.endswith((".", "?", "!")):
            if self.config.flush_partial_on_finalize and self.stabilizer.has_partial:
                state = self.stabilizer.flush_partial()
                LOGGER.info(
                    "%s t=%.2f flushed partial before punctuation finalize: %r",
                    self.clip,
                    current_time,
                    state.newly_committed_text,
                )
            self._finalize("punctuation_silence", current_time)

    def _finalize(self, reason: str, current_time: float) -> None:
        if self.active_start_sample is None:
            return
        if self.config.flush_partial_on_finalize and self.stabilizer.has_partial:
            state = self.stabilizer.flush_partial()
            LOGGER.info(
                "%s t=%.2f flushed partial before %s finalize: %r",
                self.clip,
                current_time,
                reason,
                state.newly_committed_text,
            )
        if not self.stabilizer.has_committed:
            self._reset_active_state()
            return

        start = self.active_start_sample / self.config.sample_rate
        end = (
            self.last_speech_sample / self.config.sample_rate
            if self.last_speech_sample is not None
            else current_time
        )
        text = self.stabilizer.committed_text
        if not text:
            self._reset_active_state()
            return

        record = SegmentRecord(
            clip=self.clip,
            speaker=self.current_speaker,
            start=start,
            end=max(start, end),
            commit=current_time,
            text=text,
        )
        self.segments.append(record)
        LOGGER.info("%s finalized reason=%s segment=%s", self.clip, reason, record.to_json())
        self._snapshot(current_time)
        self._reset_active_state()

    def _reset_active_state(self) -> None:
        self.active_start_sample = None
        self.last_speech_sample = None
        self.silence_duration = 0.0
        self.stabilizer.reset()

    def _snapshot(self, current_time: float) -> None:
        if current_time <= self.last_snapshot_time:
            return
        self.last_snapshot_time = current_time
        self.snapshots.append(
            SubtitleSnapshot(
                time=current_time,
                speaker=self.current_speaker,
                committed_text=self.stabilizer.committed_text,
                partial_text=self.stabilizer.partial_text,
            )
        )


def validate_clip_inputs(clip: str, data_dir: Path) -> None:
    if clip not in TARGET_CLIPS:
        raise ValueError(f"{clip} is not a target clip. Allowed clips: {', '.join(TARGET_CLIPS)}")
    required = [
        data_dir / f"{clip}_raw.mp4",
        data_dir / f"{clip}_spkA_embedding.npy",
        data_dir / f"{clip}_spkB_embedding.npy",
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(str(path) for path in missing))


def write_annotations(output_dir: Path, all_segments: list[SegmentRecord], by_clip: dict[str, list[SegmentRecord]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    combined = [segment.to_json() for segment in all_segments]
    (output_dir / "annotation.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    for clip, segments in by_clip.items():
        rows = [segment.to_json() for segment in segments]
        (output_dir / f"{clip}_annotation.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Streaming ASR subtitle baseline")
    parser.add_argument("--data_dir", type=Path, default=Path("dataset"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs"))
    parser.add_argument("--clips", nargs="+", default=list(TARGET_CLIPS), help="Target clips such as clip00 clip01")
    parser.add_argument("--model_size", default="small.en", choices=["small.en", "medium.en"])
    parser.add_argument("--chunk_sec", type=float, default=0.5)
    parser.add_argument("--decode_interval_sec", type=float, default=None)
    parser.add_argument("--vad_interval_sec", type=float, default=0.05)
    parser.add_argument("--speaker_interval_sec", type=float, default=0.5)
    parser.add_argument("--speaker_window_sec", type=float, default=2.0)
    parser.add_argument("--min_speaker_window_sec", type=float, default=1.0)
    parser.add_argument("--max_buffer_sec", type=float, default=12.0)
    parser.add_argument("--endpoint_silence_sec", type=float, default=0.8)
    parser.add_argument("--local_agreement_n", type=int, default=2)
    parser.add_argument("--debug_speaker_fallback", action="store_true")
    parser.add_argument("--pyannote_model", default="pyannote/embedding")
    parser.add_argument("--asr_device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--asr_compute_type", default=None)
    parser.add_argument("--log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(message)s")

    decode_interval = args.decode_interval_sec
    if decode_interval is None:
        decode_interval = 1.0 if args.model_size == "medium.en" else 0.5

    config = StreamingConfig(
        chunk_sec=args.chunk_sec,
        decode_interval_sec=decode_interval,
        vad_interval_sec=args.vad_interval_sec,
        speaker_interval_sec=args.speaker_interval_sec,
        speaker_window_sec=args.speaker_window_sec,
        min_speaker_window_sec=args.min_speaker_window_sec,
        max_buffer_sec=args.max_buffer_sec,
        endpoint_silence_sec=args.endpoint_silence_sec,
        local_agreement_n=args.local_agreement_n,
        model_size=args.model_size,
        debug_speaker_fallback=args.debug_speaker_fallback,
        pyannote_model=args.pyannote_model,
        asr_device=args.asr_device,
        asr_compute_type=args.asr_compute_type,
    )
    config.validate()

    clips = list(dict.fromkeys(args.clips))
    for clip in clips:
        validate_clip_inputs(clip, args.data_dir)
        extract_wav_if_needed(
            args.data_dir / f"{clip}_raw.mp4",
            args.data_dir / f"{clip}.wav",
            config.sample_rate,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    vad = SileroVAD(sample_rate=config.sample_rate, threshold=config.vad_threshold)
    asr = WhisperASR(config)

    all_segments: list[SegmentRecord] = []
    by_clip: dict[str, list[SegmentRecord]] = {}
    for clip in clips:
        processor = StreamingClipProcessor(clip, args.data_dir, args.output_dir, config, vad, asr)
        segments, snapshots = processor.process()
        by_clip[clip] = segments
        all_segments.extend(segments)
        render_subtitled_video(
            input_video=args.data_dir / f"{clip}_raw.mp4",
            output_video=args.output_dir / f"{clip}_subtitled.mp4",
            snapshots=snapshots,
        )

    write_annotations(args.output_dir, all_segments, by_clip)
    LOGGER.info("Wrote %s and per-clip annotation files", args.output_dir / "annotation.json")


if __name__ == "__main__":
    main()
