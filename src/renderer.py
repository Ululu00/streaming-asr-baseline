from __future__ import annotations

import bisect
import logging
from dataclasses import dataclass
from pathlib import Path

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class SubtitleSnapshot:
    time: float
    speaker: str
    committed_text: str
    partial_text: str


def render_subtitled_video(
    input_video: Path,
    output_video: Path,
    snapshots: list[SubtitleSnapshot],
) -> None:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("opencv-python is required for video rendering.") from exc

    input_video = Path(input_video)
    output_video = Path(output_video)
    output_video.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {input_video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_video), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open output video writer: {output_video}")

    times = [snapshot.time for snapshot in snapshots]
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            current_time = frame_idx / fps
            snapshot_idx = bisect.bisect_right(times, current_time) - 1
            if snapshot_idx >= 0:
                _draw_snapshot(cv2, frame, snapshots[snapshot_idx])
            writer.write(frame)
            frame_idx += 1
    finally:
        cap.release()
        writer.release()
    LOGGER.info("Rendered %s", output_video)


def _draw_snapshot(cv2, frame, snapshot: SubtitleSnapshot) -> None:
    height, width = frame.shape[:2]
    committed = snapshot.committed_text.strip()
    partial = snapshot.partial_text.strip()
    if not committed and not partial:
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.55, min(width, height) / 1100.0)
    thickness = max(1, int(round(scale * 2)))
    margin = int(width * 0.04)
    max_width = width - 2 * margin

    lines: list[tuple[str, tuple[int, int, int]]] = []
    if committed:
        for line in _wrap_text(cv2, f"{snapshot.speaker}: {committed}", font, scale, thickness, max_width):
            lines.append((line, (245, 245, 245)))
    if partial:
        for line in _wrap_text(cv2, partial, font, scale, thickness, max_width):
            lines.append((line, (255, 190, 80)))
    if not lines:
        return

    line_height = int(34 * scale) + 12
    box_height = line_height * len(lines) + 2 * margin // 3
    y0 = max(0, height - box_height - int(height * 0.05))

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, y0), (width, height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    y = y0 + margin // 2 + line_height
    for text, color in lines:
        cv2.putText(frame, text, (margin, y), font, scale, color, thickness, cv2.LINE_AA)
        y += line_height


def _wrap_text(cv2, text: str, font, scale: float, thickness: int, max_width: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        width = cv2.getTextSize(candidate, font, scale, thickness)[0][0]
        if width <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines[-3:]

