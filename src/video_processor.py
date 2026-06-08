from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2

from .utils import ensure_dir


def extract_frames(
    video_path: str | Path,
    output_dir: str | Path,
    interval_seconds: float = 2.0,
    max_frames: int = 30,
    resize_width: int | None = 960,
) -> list[dict[str, Any]]:
    """
    Extract selected frames from a video.
    """
    video_path = Path(video_path)
    output_dir = ensure_dir(output_dir)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 0:
        fps = 25.0

    frame_step = max(1, int(fps * interval_seconds))
    extracted_frames: list[dict[str, Any]] = []
    frame_index = 0
    saved_count = 0

    while cap.isOpened() and saved_count < max_frames:
        success, frame = cap.read()
        if not success:
            break

        if frame_index % frame_step == 0:
            timestamp_seconds = frame_index / fps

            if resize_width is not None and frame.shape[1] > resize_width:
                height, width = frame.shape[:2]
                ratio = resize_width / width
                new_height = int(height * ratio)
                frame = cv2.resize(frame, (resize_width, new_height))

            frame_filename = f"frame_{saved_count + 1:04d}.jpg"
            frame_path = output_dir / frame_filename
            cv2.imwrite(str(frame_path), frame)

            extracted_frames.append(
                {
                    "frame_number": saved_count + 1,
                    "original_frame_index": frame_index,
                    "timestamp_seconds": round(timestamp_seconds, 2),
                    "frame_path": str(frame_path),
                    "frame_filename": frame_filename,
                }
            )
            saved_count += 1

        frame_index += 1

    cap.release()
    return extracted_frames


def get_video_info(video_path: str | Path) -> dict[str, Any]:
    """Return basic video metadata."""
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration_seconds = total_frames / fps if fps else 0

    cap.release()
    return {
        "filename": video_path.name,
        "fps": round(float(fps), 2),
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "duration_seconds": round(duration_seconds, 2),
    }
