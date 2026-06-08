from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .utils import ensure_dir, safe_float


class YOLODetector:
    """Wrapper for YOLO object detection using Ultralytics YOLO."""

    def __init__(self, model_name: str = "yolov8n.pt", confidence_threshold: float = 0.25):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Ultralytics is not installed. Install it with: pip install ultralytics"
            ) from exc

        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.model = YOLO(model_name)

    def detect_frame(self, frame_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
        frame_path = Path(frame_path)
        output_dir = ensure_dir(output_dir)

        results = self.model.predict(
            source=str(frame_path),
            conf=self.confidence_threshold,
            save=False,
            verbose=False,
        )

        if not results:
            return {
                "frame_path": str(frame_path),
                "annotated_path": "",
                "detections": [],
                "object_counts": {},
            }

        result = results[0]
        detections: list[dict[str, Any]] = []
        object_counts: dict[str, int] = {}

        for box in result.boxes:
            class_id = int(box.cls[0])
            label = result.names.get(class_id, str(class_id))
            confidence = safe_float(box.conf[0], 3)
            xyxy = box.xyxy[0].tolist()

            detection = {
                "label": label,
                "confidence": confidence,
                "bbox_xyxy": [safe_float(v, 2) for v in xyxy],
            }
            detections.append(detection)
            object_counts[label] = object_counts.get(label, 0) + 1

        annotated_image = result.plot()
        annotated_filename = f"{frame_path.stem}_detected.jpg"
        annotated_path = output_dir / annotated_filename

        if isinstance(annotated_image, np.ndarray):
            cv2.imwrite(str(annotated_path), cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))

        return {
            "frame_path": str(frame_path),
            "annotated_path": str(annotated_path),
            "detections": detections,
            "object_counts": object_counts,
        }

    def detect_frames(self, frame_paths: list[str | Path], output_dir: str | Path) -> list[dict[str, Any]]:
        all_results = []
        for frame_path in frame_paths:
            all_results.append(self.detect_frame(frame_path, output_dir))
        return all_results
