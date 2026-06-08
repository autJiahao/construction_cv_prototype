from __future__ import annotations

from typing import Any


CONSTRUCTION_ACTIVITY_HINTS = {
    "general_site_activity": {"person", "truck", "car", "bus", "motorcycle"},
    "equipment_or_vehicle": {"truck", "car", "bus", "motorcycle", "forklift", "crane", "excavator"},
    "tools_or_objects": {"backpack", "handbag", "suitcase", "bottle", "knife", "scissors", "chair", "bench"},
    # These classes may not exist in general COCO YOLO models.
    # They are included for future construction-specific model training.
    "reinforcement_or_tendon": {
        "rebar", "reinforcement", "steel bar", "tendon", "duct", "cable", "post tensioning", "post-tensioning",
    },
    "concrete_pouring": {"concrete truck", "mixer truck", "concrete pump", "pump", "hose", "concrete"},
    "inspection": {"person", "cell phone", "camera"},
}


def collect_detected_labels(detection_results: list[dict[str, Any]]) -> set[str]:
    labels: set[str] = set()
    for frame_result in detection_results:
        for detection in frame_result.get("detections", []):
            labels.add(str(detection.get("label", "")).lower())
    return labels


def match_activity_groups(labels: set[str]) -> dict[str, bool]:
    activity_matches = {}
    for group_name, group_labels in CONSTRUCTION_ACTIVITY_HINTS.items():
        activity_matches[group_name] = bool(labels.intersection({x.lower() for x in group_labels}))
    return activity_matches


def generate_workflow_warnings(detection_results: list[dict[str, Any]]) -> list[str]:
    """Generate possible workflow or quality-control warnings. These are review suggestions only."""
    labels = collect_detected_labels(detection_results)
    activity_matches = match_activity_groups(labels)

    warnings: list[str] = []

    has_general_activity = activity_matches.get("general_site_activity", False)
    has_reinforcement_or_tendon = activity_matches.get("reinforcement_or_tendon", False)
    has_concrete_pouring = activity_matches.get("concrete_pouring", False)
    has_equipment_or_vehicle = activity_matches.get("equipment_or_vehicle", False)

    if has_concrete_pouring and not has_reinforcement_or_tendon:
        warnings.append(
            "Possible sequence issue: concrete pouring-related evidence appears, "
            "but reinforcement or tendon-related evidence has not been detected. "
            "Please review whether reinforcement placement and tendon installation were completed."
        )

    if has_equipment_or_vehicle and not has_general_activity:
        warnings.append(
            "Review suggestion: equipment or vehicles were detected, but limited worker activity was detected. "
            "Please review whether the frame contains enough visual evidence for construction progress checking."
        )

    if not labels:
        warnings.append(
            "No objects were detected in the selected frames. "
            "Please check video quality, lighting, camera angle, and frame selection."
        )

    if has_general_activity and not has_reinforcement_or_tendon and not has_concrete_pouring:
        warnings.append(
            "General site activity was detected, but no PT-specific visual evidence was detected. "
            "This may be caused by the use of a general pre-trained YOLO model. "
            "Further review or construction-specific model training may be required."
        )

    return warnings


def build_detection_summary(detection_results: list[dict[str, Any]]) -> dict[str, Any]:
    total_frames = len(detection_results)
    total_detections = 0
    object_counts: dict[str, int] = {}

    for frame_result in detection_results:
        detections = frame_result.get("detections", [])
        total_detections += len(detections)
        for label, count in frame_result.get("object_counts", {}).items():
            object_counts[label] = object_counts.get(label, 0) + int(count)

    return {
        "total_frames_analyzed": total_frames,
        "total_detections": total_detections,
        "object_counts": object_counts,
    }
