from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.detector import YOLODetector
from src.utils import clear_directory, ensure_dir, is_supported_video, save_json, save_uploaded_file
from src.video_processor import extract_frames, get_video_info
from src.workflow_checker import build_detection_summary, generate_workflow_warnings


PROJECT_ROOT = Path(__file__).parent
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
FRAME_DIR = PROJECT_ROOT / "data" / "frames"
DETECTION_DIR = PROJECT_ROOT / "outputs" / "detections"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"


st.set_page_config(
    page_title="Construction CV Prototype",
    page_icon="🏗️",
    layout="wide",
)


@st.cache_resource
def load_detector(model_name: str, confidence_threshold: float) -> YOLODetector:
    """Load YOLO model once and reuse it during the Streamlit session."""
    return YOLODetector(model_name=model_name, confidence_threshold=confidence_threshold)


def flatten_detections(detection_results: list[dict]) -> pd.DataFrame:
    rows = []
    for result in detection_results:
        frame_name = Path(result.get("frame_path", "")).name
        for det in result.get("detections", []):
            rows.append(
                {
                    "frame": frame_name,
                    "label": det.get("label"),
                    "confidence": det.get("confidence"),
                    "bbox_xyxy": det.get("bbox_xyxy"),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    st.title("Construction Site Video Analysis Prototype")
    st.caption(
        "A computer vision prototype for video upload, frame extraction, "
        "YOLO-based object detection, workflow checking, and result display."
    )

    with st.sidebar:
        st.header("Settings")
        model_name = st.text_input("YOLO model", value="yolov8n.pt")
        confidence_threshold = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
        interval_seconds = st.slider("Frame extraction interval (seconds)", 0.5, 10.0, 2.0, 0.5)
        max_frames = st.slider("Maximum frames to analyse", 1, 100, 20, 1)

    st.subheader("1. Upload Construction Site Video")
    uploaded_file = st.file_uploader(
        "Upload a construction site video",
        type=["mp4", "avi", "mov", "mkv", "wmv"],
    )

    if uploaded_file is None:
        st.info("Upload a video to start the analysis.")
        return

    if not is_supported_video(uploaded_file.name):
        st.error("Unsupported video format. Please upload MP4, AVI, MOV, MKV, or WMV.")
        return

    ensure_dir(UPLOAD_DIR)
    clear_directory(FRAME_DIR)
    clear_directory(DETECTION_DIR)
    ensure_dir(REPORT_DIR)

    video_path = save_uploaded_file(uploaded_file, UPLOAD_DIR)
    st.success(f"Video uploaded: {video_path.name}")

    try:
        video_info = get_video_info(video_path)
        st.write("Video information")
        st.json(video_info)
    except Exception as exc:
        st.error(f"Could not read video information: {exc}")
        return

    if st.button("Run Analysis", type="primary"):
        try:
            with st.spinner("Extracting frames..."):
                frame_metadata = extract_frames(
                    video_path=video_path,
                    output_dir=FRAME_DIR,
                    interval_seconds=interval_seconds,
                    max_frames=max_frames,
                    resize_width=960,
                )

            if not frame_metadata:
                st.warning("No frames were extracted from the video.")
                return

            st.subheader("2. Extracted Frames")
            st.write(f"{len(frame_metadata)} frames extracted.")
            st.dataframe(pd.DataFrame(frame_metadata), use_container_width=True)

            frame_paths = [item["frame_path"] for item in frame_metadata]

            with st.spinner("Loading YOLO model and running object detection..."):
                detector = load_detector(model_name, confidence_threshold)
                detection_results = detector.detect_frames(frame_paths, DETECTION_DIR)

            summary = build_detection_summary(detection_results)
            warnings = generate_workflow_warnings(detection_results)

            report = {
                "video_info": video_info,
                "frame_metadata": frame_metadata,
                "detection_summary": summary,
                "warnings": warnings,
                "detection_results": detection_results,
            }
            report_path = REPORT_DIR / "analysis_report.json"
            save_json(report, report_path)

            st.subheader("3. Detection Summary")
            st.json(summary)

            detections_df = flatten_detections(detection_results)
            if not detections_df.empty:
                st.dataframe(detections_df, use_container_width=True)
            else:
                st.warning("No object detections were found in the extracted frames.")

            st.subheader("4. Annotated Detection Results")
            for result in detection_results:
                annotated_path = result.get("annotated_path")
                if annotated_path and Path(annotated_path).exists():
                    st.image(annotated_path, caption=Path(annotated_path).name, use_container_width=True)

            st.subheader("5. Workflow and Quality-Control Warnings")
            if warnings:
                for warning in warnings:
                    st.warning(warning)
            else:
                st.success("No workflow warning was generated from the selected frames.")

            st.subheader("6. Report")
            st.write(f"Analysis report saved to: `{report_path}`")
            st.download_button(
                label="Download analysis report",
                data=Path(report_path).read_text(encoding="utf-8"),
                file_name="analysis_report.json",
                mime="application/json",
            )

        except Exception as exc:
            st.error(f"Analysis failed: {exc}")


if __name__ == "__main__":
    main()
