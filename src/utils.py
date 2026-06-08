from __future__ import annotations

from pathlib import Path
import shutil
import json
from typing import Any


SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if it does not already exist."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def clear_directory(path: str | Path) -> Path:
    """Remove all files and folders inside a directory, then recreate it."""
    directory = Path(path)
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def is_supported_video(filename: str) -> bool:
    """Check whether a filename has a supported video extension."""
    return Path(filename).suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS


def save_uploaded_file(uploaded_file: Any, upload_dir: str | Path) -> Path:
    """Save a Streamlit uploaded file to disk."""
    ensure_dir(upload_dir)
    file_path = Path(upload_dir) / uploaded_file.name

    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    return file_path


def save_json(data: Any, output_path: str | Path) -> Path:
    """Save structured data as a JSON file."""
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return output_path


def safe_float(value: Any, digits: int = 3) -> float:
    """Safely convert a value to a rounded float."""
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return 0.0
