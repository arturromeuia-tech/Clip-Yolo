"""
Video processing utilities:
- Extract representative frame(s) from an MP4.
- Crop an MP4 to a given bounding box using FFmpeg.
"""
import subprocess
import json
import shutil
from pathlib import Path
from typing import Tuple
import cv2
import numpy as np


def _ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise EnvironmentError("ffmpeg is not installed or not on PATH")
    return path


def get_video_info(video_path: Path) -> dict:
    """Return duration, width, height, fps via ffprobe."""
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_streams", str(video_path)
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    data = json.loads(out.stdout)
    video_stream = next(
        (s for s in data["streams"] if s.get("codec_type") == "video"), None
    )
    if not video_stream:
        raise ValueError("No video stream found")

    w = int(video_stream["width"])
    h = int(video_stream["height"])
    duration = float(video_stream.get("duration", 0))
    fps_raw = video_stream.get("avg_frame_rate", "30/1")
    num, den = fps_raw.split("/")
    fps = float(num) / float(den) if float(den) else 30.0

    return {"width": w, "height": h, "duration": duration, "fps": fps}


def extract_frame(video_path: Path, output_path: Path, strategy: str = "middle") -> np.ndarray:
    """
    Extract a representative frame from the video.

    strategy:
        "middle"     – frame at 50 % of duration
        "quarter"    – frame at 25 % of duration
        "sharpest"   – sample several frames and return the sharpest one
    """
    info = get_video_info(video_path)
    duration = info["duration"]

    if strategy == "middle":
        t = duration * 0.5
    elif strategy == "quarter":
        t = duration * 0.25
    elif strategy == "sharpest":
        return _extract_sharpest(video_path, info)
    else:
        t = duration * 0.5

    # Use ffmpeg to seek and dump one frame as PNG
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        _ffmpeg(), "-y",
        "-ss", str(t),
        "-i", str(video_path),
        "-frames:v", "1",
        "-q:v", "2",
        str(output_path)
    ]
    subprocess.run(cmd, capture_output=True, timeout=60)
    frame = cv2.imread(str(output_path))
    if frame is None:
        raise ValueError(f"Could not read extracted frame from {output_path}")
    return frame


def _extract_sharpest(video_path: Path, info: dict) -> np.ndarray:
    """Sample 10 evenly-spaced frames and return the sharpest (highest Laplacian variance)."""
    duration = info["duration"]
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sample_count = min(10, total_frames)
    indices = [int(i * total_frames / sample_count) for i in range(1, sample_count + 1)]

    best_frame = None
    best_score = -1

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        score = cv2.Laplacian(gray, cv2.CV_64F).var()
        if score > best_score:
            best_score = score
            best_frame = frame.copy()

    cap.release()
    if best_frame is None:
        raise ValueError("Could not extract any frame from the video")
    return best_frame


def crop_video(
    input_path: Path,
    output_path: Path,
    x1: int, y1: int, x2: int, y2: int,
    video_info: dict | None = None,
) -> Path:
    """
    Crop the MP4 to the given bounding box using FFmpeg's crop filter.
    The output preserves the original codec quality where possible.
    """
    if video_info is None:
        video_info = get_video_info(input_path)

    # Clamp to frame boundaries
    fw, fh = video_info["width"], video_info["height"]
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(fw, x2)
    y2 = min(fh, y2)

    cw = x2 - x1
    ch = y2 - y1

    # FFmpeg crop filter: crop=w:h:x:y
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        _ffmpeg(), "-y",
        "-i", str(input_path),
        "-vf", f"crop={cw}:{ch}:{x1}:{y1}",
        "-c:v", "libx264",
        "-crf", "18",
        "-preset", "fast",
        "-c:a", "aac",
        "-b:a", "128k",
        str(output_path)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg error:\n{result.stderr}")

    return output_path


def bbox_to_yolo(x1: int, y1: int, x2: int, y2: int, img_w: int, img_h: int) -> Tuple[float, float, float, float]:
    """Convert pixel bbox to YOLO normalised format (cx, cy, w, h)."""
    cx = ((x1 + x2) / 2) / img_w
    cy = ((y1 + y2) / 2) / img_h
    bw = (x2 - x1) / img_w
    bh = (y2 - y1) / img_h
    return round(cx, 6), round(cy, 6), round(bw, 6), round(bh, 6)
