"""
Clip detector: uses OpenCV heuristics first, then falls back to YOLO model.
A 'clip' is a rectangular video region superimposed/centered over the base video.
Once enough YOLO labels are accumulated a fine-tuned model is loaded automatically.
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Optional

# Ultralytics YOLO (YOLOv11n – latest nano model)
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

CUSTOM_MODEL_PATH = Path(__file__).parent.parent / "training" / "runs" / "detect" / "clip_model" / "weights" / "best.pt"
PRETRAINED_MODEL = "yolo11n.pt"   # auto-downloaded on first use


def _load_model() -> Optional[object]:
    """Load custom model if it exists, otherwise pretrained."""
    if not YOLO_AVAILABLE:
        return None
    if CUSTOM_MODEL_PATH.exists():
        return YOLO(str(CUSTOM_MODEL_PATH))
    return YOLO(PRETRAINED_MODEL)


# ─── Heuristic clip detection ─────────────────────────────────────────────────

def _detect_heuristic(frame: np.ndarray) -> Optional[dict]:
    """
    Detect the superimposed clip rectangle using edge/gradient analysis.

    Strategy:
    1. Compute the horizontal and vertical gradient sums across the frame.
    2. Find sharp transitions (edges) that span a significant portion of the frame.
    3. The innermost strong horizontal band and the leftmost/rightmost vertical
       transitions define the clip bounding box.
    """
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Gradient magnitude
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)

    # ---- Horizontal edges (rows with high horizontal gradient) ----
    row_scores = np.sum(magnitude, axis=1)   # shape (h,)
    row_scores_smooth = np.convolve(row_scores, np.ones(5) / 5, mode="same")

    row_threshold = np.percentile(row_scores_smooth, 85)
    candidate_rows = np.where(row_scores_smooth > row_threshold)[0]

    # ---- Vertical edges (cols with high vertical gradient) ----
    col_scores = np.sum(magnitude, axis=0)   # shape (w,)
    col_scores_smooth = np.convolve(col_scores, np.ones(5) / 5, mode="same")

    col_threshold = np.percentile(col_scores_smooth, 85)
    candidate_cols = np.where(col_scores_smooth > col_threshold)[0]

    if len(candidate_rows) < 2 or len(candidate_cols) < 2:
        return None

    # Take the extremes but only within the central 80 % of the frame
    margin_h = int(h * 0.10)
    margin_w = int(w * 0.10)
    valid_rows = candidate_rows[(candidate_rows > margin_h) & (candidate_rows < h - margin_h)]
    valid_cols = candidate_cols[(candidate_cols > margin_w) & (candidate_cols < w - margin_w)]

    if len(valid_rows) < 2 or len(valid_cols) < 2:
        # Fallback: assume centre crop with common aspect ratios
        return _center_fallback(h, w)

    y1, y2 = int(valid_rows[0]), int(valid_rows[-1])
    x1, x2 = int(valid_cols[0]), int(valid_cols[-1])

    # Sanity: clip must be at least 20 % of frame in each dimension
    if (x2 - x1) < w * 0.2 or (y2 - y1) < h * 0.2:
        return _center_fallback(h, w)

    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "confidence": 0.70, "source": "heuristic"}


def _center_fallback(h: int, w: int) -> dict:
    """Return a sensible central crop if detection fails."""
    # Guess a 9:16 portrait clip centred in the frame
    clip_h = int(h * 0.70)
    clip_w = int(clip_h * 9 / 16)
    if clip_w > w:
        clip_w = w
    x1 = (w - clip_w) // 2
    y1 = (h - clip_h) // 2
    return {"x1": x1, "y1": y1, "x2": x1 + clip_w, "y2": y1 + clip_h,
            "confidence": 0.40, "source": "fallback"}


# ─── YOLO-based detection ─────────────────────────────────────────────────────

def _detect_yolo(frame: np.ndarray, model) -> Optional[dict]:
    """Run YOLO on the frame and pick the largest central bounding box."""
    h, w = frame.shape[:2]
    results = model.predict(frame, verbose=False, conf=0.30, iou=0.45)

    best = None
    best_area = 0
    cx, cy = w / 2, h / 2

    for r in results:
        for box in r.boxes:
            bx1, by1, bx2, by2 = box.xyxy[0].tolist()
            area = (bx2 - bx1) * (by2 - by1)
            # Prefer boxes that contain the frame centre
            bcx = (bx1 + bx2) / 2
            bcy = (by1 + by2) / 2
            if abs(bcx - cx) < w * 0.3 and abs(bcy - cy) < h * 0.3:
                if area > best_area:
                    best_area = area
                    best = {
                        "x1": int(bx1), "y1": int(by1),
                        "x2": int(bx2), "y2": int(by2),
                        "confidence": float(box.conf[0]),
                        "source": "yolo_custom" if CUSTOM_MODEL_PATH.exists() else "yolo_pretrained",
                    }
    return best


# ─── Public API ───────────────────────────────────────────────────────────────

def detect_clip(frame: np.ndarray) -> dict:
    """
    Detect the superimposed clip region in a single frame.

    Returns a dict with keys: x1, y1, x2, y2, confidence, source.
    """
    h, w = frame.shape[:2]

    # 1. Try YOLO first (custom > pretrained)
    if YOLO_AVAILABLE:
        model = _load_model()
        if model is not None:
            result = _detect_yolo(frame, model)
            if result and result["confidence"] >= 0.50:
                return result

    # 2. Heuristic fallback
    result = _detect_heuristic(frame)
    if result:
        return result

    # 3. Last resort: centre crop
    return _center_fallback(h, w)
