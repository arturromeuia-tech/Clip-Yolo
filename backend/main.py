"""
FastAPI backend for Clip-YOLO.

Endpoints:
  POST /upload            – Upload MP4, extract frame, auto-detect clip bbox.
  POST /process           – Confirm bbox, crop video, save YOLO annotation.
  GET  /dataset/stats     – Return current annotation counts.
  POST /training/start    – Kick off YOLOv11n fine-tuning in a background thread.
  GET  /training/status   – Check training progress.
  GET  /download/{job_id} – Download the cropped video.
"""
import uuid
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import numpy as np

from detector import detect_clip
from video_processor import extract_frame, crop_video, get_video_info, bbox_to_yolo
from annotation_manager import save_annotation, dataset_stats, DATA_YAML

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent.parent
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"
FRAMES_DIR  = BASE_DIR / "uploads" / "frames"

for d in [UPLOADS_DIR, OUTPUTS_DIR, FRAMES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── In-memory job store ──────────────────────────────────────────────────────
# job_id -> {status, video_path, frame_path, bbox, video_info}
jobs: dict = {}
training_state = {"running": False, "progress": 0, "message": "idle", "last_model": None}

# ─── App ─────────────────────────────────────────────────────────────────────
app = FastAPI(title="Clip-YOLO", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve the frontend from /
FRONTEND_DIR = BASE_DIR / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="static")


@app.get("/")
async def root():
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "Clip-YOLO API running"}


# ─── Upload endpoint ──────────────────────────────────────────────────────────

@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    """
    Accept an MP4, extract the sharpest middle frame, run clip detection.
    Returns: job_id, frame as base64 PNG, detected bbox.
    """
    if not file.filename.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
        raise HTTPException(400, "Only video files are accepted (.mp4, .mov, .avi, .mkv)")

    job_id = uuid.uuid4().hex[:12]
    video_path = UPLOADS_DIR / f"{job_id}_{file.filename}"
    frame_path = FRAMES_DIR / f"{job_id}_frame.png"

    # Save upload
    content = await file.read()
    with open(video_path, "wb") as f:
        f.write(content)

    try:
        video_info = get_video_info(video_path)
    except Exception as e:
        video_path.unlink(missing_ok=True)
        raise HTTPException(400, f"Invalid video file: {e}")

    try:
        frame = extract_frame(video_path, frame_path, strategy="sharpest")
    except Exception as e:
        video_path.unlink(missing_ok=True)
        raise HTTPException(500, f"Frame extraction failed: {e}")

    cv2.imwrite(str(frame_path), frame)

    # Detect clip bbox
    bbox = detect_clip(frame)

    jobs[job_id] = {
        "status": "awaiting_confirmation",
        "video_path": str(video_path),
        "frame_path": str(frame_path),
        "bbox": bbox,
        "video_info": video_info,
    }

    # Encode frame as base64
    import base64
    _, buf = cv2.imencode(".png", frame)
    frame_b64 = base64.b64encode(buf).decode()

    return {
        "job_id": job_id,
        "frame_base64": frame_b64,
        "frame_width": video_info["width"],
        "frame_height": video_info["height"],
        "bbox": bbox,
        "video_info": video_info,
    }


# ─── Process endpoint ─────────────────────────────────────────────────────────

@app.post("/process")
async def process_video(
    job_id: str = Form(...),
    x1: int = Form(...),
    y1: int = Form(...),
    x2: int = Form(...),
    y2: int = Form(...),
):
    """
    Confirm the (possibly edited) bounding box, crop the video,
    save the YOLO annotation, and return the download URL.
    """
    if job_id not in jobs:
        raise HTTPException(404, "Job not found. Upload the video again.")

    job = jobs[job_id]
    video_path = Path(job["video_path"])
    frame_path = Path(job["frame_path"])
    video_info = job["video_info"]

    if not video_path.exists():
        raise HTTPException(410, "Video file no longer available. Please re-upload.")

    output_path = OUTPUTS_DIR / f"{job_id}_cropped.mp4"

    try:
        crop_video(video_path, output_path, x1, y1, x2, y2, video_info)
    except RuntimeError as e:
        raise HTTPException(500, str(e))

    # Save YOLO annotation
    frame = cv2.imread(str(frame_path))
    if frame is not None:
        stem = f"{job_id}"
        cx, cy, bw, bh = bbox_to_yolo(x1, y1, x2, y2, video_info["width"], video_info["height"])
        try:
            img_out, lbl_out = save_annotation(frame, stem, cx, cy, bw, bh)
        except Exception:
            img_out = lbl_out = None
    else:
        img_out = lbl_out = None

    job["status"] = "done"
    job["output_path"] = str(output_path)

    return {
        "status": "done",
        "download_url": f"/download/{job_id}",
        "annotation_image": img_out,
        "annotation_label": lbl_out,
        "dataset_stats": dataset_stats(),
    }


# ─── Download endpoint ────────────────────────────────────────────────────────

@app.get("/download/{job_id}")
async def download(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    output = Path(jobs[job_id].get("output_path", ""))
    if not output.exists():
        raise HTTPException(404, "Output file not ready")
    return FileResponse(
        str(output),
        media_type="video/mp4",
        filename=f"clip_{job_id}.mp4",
    )


# ─── Dataset stats ────────────────────────────────────────────────────────────

@app.get("/dataset/stats")
async def get_dataset_stats():
    return dataset_stats()


# ─── Training endpoints ───────────────────────────────────────────────────────

def _run_training():
    training_state["running"] = True
    training_state["progress"] = 0
    training_state["message"] = "Starting training…"

    try:
        from ultralytics import YOLO
        stats = dataset_stats()
        if stats["train"] < 5:
            training_state["message"] = f"Not enough training images ({stats['train']} < 5). Keep labelling more videos."
            return

        model = YOLO("yolo11n.pt")
        training_state["message"] = "Training YOLOv11n…"

        results = model.train(
            data=str(DATA_YAML),
            epochs=50,
            imgsz=640,
            batch=8,
            name="clip_model",
            project=str(Path(__file__).parent.parent / "training" / "runs" / "detect"),
            exist_ok=True,
            verbose=False,
        )
        training_state["progress"] = 100
        training_state["message"] = "Training complete. Model saved to training/runs/detect/clip_model/weights/best.pt"
        training_state["last_model"] = str(
            Path(__file__).parent.parent / "training" / "runs" / "detect" / "clip_model" / "weights" / "best.pt"
        )
    except ImportError:
        training_state["message"] = "ultralytics not installed. Run: pip install ultralytics"
    except Exception as e:
        training_state["message"] = f"Training error: {e}"
    finally:
        training_state["running"] = False


@app.post("/training/start")
async def start_training():
    if training_state["running"]:
        return {"status": "already_running", "message": training_state["message"]}
    stats = dataset_stats()
    if stats["train"] < 5:
        return {
            "status": "insufficient_data",
            "message": f"Need at least 5 training images, have {stats['train']}.",
            "dataset_stats": stats,
        }
    t = threading.Thread(target=_run_training, daemon=True)
    t.start()
    return {"status": "started", "message": "Training started in background."}


@app.get("/training/status")
async def get_training_status():
    stats = dataset_stats()
    return {**training_state, "dataset_stats": stats}


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
