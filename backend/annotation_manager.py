"""
Manages saving YOLO-format annotations and the dataset YAML configuration.
Each processed video contributes one labelled frame to the training pool.
"""
import shutil
import random
from pathlib import Path
import cv2
import numpy as np
import yaml

DATASET_DIR = Path(__file__).parent.parent / "dataset"
IMAGES_TRAIN = DATASET_DIR / "images" / "train"
IMAGES_VAL   = DATASET_DIR / "images" / "val"
LABELS_TRAIN = DATASET_DIR / "labels" / "train"
LABELS_VAL   = DATASET_DIR / "labels" / "val"
DATA_YAML    = DATASET_DIR / "data.yaml"

CLASS_ID = 0          # only one class: "clip"
VAL_RATIO = 0.15      # 15 % of images go to validation


def _ensure_dirs():
    for d in [IMAGES_TRAIN, IMAGES_VAL, LABELS_TRAIN, LABELS_VAL]:
        d.mkdir(parents=True, exist_ok=True)


def save_annotation(
    frame: np.ndarray,
    stem: str,
    cx: float, cy: float, bw: float, bh: float,
):
    """
    Save the frame as a PNG and write the matching YOLO .txt label.
    Automatically splits into train / val.
    """
    _ensure_dirs()

    use_val = random.random() < VAL_RATIO
    img_dir = IMAGES_VAL if use_val else IMAGES_TRAIN
    lbl_dir = LABELS_VAL  if use_val else LABELS_TRAIN

    img_path = img_dir / f"{stem}.png"
    lbl_path = lbl_dir / f"{stem}.txt"

    cv2.imwrite(str(img_path), frame)

    with open(lbl_path, "w") as f:
        f.write(f"{CLASS_ID} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

    _update_yaml()
    return str(img_path), str(lbl_path)


def _update_yaml():
    """Re-write data.yaml with absolute paths."""
    config = {
        "path":  str(DATASET_DIR.resolve()),
        "train": str(IMAGES_TRAIN.resolve()),
        "val":   str(IMAGES_VAL.resolve()),
        "nc":    1,
        "names": ["clip"],
    }
    with open(DATA_YAML, "w") as f:
        yaml.dump(config, f, default_flow_style=False)


def dataset_stats() -> dict:
    """Return how many images are in each split."""
    train_imgs = len(list(IMAGES_TRAIN.glob("*.png"))) + len(list(IMAGES_TRAIN.glob("*.jpg")))
    val_imgs   = len(list(IMAGES_VAL.glob("*.png")))   + len(list(IMAGES_VAL.glob("*.jpg")))
    return {"train": train_imgs, "val": val_imgs, "total": train_imgs + val_imgs}
