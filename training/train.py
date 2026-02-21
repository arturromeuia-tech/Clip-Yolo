"""
Standalone training script for the YOLO clip detector.

Usage:
    python training/train.py [--epochs 50] [--batch 8] [--imgsz 640]

Prerequisites:
    pip install ultralytics
    At least 5 labelled frames in dataset/images/train
"""
import argparse
from pathlib import Path

# Absolute path to the dataset yaml
DATASET_YAML = Path(__file__).parent.parent / "dataset" / "data.yaml"
RUNS_DIR     = Path(__file__).parent / "runs"


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv11n clip detector")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch",  type=int, default=8)
    parser.add_argument("--imgsz",  type=int, default=640)
    parser.add_argument("--model",  type=str, default="yolo11n.pt",
                        help="Base model weights (pretrained or custom .pt file)")
    parser.add_argument("--name",   type=str, default="clip_model",
                        help="Run name inside runs/detect/")
    args = parser.parse_args()

    if not DATASET_YAML.exists():
        print("[ERROR] dataset/data.yaml not found.")
        print("        Process at least one video through the web app first.")
        return

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] ultralytics not installed. Run: pip install ultralytics")
        return

    # Check minimum training images
    train_dir = DATASET_YAML.parent / "images" / "train"
    n_train = len(list(train_dir.glob("*.png"))) + len(list(train_dir.glob("*.jpg")))
    if n_train < 5:
        print(f"[WARN] Only {n_train} training images found. Need at least 5.")
        if n_train == 0:
            return

    print(f"[INFO] Training YOLOv11n on {n_train} images")
    print(f"[INFO] Epochs: {args.epochs}  Batch: {args.batch}  imgsz: {args.imgsz}")
    print(f"[INFO] Dataset yaml: {DATASET_YAML}")

    model = YOLO(args.model)
    results = model.train(
        data=str(DATASET_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name=args.name,
        project=str(RUNS_DIR / "detect"),
        exist_ok=True,
        # Augmentation to help with limited data
        degrees=5.0,
        translate=0.1,
        scale=0.3,
        fliplr=0.0,    # Don't mirror clips – they're not symmetric
        mosaic=0.5,
    )

    best = RUNS_DIR / "detect" / args.name / "weights" / "best.pt"
    if best.exists():
        print(f"\n[OK] Training complete. Best model: {best}")
        print(      "     The web app will automatically use this model for future detections.")
    else:
        print("\n[WARN] Training complete but best.pt not found. Check run logs.")


if __name__ == "__main__":
    main()
