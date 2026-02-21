"""
Export the trained model to ONNX, TFLite, or CoreML for deployment.

Usage:
    python training/export_model.py --format onnx
    python training/export_model.py --format tflite
"""
import argparse
from pathlib import Path

BEST_PT = Path(__file__).parent / "runs" / "detect" / "clip_model" / "weights" / "best.pt"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--format", default="onnx",
                        choices=["onnx", "tflite", "coreml", "torchscript"],
                        help="Export format")
    parser.add_argument("--model", default=str(BEST_PT),
                        help="Path to .pt weights file")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"[ERROR] Model not found: {model_path}")
        print("        Train the model first with training/train.py")
        return

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] ultralytics not installed.")
        return

    model = YOLO(str(model_path))
    path = model.export(format=args.format, imgsz=640, simplify=True)
    print(f"[OK] Exported to: {path}")


if __name__ == "__main__":
    main()
