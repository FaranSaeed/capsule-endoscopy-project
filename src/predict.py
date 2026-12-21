"""Classify GI-tract images (stomach / small intestine / large intestine) with the trained YOLOv8m-cls model.

Usage:
    python src/predict.py path/to/image_or_folder
"""
import sys
from pathlib import Path

from ultralytics import YOLO

WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "best.pt"


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python src/predict.py <image or folder>")
    if not WEIGHTS.exists():
        sys.exit(f"Model weights not found at {WEIGHTS}. Download best.pt from the GitHub Release (see README).")

    model = YOLO(str(WEIGHTS))
    for r in model.predict(sys.argv[1], imgsz=224, verbose=False):
        top = r.probs.top1
        print(f"{Path(r.path).name}: {r.names[top]} ({r.probs.top1conf.item():.1%})")


if __name__ == "__main__":
    main()
