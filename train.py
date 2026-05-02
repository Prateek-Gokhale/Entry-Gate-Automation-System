from __future__ import annotations

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Train YOLO model for number plate detection.")
    parser.add_argument("--data", default="dataset/data.yaml", help="Path to data.yaml")
    parser.add_argument("--model", default="yolov8n.pt", help="Base YOLO model")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--copy-best", action="store_true", help="Copy best.pt to models/best.pt")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    results = model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz)
    best_path = Path(results.save_dir) / "weights" / "best.pt"
    print(f"Best model: {best_path}")

    if args.copy_best:
        target = Path("models") / "best.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(best_path.read_bytes())
        print(f"Copied to {target}")


if __name__ == "__main__":
    main()
