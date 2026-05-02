from __future__ import annotations

from pathlib import Path

from .utils import MODEL_PATH


class NumberPlateDetector:
    def __init__(self, model_path: str | Path = MODEL_PATH):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"YOLO model missing: {model_path}")
        from ultralytics import YOLO
        self.model = YOLO(str(model_path))

    def detect(self, image, conf: float = 0.35):
        results = self.model.predict(image, conf=conf, verbose=False)
        detections = []
        for result in results:
            for box in result.boxes:
                detections.append(
                    {
                        "box": box.xyxy[0].cpu().numpy().astype(int).tolist(),
                        "confidence": float(box.conf[0]),
                    }
                )
        return detections
