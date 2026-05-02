from __future__ import annotations

import os
import re
import uuid
from datetime import datetime
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "best.pt"
DB_PATH = DATA_DIR / "logs.db"


def ensure_dirs() -> None:
    for folder in [DATA_DIR, UPLOAD_DIR, OUTPUT_DIR, MODEL_DIR]:
        folder.mkdir(parents=True, exist_ok=True)


def save_upload(file, folder: Path = UPLOAD_DIR) -> Path:
    ensure_dirs()
    suffix = Path(file.name).suffix or ".bin"
    path = folder / f"{Path(file.name).stem}_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}{suffix}"
    path.write_bytes(file.getbuffer())
    return path


def read_image(path: Path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError("Could not read image file.")
    return image


def crop(image, box, padding: int = 4):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    return image[max(0, y1 - padding):min(h, y2 + padding), max(0, x1 - padding):min(w, x2 + padding)]


def draw_boxes(image, detections):
    output = image.copy()
    for item in detections:
        x1, y1, x2, y2 = [int(v) for v in item["box"]]
        label = item.get("text") or f'{item["confidence"]:.2f}'
        cv2.rectangle(output, (x1, y1), (x2, y2), (30, 180, 80), 2)
        cv2.putText(output, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 180, 80), 2)
    return output


def rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_frame(image, prefix="frame") -> Path:
    ensure_dirs()
    path = OUTPUT_DIR / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}.jpg"
    cv2.imwrite(str(path), image)
    return path


def camera_source(value: str):
    value = value.strip()
    return int(value) if re.fullmatch(r"\d+", value) else value


def relative(path: Path | None):
    if not path:
        return None
    try:
        return os.path.relpath(path, ROOT)
    except ValueError:
        return str(path)
