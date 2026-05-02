from __future__ import annotations

import cv2

from .utils import OUTPUT_DIR, crop, draw_boxes, save_frame


def process_video(path, detector, ocr, db, conf=0.35, frame_skip=5, progress=None, gate_name="Main Gate"):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Could not open video.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = OUTPUT_DIR / "processed_video.mp4"
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    events = []
    seen = set()
    frame_no = 0
    last = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_no % frame_skip == 0:
            last = []
            for det in detector.detect(frame, conf):
                plate = crop(frame, det["box"])
                result = ocr.read(plate)
                if not result:
                    continue
                text, ocr_conf = result
                det["text"] = text
                last.append(det)
                if text not in seen:
                    seen.add(text)
                    frame_path = save_frame(draw_boxes(frame, [det]), "video")
                    action = db.record(text, "video", frame_path, det["confidence"], gate_name=gate_name)
                    events.append(
                        {
                            "vehicle_number": text,
                            "action": action,
                            "frame": frame_no,
                            "yolo_confidence": round(det["confidence"], 3),
                            "ocr_confidence": round(ocr_conf, 3),
                        }
                    )
        writer.write(draw_boxes(frame, last))
        frame_no += 1
        if progress and total:
            progress(frame_no / total)
    cap.release()
    writer.release()
    return out, events
