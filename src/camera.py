from __future__ import annotations

import cv2

from .utils import camera_source, crop, draw_boxes, save_frame


def run_camera(source, detector, ocr, db, conf=0.35, max_frames=100, gate_name="Main Gate"):
    cap = cv2.VideoCapture(camera_source(source))
    if not cap.isOpened():
        raise ValueError("Camera not found.")
    events = []
    count = 0
    try:
        while count < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            detections = []
            for det in detector.detect(frame, conf):
                result = ocr.read(crop(frame, det["box"]))
                if result:
                    text, ocr_conf = result
                    det["text"] = text
                    detections.append(det)
                    frame_path = save_frame(draw_boxes(frame, [det]), "live")
                    action = db.record(text, "live", frame_path, det["confidence"], gate_name=gate_name)
                    if action != "duplicate":
                        events.append(
                            {
                                "vehicle_number": text,
                                "action": action,
                                "yolo_confidence": round(det["confidence"], 3),
                                "ocr_confidence": round(ocr_conf, 3),
                            }
                        )
            yield draw_boxes(frame, detections), events
            count += 1
    finally:
        cap.release()
