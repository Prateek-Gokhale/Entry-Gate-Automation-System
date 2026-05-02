from __future__ import annotations

import streamlit as st

from src.camera import run_camera
from src.database import VehicleDB
from src.detector import NumberPlateDetector
from src.ocr import PlateOCR
from src.utils import MODEL_PATH, crop, draw_boxes, ensure_dirs, read_image, rgb, save_frame, save_upload
from src.video_processor import process_video


st.set_page_config(page_title="Entry Gate Automation", layout="wide")
ensure_dirs()


@st.cache_resource
def services():
    return VehicleDB(), NumberPlateDetector(MODEL_PATH), PlateOCR()


st.title("Entry Gate Automation System")
st.caption("YOLO number plate detection with EasyOCR and SQLite logs.")

mode = st.sidebar.radio("Mode", ["Image Detection", "Video Detection", "Live Camera Detection", "Logs"])
confidence = st.sidebar.slider("YOLO Confidence", 0.1, 0.9, 0.35, 0.05)
gate_name = st.sidebar.text_input("Gate Name", "Main Gate")

try:
    db, detector, ocr = services()
except Exception as exc:
    st.error(str(exc))
    st.stop()

if mode == "Image Detection":
    file = st.file_uploader("Upload vehicle image", type=["jpg", "jpeg", "png"])
    if file:
        path = save_upload(file)
        image = read_image(path)
        detections = detector.detect(image, confidence)
        candidates = []
        for det in detections:
            plate_crop = crop(image, det["box"])
            result = ocr.read(plate_crop)
            if result:
                text, ocr_conf = result
                det["text"] = text
                candidates.append(
                    {
                        "text": text,
                        "ocr_confidence": ocr_conf,
                        "yolo_confidence": det["confidence"],
                        "crop": plate_crop,
                    }
                )
        col1, col2 = st.columns(2)
        col1.image(rgb(image), caption="Original", use_container_width=True)
        col2.image(rgb(draw_boxes(image, detections)), caption="Detected", use_container_width=True)
        if candidates:
            st.subheader("Confirm Before Saving")
            with st.form("confirm_plates"):
                corrected = []
                for index, item in enumerate(candidates):
                    left, right = st.columns([1, 2])
                    left.image(rgb(item["crop"]), caption="Plate crop", use_container_width=True)
                    number = right.text_input(
                        "Vehicle number",
                        value=item["text"],
                        key=f"plate_{index}",
                    )
                    right.caption(
                        f"YOLO: {item['yolo_confidence']:.2f} | OCR: {item['ocr_confidence']:.2f}"
                    )
                    corrected.append((number, item))
                submitted = st.form_submit_button("Save Confirmed Logs")

            if submitted:
                rows = []
                for number, item in corrected:
                    number = number.strip().upper()
                    if not number:
                        continue
                    crop_path = save_frame(item["crop"], "plate_crop")
                    action = db.record(number, "image", crop_path, item["yolo_confidence"], gate_name=gate_name)
                    rows.append(
                        {
                            "vehicle_number": number,
                            "action": action,
                            "yolo_confidence": round(item["yolo_confidence"], 3),
                            "ocr_confidence": round(item["ocr_confidence"], 3),
                        }
                    )
                if rows:
                    st.success("Confirmed logs saved.")
                    st.dataframe(rows, hide_index=True, use_container_width=True)
        else:
            st.warning("No readable plate detected.")

elif mode == "Video Detection":
    file = st.file_uploader("Upload video", type=["mp4", "avi", "mov", "mkv"])
    frame_skip = st.slider("Process every Nth frame", 1, 20, 5)
    if file and st.button("Process Video"):
        path = save_upload(file)
        bar = st.progress(0)
        out, events = process_video(path, detector, ocr, db, confidence, frame_skip, lambda v: bar.progress(min(v, 1.0)), gate_name)
        st.success(f"Video processed. Events: {len(events)}")
        if events:
            st.dataframe(events, hide_index=True, use_container_width=True)
        st.video(str(out))

elif mode == "Live Camera Detection":
    source = st.text_input("Camera source", "0")
    max_frames = st.slider("Frames to process", 20, 300, 100)
    if st.button("Start Camera"):
        frame_slot = st.empty()
        event_slot = st.empty()
        for frame, events in run_camera(source, detector, ocr, db, confidence, max_frames, gate_name):
            frame_slot.image(rgb(frame), caption="Live Camera", use_container_width=True)
            if events:
                event_slot.dataframe(events, hide_index=True, use_container_width=True)

else:
    summary = db.summary()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Logs", summary["total"])
    col2.metric("Currently Inside", summary["inside"])
    col3.metric("Exited", summary["exited"])
    col4.metric("Today's Entries", summary["today"])

    st.subheader("Search and Filter")
    f1, f2, f3 = st.columns(3)
    search = f1.text_input("Search vehicle number")
    source = f2.selectbox("Source", ["All", "image", "video", "live"])
    status = f3.selectbox("Status", ["All", "inside", "exited"])
    d1, d2 = st.columns(2)
    start_date = d1.date_input("From date", value=None)
    end_date = d2.date_input("To date", value=None)

    logs = db.logs(search, source, status, start_date, end_date)
    st.dataframe(logs, hide_index=True, use_container_width=True)
    st.download_button("Export CSV", logs.to_csv(index=False), "vehicle_logs.csv", "text/csv")
