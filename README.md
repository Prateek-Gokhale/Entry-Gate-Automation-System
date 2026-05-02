# Entry Gate Automation System

Streamlit MVP for vehicle number plate detection using Ultralytics YOLO, OpenCV, EasyOCR, and SQLite.

## Features

- Image, video, and live camera number plate detection
- YOLO model loaded from `models/best.pt`
- EasyOCR vehicle number extraction
- Manual correction before saving image detection logs
- SQLite entry and exit logs
- Dashboard summary cards
- Search and filters by vehicle number, source, status, and date
- CSV export
- Saved plate crops/frames in `data/outputs`
- Gate name field for entry/exit records

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

The YOLO model must be at:

```text
models/best.pt
```

## Modes

- Image Detection
- Video Detection
- Live Camera Detection
- Logs with search and CSV export

## Demo Tips

1. Open `Logs` first to show dashboard cards.
2. Go to `Image Detection`, upload a vehicle image, correct the OCR text if needed, and save.
3. Return to `Logs` and show the new entry.
4. Use the status/source/date filters and export CSV.
5. For live camera, use source `0` for the laptop webcam.

## Training Command

```bash
yolo detect train data=dataset/data.yaml model=yolov8n.pt epochs=50 imgsz=640
```

After training, copy:

```text
runs/detect/train/weights/best.pt
```

to:

```text
models/best.pt
```
