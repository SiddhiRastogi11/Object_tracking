# Object Tracking

A Python object-tracking application that combines template matching and YOLOX ONNX detection with a live camera feed.

## Features

- Template-matching mode using OpenCV
- YOLOX object-detection mode using ONNX Runtime
- Live camera preview with bounding boxes and center crosshairs
- Position, displacement, and detection-confidence overlays
- Switch between template and detection modes while running

## Requirements

- Python 3.10 or newer
- A webcam
- Windows is recommended because the camera code uses the DirectShow backend

## Installation

Clone the repository and install the dependencies:

```bash
git clone https://github.com/SiddhiRastogi11/Object_tracking.git
cd Object_tracking
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The repository includes `.venv/` in `.gitignore`, so the virtual environment is not uploaded.

## Usage

Run the main application:

```bash
python main.py
```

- Press `T` to use template-matching mode.
- Press `D` to use YOLOX detection mode.
- Press `Q` to quit.

The default camera index is `1`. If your webcam is detected at a different index, update `camera = open_camera()` in `main.py` or `CAMERA_INDEX` in `object_tracking.py`.

## Project Files

- `main.py` - application entry point and camera loop
- `object_tracking.py` - frame drawing and tracking logic
- `template_tracking.py` - OpenCV template matching
- `yolox_inference.py` - YOLOX ONNX model loading and inference
- `capture_template.py` - capture a template image
- `camera_test.py` - test camera availability
- `assets/` - reference images
- `models/yolox_s_27cls.onnx` - YOLOX ONNX model
- `requirements.txt` - Python dependencies
