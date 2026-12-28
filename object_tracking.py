from pathlib import Path

import cv2
import numpy as np

from template_tracking import match_template
from yolox_inference import detect_objects


PROJECT_DIR = Path(__file__).resolve().parent
CAMERA_INDEX = 1
REFERENCE_PATH = PROJECT_DIR / "assets" / "reference_live.jpg"
FALLBACK_REFERENCE_PATH = PROJECT_DIR / "assets" / "reference_object.jpeg"
MATCH_THRESHOLD = 0.55

_previous_bbox = None


def draw_frame(frame, bbox=None, label=None, score=None):
    height, width = frame.shape[:2]
    frame_cx = width // 2
    frame_cy = height // 2

    cv2.line(frame, (frame_cx, 0), (frame_cx, height - 1), (255, 255, 0), 2)
    cv2.line(frame, (0, frame_cy), (width - 1, frame_cy), (255, 255, 0), 2)
    cv2.circle(frame, (frame_cx, frame_cy), 5, (255, 0, 0), -1)

    if bbox is None:
        return frame_cx, frame_cy

    x, y, box_width, box_height = bbox
    object_cx = int(x + box_width / 2)
    object_cy = int(y + box_height / 2)

    cv2.rectangle(
        frame,
        (x, y),
        (x + box_width, y + box_height),
        (0, 255, 0),
        2,
    )
    cv2.circle(frame, (object_cx, object_cy), 5, (0, 0, 255), -1)
    cv2.arrowedLine(
        frame,
        (frame_cx, frame_cy),
        (object_cx, object_cy),
        (0, 255, 255),
        1,
        tipLength=0.03,
    )

    dx = object_cx - frame_cx
    dy = object_cy - frame_cy
    dist = float(abs(object_cx - frame_cx))

    cv2.putText(frame, f"dx: {dx:+d}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"dy: {dy:+d}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"dist: {dist:.2f} px", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    if label:
        text = f"{label} {score:.2f}" if score is not None else label
        cv2.putText(frame, text, (x, max(y - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    return dx, dy, dist


def select_detection(detections, frame):
    global _previous_bbox
    if not detections:
        _previous_bbox = None
        return None

    if _previous_bbox is None:
        selected = detections[0]
    else:
        px, py, pw, ph = _previous_bbox
        pcx = px + pw / 2
        pcy = py + ph / 2

        def cost(detection):
            x, y, w, h = detection["bbox"]
            cx = x + w / 2
            cy = y + h / 2
            center_distance = np.hypot(cx - pcx, cy - pcy)
            ix1, iy1 = max(px, x), max(py, y)
            ix2, iy2 = min(px + pw, x + w), min(py + ph, y + h)
            intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            union = pw * ph + w * h - intersection
            iou = intersection / union if union else 0
            return iou * 2 - center_distance / max(frame.shape[:2]) + detection["confidence"]

        selected = max(detections, key=cost)

    _previous_bbox = selected["bbox"]
    return selected


def track_object(obj_img, mode, cam):
    success, frame = cam.read()
    if not success:
        return None

    if mode == "template":
        match = match_template(obj_img, frame, threshold=MATCH_THRESHOLD)
        if match is None:
            draw_frame(frame)
            cv2.putText(frame, "Object not reliably detected", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow("Object Tracking", frame)
            return None

        bbox, score = match
        displacement = draw_frame(frame, bbox, "Match score:", score)
        cv2.imshow("Object Tracking", frame)
        return displacement

    if mode == "detection":
        selected = select_detection(detect_objects(frame), frame)
        if selected is None:
            draw_frame(frame)
            cv2.putText(frame, "Object not reliably detected", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow("Object Tracking", frame)
            return None

        label = f"{selected['class_name']} ID {selected['class_id']}"
        displacement = draw_frame(
            frame,
            selected["bbox"],
            label,
            selected["confidence"],
        )
        cv2.imshow("Object Tracking", frame)
        return displacement

    raise ValueError("Invalid mode. Use 'template' or 'detection'.")


if __name__ == "__main__":
    reference_path = REFERENCE_PATH if REFERENCE_PATH.is_file() else FALLBACK_REFERENCE_PATH
    reference_image = cv2.imread(str(reference_path))
    if reference_image is None:
        reference_path = FALLBACK_REFERENCE_PATH
        reference_image = cv2.imread(str(reference_path))
    if reference_image is None:
        raise FileNotFoundError(f"Reference image could not be loaded: {reference_path}")

    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not camera.isOpened():
        raise RuntimeError("Could not open camera.")

    cv2.namedWindow("Object Tracking", cv2.WINDOW_NORMAL)
    mode = "detection"
    print("Camera opened.")
    print("Keys: t=template, d=detection, q=quit")

    try:
        while True:
            result = track_object(reference_image, mode, camera)
            if result is not None:
                print(result)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("t"):
                mode = "template"
            if key == ord("d"):
                mode = "detection"
    finally:
        camera.release()
        cv2.destroyAllWindows()
