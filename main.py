from pathlib import Path

import cv2

from object_tracking import track_object


PROJECT_DIR = Path(__file__).resolve().parent
REFERENCE_PATH = PROJECT_DIR / "assets" / "reference_object.jpeg"
FALLBACK_REFERENCE_PATH = PROJECT_DIR / "assets" / "reference_live.jpg"


def open_camera(camera_index=1):
    camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        return None
    return camera


def main():
    reference_path = (
        REFERENCE_PATH if REFERENCE_PATH.exists() else FALLBACK_REFERENCE_PATH
    )
    reference_image = cv2.imread(str(reference_path))
    if reference_image is None:
        raise FileNotFoundError(f"Reference image not found: {reference_path}")

    camera = open_camera()
    if camera is None:
        raise RuntimeError("Could not open camera")

    cv2.namedWindow("Object Tracking", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(
        "Object Tracking",
        cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_FULLSCREEN,
    )

    mode = "template"
    print("Camera opened")
    print("Press t: template  d: YOLOX detection  q: quit")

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
                print("Template matching mode")
            if key == ord("d"):
                mode = "detection"
                print("YOLOX detection mode")
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
