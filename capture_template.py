from pathlib import Path

import cv2


PROJECT_DIR = Path(__file__).resolve().parent
TEMPLATE_PATH = PROJECT_DIR / "assets" / "reference_object.jpeg"


def open_camera(camera_index=1):
    camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        return None
    return camera


def main():
    camera = open_camera()
    if camera is None:
        raise RuntimeError("Could not open camera")

    TEMPLATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.namedWindow("Capture Template", cv2.WINDOW_NORMAL)
    captured = None

    try:
        while True:
            success, frame = camera.read()
            if not success:
                continue

            display = frame.copy()
            cv2.putText(
                display,
                "r: select ROI  s: save selected  q: quit",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Capture Template", display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("r"):
                roi = cv2.selectROI(
                    "Capture Template", frame, fromCenter=False, showCrosshair=True
                )
                cv2.destroyWindow("ROI selector")
                x, y, width, height = roi
                if width > 0 and height > 0:
                    captured = frame[y:y + height, x:x + width].copy()
                    cv2.imwrite(str(TEMPLATE_PATH), captured)
                    print(f"Template saved to {TEMPLATE_PATH}")
            elif key == ord("s") and captured is not None:
                cv2.imwrite(str(TEMPLATE_PATH), captured)
                print(f"Template saved to {TEMPLATE_PATH}")
            elif key == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
