import cv2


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

    cv2.namedWindow("Camera Test", cv2.WINDOW_NORMAL)
    try:
        while True:
            success, frame = camera.read()
            if not success:
                continue

            height, width = frame.shape[:2]
            center_x = width // 2
            center_y = height // 2
            cv2.line(
                frame, (center_x, 0), (center_x, height - 1), (255, 255, 0), 2
            )
            cv2.line(
                frame, (0, center_y), (width - 1, center_y), (255, 255, 0), 2
            )
            cv2.circle(frame, (center_x, center_y), 5, (255, 0, 0), -1)
            cv2.putText(
                frame,
                f"{width}x{height}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Camera Test", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
