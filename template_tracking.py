import cv2
import numpy as np


MATCH_THRESHOLD = 0.55


def match_template(template, frame, threshold=MATCH_THRESHOLD):
    if template is None or frame is None:
        return None

    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    template_height, template_width = template_gray.shape
    frame_height, frame_width = frame_gray.shape
    max_scale = min(frame_width / template_width, frame_height / template_height)

    best_score = -1.0
    best_bbox = None
    scales = np.linspace(0.25, min(1.5, max_scale), 40)

    for scale in scales:
        width = int(template_width * scale)
        height = int(template_height * scale)
        if width < 2 or height < 2:
            continue

        resized = cv2.resize(
            template_gray, (width, height), interpolation=cv2.INTER_AREA
        )
        result = cv2.matchTemplate(frame_gray, resized, cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(result)
        if score > best_score:
            best_score = float(score)
            best_bbox = (location[0], location[1], width, height)

    if best_bbox is None or best_score < threshold:
        return None
    return best_bbox, best_score


if __name__ == "__main__":
    reference = cv2.imread("assets/reference_live.jpg")
    if reference is None:
        raise FileNotFoundError("assets/reference_live.jpg could not be loaded")

    camera = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise RuntimeError("Could not open camera")

    cv2.namedWindow("Template Tracking", cv2.WINDOW_NORMAL)
    try:
        while True:
            success, frame = camera.read()
            if not success:
                continue

            match = match_template(reference, frame)
            height, width = frame.shape[:2]
            center_x = width // 2
            center_y = height // 2
            cv2.line(
                frame,
                (center_x, 0),
                (center_x, height - 1),
                (255, 255, 0),
                2,
            )
            cv2.line(
                frame,
                (0, center_y),
                (width - 1, center_y),
                (255, 255, 0),
                2,
            )
            cv2.circle(frame, (center_x, center_y), 5, (255, 0, 0), -1)

            if match is not None:
                x, y, box_width, box_height = match[0]
                score = match[1]
                object_x = int(x + box_width / 2)
                object_y = int(y + box_height / 2)
                dx = object_x - center_x
                dy = object_y - center_y
                distance = float(np.hypot(dx, dy))

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + box_width, y + box_height),
                    (0, 255, 0),
                    2,
                )
                cv2.circle(frame, (object_x, object_y), 5, (0, 0, 255), -1)
                cv2.putText(
                    frame,
                    f"dx={dx:+d} dy={dy:+d} dist={distance:.2f}",
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    frame,
                    f"score={score:.2f}",
                    (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
            else:
                cv2.putText(
                    frame,
                    "Object not reliably detected",
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )

            cv2.imshow("Template Tracking", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
