from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


MODEL_PATH = Path(__file__).resolve().parent / "models" / "yolox_s_27cls.onnx"
CLASS_NAMES = [f"class_{i}" for i in range(27)]


class YOLOXInference:
    def __init__(self, model_path=None, confidence_threshold=0.02, nms_threshold=0.45):
        self.model_path = Path(model_path or MODEL_PATH)
        self.confidence_threshold = float(confidence_threshold)
        self.nms_threshold = float(nms_threshold)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"YOLOX model not found: {self.model_path}")

        self.session = ort.InferenceSession(
            str(self.model_path), providers=["CPUExecutionProvider"]
        )
        input_meta = self.session.get_inputs()[0]
        output_meta = self.session.get_outputs()[0]
        input_shape = input_meta.shape
        output_shape = output_meta.shape

        if len(input_shape) != 4 or len(output_shape) != 3:
            raise RuntimeError(
                f"Unsupported tensor metadata: input={input_shape}, output={output_shape}"
            )
        if int(output_shape[2]) != 32:
            raise RuntimeError(f"Expected 32 values per candidate, got {output_shape}")

        self.input_name = input_meta.name
        self.output_name = output_meta.name
        self.input_height = int(input_shape[2])
        self.input_width = int(input_shape[3])
        self.output_shape = list(output_shape)

    def get_model_metadata(self):
        return {
            "model_path": str(self.model_path),
            "providers": self.session.get_providers(),
            "input_name": self.input_name,
            "input_shape": [1, 3, self.input_height, self.input_width],
            "output_name": self.output_name,
            "output_shape": self.output_shape,
            "class_count": 27,
        }

    def preprocess(self, image):
        if image is None or image.size == 0:
            raise ValueError("Cannot preprocess an empty image")

        h, w = image.shape[:2]
        scale = min(self.input_height / h, self.input_width / w)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        canvas = np.full((self.input_height, self.input_width, 3), 114, np.uint8)
        canvas[:new_h, :new_w] = resized
        tensor = canvas.astype(np.float32).transpose(2, 0, 1)[None]
        return tensor, scale

    def infer(self, image):
        tensor, scale = self.preprocess(image)
        output = self.session.run(
            [self.output_name], {self.input_name: tensor}
        )[0]
        return self.postprocess(output, image.shape[:2], scale)

    def postprocess(self, output, original_shape, scale):
        predictions = np.asarray(output)
        predictions = predictions[0] if predictions.ndim == 3 else predictions
        if predictions.ndim != 2 or predictions.shape[1] != 32:
            raise RuntimeError(f"Unexpected YOLOX output shape: {predictions.shape}")

        original_h, original_w = original_shape
        probabilities = predictions[:, 5:32]
        class_ids = np.argmax(probabilities, axis=1)
        scores = predictions[:, 4] * probabilities[
            np.arange(len(predictions)), class_ids
        ]
        valid = np.flatnonzero(scores >= self.confidence_threshold)
        if valid.size == 0:
            return []

        predictions = predictions[valid]
        scores = scores[valid]
        class_ids = class_ids[valid]

        cx, cy, bw, bh = predictions[:, 0:4].T
        left = np.clip((cx - bw / 2) / scale, 0, original_w - 1)
        top = np.clip((cy - bh / 2) / scale, 0, original_h - 1)
        right = np.clip((cx + bw / 2) / scale, 0, original_w - 1)
        bottom = np.clip((cy + bh / 2) / scale, 0, original_h - 1)

        boxes = []
        for x1, y1, x2, y2 in zip(left, top, right, bottom):
            x1, y1, x2, y2 = map(lambda value: int(round(value)), (x1, y1, x2, y2))
            boxes.append([x1, y1, max(0, x2 - x1), max(0, y2 - y1)])

        indices = cv2.dnn.NMSBoxes(
            boxes,
            scores.astype(np.float32).tolist(),
            self.confidence_threshold,
            self.nms_threshold,
        )
        if len(indices) == 0:
            return []

        detections = []
        for index in np.asarray(indices).reshape(-1):
            class_id = int(class_ids[index])
            detections.append({
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "confidence": float(scores[index]),
                "bbox": tuple(boxes[index]),
            })
        return sorted(detections, key=lambda item: item["confidence"], reverse=True)


_inference = None


def get_inference():
    global _inference
    if _inference is None:
        _inference = YOLOXInference()
    return _inference


def detect_objects(image, confidence_threshold=0.02, nms_threshold=0.45):
    inference = get_inference()
    if (confidence_threshold, nms_threshold) != (
        inference.confidence_threshold,
        inference.nms_threshold,
    ):
        inference = YOLOXInference(
            confidence_threshold=confidence_threshold,
            nms_threshold=nms_threshold,
        )
    return inference.infer(image)