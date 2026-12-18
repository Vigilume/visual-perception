"""Top-down RTMPose-S inference using the bundled SimCC ONNX model."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort


class RtmposeSEstimator:
    """Estimate COCO-17 keypoints for YOLO person boxes."""

    INPUT_WIDTH = 192
    INPUT_HEIGHT = 256
    CROP_PADDING = 1.25
    MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

    def __init__(self, weights: str | Path, device: str | int = "0") -> None:
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"RTMPose-S ONNX weights not found: {weights}")
        providers = ort.get_available_providers()
        if str(device).lower() == "cpu":
            selected = ["CPUExecutionProvider"]
        elif "CUDAExecutionProvider" in providers:
            selected = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            selected = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(weights), providers=selected)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]

    @staticmethod
    def _crop(frame: np.ndarray, box: list[float]) -> tuple[np.ndarray, np.ndarray]:
        x1, y1, x2, y2 = map(float, box)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        width = max(x2 - x1, 2.0) * RtmposeSEstimator.CROP_PADDING
        height = max(y2 - y1, 2.0) * RtmposeSEstimator.CROP_PADDING
        target_ratio = RtmposeSEstimator.INPUT_WIDTH / RtmposeSEstimator.INPUT_HEIGHT
        if width / height > target_ratio:
            height = width / target_ratio
        else:
            width = height * target_ratio
        src = np.float32([
            [cx - width / 2, cy - height / 2],
            [cx + width / 2, cy - height / 2],
            [cx - width / 2, cy + height / 2],
        ])
        dst = np.float32([
            [0, 0], [RtmposeSEstimator.INPUT_WIDTH, 0],
            [0, RtmposeSEstimator.INPUT_HEIGHT],
        ])
        affine = cv2.getAffineTransform(src, dst)
        crop = cv2.warpAffine(frame, affine, (RtmposeSEstimator.INPUT_WIDTH,
                                              RtmposeSEstimator.INPUT_HEIGHT))
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
        rgb = (rgb - RtmposeSEstimator.MEAN) / RtmposeSEstimator.STD
        return np.transpose(rgb, (2, 0, 1)), cv2.invertAffineTransform(affine)

    @staticmethod
    def _decode(outputs: dict[str, np.ndarray], inverse_affines: list[np.ndarray]) -> list[np.ndarray]:
        xs, ys = outputs["simcc_x"], outputs["simcc_y"]
        decoded = []
        for index, inverse in enumerate(inverse_affines):
            x_prob = _softmax(xs[index])
            y_prob = _softmax(ys[index])
            x_idx = x_prob.argmax(axis=-1)
            y_idx = y_prob.argmax(axis=-1)
            coords = np.stack([x_idx / 2.0, y_idx / 2.0], axis=1).astype(np.float32)
            coords = cv2.transform(coords[None], inverse)[0]
            scores = (x_prob[np.arange(len(x_idx)), x_idx] *
                      y_prob[np.arange(len(y_idx)), y_idx])
            decoded.append(np.column_stack([coords, scores]).astype(float))
        return decoded

    def predict_batch(self, frames: list[np.ndarray], people_by_frame: list[list[dict[str, Any]]]) -> list[list[dict[str, Any]]]:
        """Run pose on each supplied person box and return aligned keypoints."""
        outputs: list[list[dict[str, Any]]] = [[] for _ in frames]
        crops, inverse_affines, owners = [], [], []
        for frame_index, (frame, people) in enumerate(zip(frames, people_by_frame)):
            for person_index, person in enumerate(people):
                crop, inverse = self._crop(frame, person["xyxy"])
                crops.append(crop)
                inverse_affines.append(inverse)
                owners.append((frame_index, person_index, person))
        if not crops:
            return outputs

        predictions: list[np.ndarray] = []
        for start in range(0, len(crops), 16):
            tensor = np.stack(crops[start:start + 16]).astype(np.float32)
            values = self.session.run(self.output_names, {self.input_name: tensor})
            predictions.extend(self._decode(dict(zip(self.output_names, values)),
                                            inverse_affines[start:start + 16]))
        for (frame_index, person_index, person), keypoints in zip(owners, predictions):
            outputs[frame_index].append({
                "detection_index": person_index,
                "track_id": person["track_id"],
                "keypoints": keypoints,
            })
        return outputs


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values, axis=-1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.maximum(exp_values.sum(axis=-1, keepdims=True), 1e-12)
