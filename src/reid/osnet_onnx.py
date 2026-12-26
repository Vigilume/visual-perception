"""ONNX Runtime wrapper for OSNet-AIN person Re-ID embeddings."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class OSNetExtractor:
    def __init__(self, weights_path: str | Path, device: str = "0") -> None:
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if str(device).lower() != "cpu"
            else ["CPUExecutionProvider"]
        )
        self.session = ort.InferenceSession(str(weights_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        out_shape = self.session.get_outputs()[0].shape
        self.embedding_dim = int(out_shape[-1]) if isinstance(out_shape[-1], int) else 512

    @staticmethod
    def _preprocess(frame: np.ndarray, xyxy: list[float]) -> np.ndarray:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = map(int, xyxy)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return np.zeros((3, 256, 128), dtype=np.float32)

        crop = cv2.resize(crop, (128, 256))          # (W, H)
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crop = crop.astype(np.float32) / 255.0
        crop = (crop - IMAGENET_MEAN) / IMAGENET_STD
        return np.transpose(crop, (2, 0, 1))         # HWC -> CHW

    def extract_batch(
        self,
        frames: list[np.ndarray],
        people_by_frame: list[list[dict[str, Any]]],
    ) -> list[list[np.ndarray]]:
        crops: list[np.ndarray] = []
        counts: list[int] = []
        for frame, people in zip(frames, people_by_frame):
            counts.append(len(people))
            for person in people:
                crops.append(self._preprocess(frame, person["xyxy"]))

        if not crops:
            return [[] for _ in frames]

        batch = np.stack(crops, axis=0)
        embeddings = self.session.run(None, {self.input_name: batch})[0]
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12
        embeddings = (embeddings / norms).astype(np.float32)

        outputs: list[list[np.ndarray]] = []
        offset = 0
        for count in counts:
            outputs.append(list(embeddings[offset : offset + count]))
            offset += count
        return outputs