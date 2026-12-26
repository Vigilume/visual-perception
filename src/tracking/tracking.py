"""ByteTrack adapter for persistent tracking across frame batches."""

from pathlib import Path
from typing import Any

import numpy as np
import yaml


class ByteTrack:
    """Run an Ultralytics tracker and expose its settings as output metadata."""

    def __init__(self, config: str = "bytetrack.yaml") -> None:
        """Resolve and read the selected tracker YAML configuration."""
        self.config = str(config)
        config_path = Path(config)
        if not config_path.is_file():
            from ultralytics.utils.checks import check_yaml

            config_path = Path(check_yaml(config))
        with config_path.open("r", encoding="utf-8-sig") as stream:
            self._settings = yaml.safe_load(stream) or {}

    def metadata(self) -> dict[str, Any]:
        """Return the tracker type, config name, and settings for each frame."""
        keys = (
            "track_high_thresh", "track_low_thresh", "new_track_thresh",
            "track_buffer", "match_thresh", "fuse_score", "with_reid",
        )
        result = {
            "type": {
                "bytetrack": "ByteTrack",
                "botsort": "BoT-SORT",
            }.get(str(self._settings.get("tracker_type", "bytetrack")).lower(),
                  str(self._settings.get("tracker_type", "bytetrack"))),
            "config": self.config,
        }
        result.update({key: self._settings[key] for key in keys if key in self._settings})
        result["with_reid"] = bool(self._settings.get("with_reid", False))
        return result

    def track_batch(
        self,
        model: Any,
        frames: list[Any],
        *,
        imgsz: int = 640,
        conf: float = 0.1,
        device: str | int = "0",
        classes: list[int] | None = None,
        agnostic_nms: bool = True,
        nms_iou: float = 0.7,
        max_detections: int = 300,
    ) -> list[Any]:
        """Track a chronological batch while retaining IDs across calls."""
        if not frames:
            return []
        results = model.track(
            source=frames,
            batch=len(frames),
            imgsz=imgsz,
            conf=conf,
            device=device,
            classes=classes,
            iou=nms_iou,
            max_det=max_detections,
            tracker=self.config,
            agnostic_nms=agnostic_nms,
            persist=True,
            verbose=False,
            stream=False,
        )
        return list(results)

    @staticmethod
    def ids_for(result: Any, count: int) -> list[int | None]:
        """Return box-aligned track IDs, using None when IDs are unavailable."""
        boxes = getattr(result, "boxes", None)
        if boxes is None or getattr(boxes, "id", None) is None:
            return [None] * count
        ids = boxes.id.detach().cpu().numpy().astype(int).tolist()
        return (ids + [None] * count)[:count]


class OnlineReIDGallery:
    """Confirm new ByteTrack IDs with multiple clean OSNet embeddings and map to min raw_id."""

    def __init__(
        self,
        sim_threshold: float = 0.72,
        refresh_interval: int = 12,
        confirm_samples: int = 4,
        max_prototypes: int = 5,
        min_conf: float = 0.55,
        min_height_px: float = 150.0,
        prototype_merge_sim: float = 0.90,
    ) -> None:
        self.sim_threshold = float(sim_threshold)
        self.refresh_interval = max(1, int(refresh_interval))
        self.confirm_samples = max(1, int(confirm_samples))
        self.max_prototypes = max(1, int(max_prototypes))
        self.min_conf = float(min_conf)
        self.min_height_px = float(min_height_px)
        self.prototype_merge_sim = float(prototype_merge_sim)

        self.gallery: dict[int, list[np.ndarray]] = {}   # min raw_id -> diverse L2-norm embeddings
        self.raw_to_global: dict[int, int] = {}          # ByteTrack raw_id -> min raw_id
        self._pending_embs: dict[int, list[np.ndarray]] = {}
        self._last_refresh_frame: dict[int, int] = {}

    @staticmethod
    def _normalize(emb: Any) -> np.ndarray:
        vec = np.asarray(emb, dtype=np.float32).reshape(-1)
        return vec / (float(np.linalg.norm(vec)) + 1e-12)

    def _is_clean(self, conf: float, height: float | None) -> bool:
        if conf < self.min_conf:
            return False
        if height is not None and height < self.min_height_px:
            return False
        return True

    def needs_embedding(
        self,
        raw_id: int | None,
        frame_id: int,
        conf: float = 1.0,
        height: float | None = None,
    ) -> bool:
        """Return True only when a clean frame should run OSNet."""
        if raw_id is None:
            return False
        if not self._is_clean(conf, height):
            return False
        if raw_id not in self.raw_to_global:
            return True
        last_frame = self._last_refresh_frame.get(raw_id, -self.refresh_interval)
        return (frame_id - last_frame) >= self.refresh_interval

    def _sim_to_gid(self, emb: np.ndarray, gid: int) -> float:
        return max(float(np.dot(emb, proto)) for proto in self.gallery[gid])

    def _add_prototype(self, gid: int, emb: np.ndarray) -> None:
        protos = self.gallery[gid]
        sims = [float(np.dot(emb, p)) for p in protos]
        best_idx = int(np.argmax(sims))
        if sims[best_idx] >= self.prototype_merge_sim:
            protos[best_idx] = self._normalize(0.85 * protos[best_idx] + 0.15 * emb)
        elif len(protos) < self.max_prototypes:
            protos.append(emb)
        else:
            protos[best_idx] = self._normalize(0.80 * protos[best_idx] + 0.20 * emb)

    def resolve_frame(
        self,
        tracks: list[dict[str, Any]],
        frame_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """Map ByteTrack raw_ids to the minimum matching raw_id for each person."""
        active_gids = {
            self.raw_to_global[t["raw_id"]]
            for t in tracks
            if t.get("raw_id") in self.raw_to_global
        }

        for t in tracks:
            raw_id = t.get("raw_id")
            emb = t.get("emb")
            conf = float(t.get("conf", 1.0))
            height = t.get("height")

            if raw_id is None:
                t["global_id"] = None
                continue

            if raw_id in self.raw_to_global:
                gid = self.raw_to_global[raw_id]
                if emb is not None and self._is_clean(conf, height):
                    self._add_prototype(gid, self._normalize(emb))
                    if frame_id is not None:
                        self._last_refresh_frame[raw_id] = frame_id
                t["global_id"] = gid
                continue

            if emb is not None and self._is_clean(conf, height):
                self._pending_embs.setdefault(raw_id, []).append(self._normalize(emb))

            buf = self._pending_embs.get(raw_id, [])
            if len(buf) < self.confirm_samples:
                t["global_id"] = None
                continue

            mean_emb = self._normalize(np.mean(buf, axis=0))

            best_gid, best_sim = None, -1.0
            for gid in self.gallery:
                if gid in active_gids:
                    continue
                sim = self._sim_to_gid(mean_emb, gid)
                if sim > best_sim:
                    best_sim, best_gid = sim, gid

            if best_gid is not None and best_sim >= self.sim_threshold:
                gid = min(int(raw_id), best_gid)
                if gid != best_gid:
                    self.gallery[gid] = self.gallery.pop(best_gid)
                    for r_id, mapped in list(self.raw_to_global.items()):
                        if mapped == best_gid:
                            self.raw_to_global[r_id] = gid
                    active_gids.discard(best_gid)
                self._add_prototype(gid, mean_emb)
            else:
                gid = int(raw_id)
                self.gallery[gid] = [mean_emb]

            self.raw_to_global[raw_id] = gid
            self._pending_embs.pop(raw_id, None)
            if frame_id is not None:
                self._last_refresh_frame[raw_id] = frame_id
            active_gids.add(gid)
            t["global_id"] = gid

        return tracks