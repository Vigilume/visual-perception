"""Per-camera Re-ID tracklet accumulator and 2-pass canonical ID linker."""

import json
from pathlib import Path
from typing import Any

import numpy as np


class TrackletBank:
    def __init__(
        self,
        camera_id: str,
        ema_alpha: float = 0.9,
        min_box_height: int = 48,
        min_valid_keypoints: int = 8,
        keypoint_conf: float = 1e-6,
        require_pose: bool = True,
        embedding_dim: int = 512,
    ) -> None:
        self.camera_id = camera_id
        self.ema_alpha = ema_alpha
        self.min_box_height = min_box_height
        self.min_valid_keypoints = min_valid_keypoints
        self.keypoint_conf = keypoint_conf
        self.require_pose = require_pose
        self.embedding_dim = embedding_dim
        self.tracks: dict[int, dict[str, Any]] = {}

    def _is_good_crop(self, person: dict[str, Any], keypoints: Any | None) -> bool:
        x1, y1, x2, y2 = person["xyxy"]
        if (y2 - y1) < self.min_box_height:
            return False
        if keypoints is None:
            return not self.require_pose
        valid = sum(1 for kp in keypoints if kp[2] >= self.keypoint_conf)
        return valid >= self.min_valid_keypoints

    def update(
        self,
        people: list[dict[str, Any]],
        poses: list[dict[str, Any]],
        embeddings: list[np.ndarray],
        timestamp: float,
    ) -> None:
        """Pass 1: Accumulate one clean EMA embedding per raw ByteTrack ID."""
        if len(people) != len(embeddings):
            raise ValueError(
                f"Mismatch between people ({len(people)}) and embeddings ({len(embeddings)})."
            )

        pose_by_idx = {int(p["detection_index"]): p["keypoints"] for p in poses}

        for idx, (person, emb) in enumerate(zip(people, embeddings)):
            track_id = person.get("track_id")
            if track_id is None:
                continue
            track_id = int(track_id)

            if not self._is_good_crop(person, pose_by_idx.get(idx)):
                continue

            if track_id not in self.tracks:
                self.tracks[track_id] = {
                    "start_time": timestamp,
                    "end_time": timestamp,
                    "num_samples": 1,
                    "embedding": emb.copy().astype(np.float32),
                }
            else:
                entry = self.tracks[track_id]
                blended = self.ema_alpha * entry["embedding"] + (1.0 - self.ema_alpha) * emb
                entry["embedding"] = (blended / (np.linalg.norm(blended) + 1e-12)).astype(np.float32)
                entry["end_time"] = timestamp
                entry["num_samples"] += 1

    def build_global_id_map(
        self,
        similarity_threshold: float = 0.65,
        overlap_tolerance_sec: float = 2.0,
    ) -> dict[int, int]:
        """Merge non-overlapping tracklets highest-similarity-first using exact segment intervals."""
        tids = sorted(self.tracks.keys())
        if len(tids) < 2:
            return {tid: tid for tid in tids}

        def _extract_track_fields(tr):
            if isinstance(tr, dict):
                start = tr.get("start_time", tr.get("first_seen", 0.0))
                end = tr.get("end_time", tr.get("last_seen", start))
                if "embedding" in tr and tr["embedding"] is not None:
                    emb = np.asarray(tr["embedding"], dtype=np.float32)
                    weight = int(tr.get("num_samples", tr.get("count", 1)))
                elif "sum_emb" in tr and tr["sum_emb"] is not None:
                    raw = np.asarray(tr["sum_emb"], dtype=np.float32)
                    emb = raw / max(float(np.linalg.norm(raw)), 1e-12)
                    weight = int(tr.get("num_samples", tr.get("count", 1)))
                elif "embeddings" in tr and len(tr["embeddings"]) > 0:
                    arr = np.asarray(tr["embeddings"], dtype=np.float32)
                    raw = arr.sum(axis=0)
                    emb = raw / max(float(np.linalg.norm(raw)), 1e-12)
                    weight = int(arr.shape[0])
                else:
                    return None, start, end, 0
                return emb, float(start), float(end), max(weight, 1)
            # Object/dataclass fallback
            emb = getattr(tr, "embedding", None)
            if emb is None:
                return None, 0.0, 0.0, 0
            return (
                np.asarray(emb, dtype=np.float32),
                float(tr.start_time),
                float(tr.end_time),
                max(int(getattr(tr, "num_samples", 1)), 1),
            )

        clusters = {}
        for tid in tids:
            emb, start, end, weight = _extract_track_fields(self.tracks[tid])
            if emb is None or weight == 0:
                continue
            norm = float(np.linalg.norm(emb))
            if norm < 1e-12:
                continue
            emb = emb / norm
            clusters[tid] = {
                "members": [tid],
                "segments": [(start, end)],
                "sum_emb": emb * weight,
                "weight": weight,
                "emb": emb,
            }

        def _segments_overlap(segs_a, segs_b) -> bool:
            for sa, ea in segs_a:
                for sb, eb in segs_b:
                    if min(ea, eb) - max(sa, sb) > overlap_tolerance_sec:
                        return True
            return False

        while True:
            keys = sorted(clusters.keys())
            best_sim = similarity_threshold
            best_pair = None

            for i in range(len(keys)):
                ka = keys[i]
                ca = clusters[ka]
                for j in range(i + 1, len(keys)):
                    kb = keys[j]
                    cb = clusters[kb]
                    sim = float(np.dot(ca["emb"], cb["emb"]))
                    if sim >= best_sim and not _segments_overlap(ca["segments"], cb["segments"]):
                        best_sim = sim
                        best_pair = (ka, kb)

            if best_pair is None:
                break

            keep, drop = best_pair
            ck, cd = clusters[keep], clusters[drop]
            ck["members"].extend(cd["members"])
            ck["segments"].extend(cd["segments"])
            ck["sum_emb"] = ck["sum_emb"] + cd["sum_emb"]
            ck["weight"] += cd["weight"]
            norm = float(np.linalg.norm(ck["sum_emb"]))
            ck["emb"] = ck["sum_emb"] / max(norm, 1e-12)
            del clusters[drop]

        id_map = {tid: tid for tid in tids}
        for root_id, c in clusters.items():
            for member_id in c["members"]:
                id_map[member_id] = root_id
        return id_map

    def save_npz(self, output_path: Path, id_map: dict[int, int] | None = None) -> None:
        """Save merged canonical tracklets to .npz for multi-camera matching."""
        merged: dict[int, dict[str, Any]] = {}
        for raw_id, track in self.tracks.items():
            cid = id_map.get(raw_id, raw_id) if id_map else raw_id
            if cid not in merged:
                merged[cid] = {
                    "start_time": track["start_time"],
                    "end_time": track["end_time"],
                    "num_samples": track["num_samples"],
                    "embedding": track["embedding"].copy(),
                }
            else:
                m = merged[cid]
                total = m["num_samples"] + track["num_samples"]
                blended = (m["embedding"] * m["num_samples"] + track["embedding"] * track["num_samples"]) / total
                m["embedding"] = (blended / (np.linalg.norm(blended) + 1e-12)).astype(np.float32)
                m["start_time"] = min(m["start_time"], track["start_time"])
                m["end_time"] = max(m["end_time"], track["end_time"])
                m["num_samples"] = total

        track_ids = sorted(merged.keys())
        if not track_ids:
            np.savez(
                output_path,
                camera_id=np.array(self.camera_id),
                track_ids=np.empty((0,), dtype=np.int64),
                start_times=np.empty((0,), dtype=np.float64),
                end_times=np.empty((0,), dtype=np.float64),
                num_samples=np.empty((0,), dtype=np.int64),
                embeddings=np.empty((0, self.embedding_dim), dtype=np.float32),
            )
            return

        np.savez(
            output_path,
            camera_id=np.array(self.camera_id),
            track_ids=np.array(track_ids, dtype=np.int64),
            start_times=np.array([merged[t]["start_time"] for t in track_ids], dtype=np.float64),
            end_times=np.array([merged[t]["end_time"] for t in track_ids], dtype=np.float64),
            num_samples=np.array([merged[t]["num_samples"] for t in track_ids], dtype=np.int64),
            embeddings=np.stack([merged[t]["embedding"] for t in track_ids], axis=0),
        )


def rewrite_jsonl_track_ids(input_path: Path, output_path: Path, id_map: dict[int, int]) -> None:
    """Apply the canonical ID map to both people and poses in a JSONL file."""
    with input_path.open("r", encoding="utf-8") as src, output_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as dst:
        for line in src:
            record = json.loads(line)
            for person in record.get("people", []):
                tid = person.get("track_id")
                if tid is not None and int(tid) in id_map:
                    person["track_id"] = id_map[int(tid)]
            for pose in record.get("poses", []):
                tid = pose.get("track_id")
                if tid is not None and int(tid) in id_map:
                    pose["track_id"] = id_map[int(tid)]
            dst.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")