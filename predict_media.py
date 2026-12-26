"""Save media annotated with YOLO26s detections, RTMPose-S keypoints, and optional OSNet Re-ID."""

import argparse
import json
from pathlib import Path
from typing import Any

import cv2

from src.detection.detection import detect_batch, load_detector
from src.pose.rtmpose_s import RtmposeSEstimator
from src.reid.osnet_onnx import OSNetExtractor
from src.reid.tracklet_bank import TrackletBank
from src.tracking.tracking import ByteTrack

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpeg", ".mpg", ".webm"}
DEFAULT_POSE = "models/pose/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504/end2end.onnx"
DEFAULT_REID = "models/reid/osnet_ain_x1_0_msmt17.onnx"
# RTMPose confidence is the product of the SimCC X/Y peak probabilities,
# which is much smaller than the usual single-axis confidence score.
DEFAULT_KEYPOINT_CONF = 1e-6
SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8),
    (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]


def annotate(frame, detections, people, poses, keypoint_conf=DEFAULT_KEYPOINT_CONF):
    canvas = frame.copy()
    for item in detections + people:
        x1, y1, x2, y2 = map(int, item["xyxy"])
        label = f'{item["class_name"]} {item["confidence"]:.2f}'
        track_id = item.get("track_id")
        if track_id is not None:
            label += f" id:{track_id}"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(
            canvas,
            label,
            (x1, max(18, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 200, 0),
            1,
            cv2.LINE_AA,
        )
    for pose in poses:
        points = pose["keypoints"]
        for x, y, score in points:
            if score >= keypoint_conf:
                cv2.circle(canvas, (int(x), int(y)), 3, (0, 0, 255), -1)
        for first, second in SKELETON:
            if points[first][2] >= keypoint_conf and points[second][2] >= keypoint_conf:
                cv2.line(
                    canvas,
                    tuple(map(int, points[first][:2])),
                    tuple(map(int, points[second][:2])),
                    (255, 100, 0),
                    2,
                )
    return canvas


def load_jsonl_by_frame(jsonl_path: Path) -> dict[int, dict[str, Any]]:
    """Load processed frame records from a run_pipeline.py JSONL file."""
    records: dict[int, dict[str, Any]] = {}
    with jsonl_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("status") == "processed":
                records[int(record["frame_id"])] = record
    return records


def render_from_jsonl(
    source: Path,
    jsonl_path: Path,
    output_dir: Path,
    is_video: bool,
    keypoint_conf: float,
) -> Path:
    """Render annotated media directly from an existing pipeline JSONL without re-running models."""
    records_by_frame = load_jsonl_by_frame(jsonl_path)

    if not is_video:
        frame = cv2.imread(str(source))
        if frame is None:
            raise RuntimeError(f"Could not read image: {source}")
        record = records_by_frame.get(0, {})
        annotated = annotate(
            frame,
            record.get("detections", []),
            record.get("people", []),
            record.get("poses", []),
            keypoint_conf=keypoint_conf,
        )
        output_path = output_dir / f"{source.stem}_annotated{source.suffix}"
        if not cv2.imwrite(str(output_path), annotated):
            raise RuntimeError(f"Could not save annotated image: {output_path}")
        return output_path

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {source}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    output_path = output_dir / f"{source.stem}_annotated.mp4"
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create output video: {output_path}")

    next_expected_id = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            next_position = float(capture.get(cv2.CAP_PROP_POS_FRAMES))
            decoded_id = int(round(next_position)) - 1 if next_position > 0 else next_expected_id
            decoded_id = max(decoded_id, next_expected_id)
            next_expected_id = decoded_id + 1

            record = records_by_frame.get(decoded_id)
            if record is not None:
                annotated = annotate(
                    frame,
                    record.get("detections", []),
                    record.get("people", []),
                    record.get("poses", []),
                    keypoint_conf=keypoint_conf,
                )
            else:
                annotated = frame
            writer.write(annotated)
    finally:
        capture.release()
        writer.release()

    return output_path


def run_video_with_reid(
    source: Path,
    output_dir: Path,
    detector: Any,
    pose: RtmposeSEstimator,
    tracker: ByteTrack,
    reid_extractor: OSNetExtractor,
    args: argparse.Namespace,
) -> Path:
    """Run 2-pass inference + OSNet tracklet linking, then render video with unified IDs."""
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {source}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    tracklet_bank = TrackletBank(
        camera_id=args.camera_id,
        embedding_dim=reid_extractor.embedding_dim,
    )
    cached_predictions: list[tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]] = []

    # Pass 1: Detect, track, estimate pose, and accumulate OSNet tracklet embeddings
    frame_idx = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            _, detections, people = detect_batch(
                detector,
                [frame],
                imgsz=args.imgsz,
                conf=args.det_conf,
                device=args.device,
                tracker=tracker,
                agnostic_nms=True,
            )
            poses = pose.predict_batch([frame], people)[0]
            reid_embs = reid_extractor.extract_batch([frame], people)[0]
            objects = [item for item in detections[0] if item["class_id"] != 0]

            timestamp = frame_idx / fps
            tracklet_bank.update(people[0], poses, reid_embs, timestamp)
            cached_predictions.append((objects, people[0], poses))
            frame_idx += 1
    finally:
        capture.release()

    # Link fragmented tracklets into one canonical ID per person
    id_map = tracklet_bank.build_global_id_map(similarity_threshold=args.reid_threshold)
    merged_count = sum(1 for raw_id, cid in id_map.items() if raw_id != cid)
    print(f"Re-ID merged {merged_count} fragmented tracklet(s) (threshold={args.reid_threshold}).")

    for _, frame_people, frame_poses in cached_predictions:
        for person in frame_people:
            tid = person.get("track_id")
            if tid is not None and int(tid) in id_map:
                person["track_id"] = id_map[int(tid)]
        for pose_item in frame_poses:
            tid = pose_item.get("track_id")
            if tid is not None and int(tid) in id_map:
                pose_item["track_id"] = id_map[int(tid)]

    # Pass 2: Render annotated video using unified IDs from frame 0
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Could not reopen video for rendering: {source}")
    output_path = output_dir / f"{source.stem}_annotated.mp4"
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create output video: {output_path}")

    try:
        for objects, frame_people, frame_poses in cached_predictions:
            ok, frame = capture.read()
            if not ok:
                break
            writer.write(
                annotate(
                    frame,
                    objects,
                    frame_people,
                    frame_poses,
                    keypoint_conf=args.keypoint_conf,
                )
            )
    finally:
        capture.release()
        writer.release()

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Annotate media with YOLO26s + RTMPose-S + optional OSNet Re-ID."
    )
    parser.add_argument("input", help="Path to an image or video")
    parser.add_argument(
        "--from-jsonl",
        default=None,
        help="Render directly from an existing run_pipeline.py JSONL file without re-running models",
    )
    parser.add_argument("--detector-weights", default="models/detection/yolo26s.pt")
    parser.add_argument("--pose-weights", default=DEFAULT_POSE)
    parser.add_argument("--reid-weights", default=DEFAULT_REID)
    parser.add_argument(
        "--enable-reid",
        action="store_true",
        help="Enable 2-pass OSNet Re-ID tracklet merging for videos",
    )
    parser.add_argument(
        "--reid-threshold",
        type=float,
        default=0.65,
        help="Cosine similarity threshold for merging tracklets (default: 0.65)",
    )
    parser.add_argument("--camera-id", default="camera_01", help="Camera ID used for Re-ID tracklets")
    parser.add_argument("--tracker", default="configs/trackers/bytetrack_buffer_60.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--det-conf", type=float, default=0.10)
    parser.add_argument(
        "--keypoint-conf",
        type=float,
        default=DEFAULT_KEYPOINT_CONF,
        help="Minimum RTMPose keypoint score to draw (default: 1e-6)",
    )
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    source = Path(args.input)
    if not source.is_file():
        raise FileNotFoundError(f"Input file not found: {source}")
    suffix = source.suffix.lower()
    if suffix not in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix}")
    if not 0.0 <= args.reid_threshold <= 1.0:
        parser.error("--reid-threshold must be between 0 and 1")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    is_video = suffix in VIDEO_EXTENSIONS

    if args.from_jsonl:
        jsonl_path = Path(args.from_jsonl)
        if not jsonl_path.is_file():
            raise FileNotFoundError(f"JSONL file not found: {jsonl_path}")
        output_path = render_from_jsonl(
            source, jsonl_path, output_dir, is_video, keypoint_conf=args.keypoint_conf
        )
        print(f"Annotated output saved to: {output_path}")
        return

    detector = load_detector(args.detector_weights)
    pose = RtmposeSEstimator(args.pose_weights, device=args.device)
    tracker = ByteTrack(args.tracker) if is_video else None

    if is_video and args.enable_reid:
        reid_extractor = OSNetExtractor(args.reid_weights, device=args.device)
        output_path = run_video_with_reid(
            source, output_dir, detector, pose, tracker, reid_extractor, args
        )
        print(f"Annotated output saved to: {output_path}")
        return

    def process(frame):
        _, detections, people = detect_batch(
            detector,
            [frame],
            imgsz=args.imgsz,
            conf=args.det_conf,
            device=args.device,
            tracker=tracker,
            agnostic_nms=True,
        )
        poses = pose.predict_batch([frame], people)[0]
        objects = [item for item in detections[0] if item["class_id"] != 0]
        return annotate(
            frame,
            objects,
            people[0],
            poses,
            keypoint_conf=args.keypoint_conf,
        )

    if not is_video:
        frame = cv2.imread(str(source))
        if frame is None:
            raise RuntimeError(f"Could not read image: {source}")
        output_path = output_dir / f"{source.stem}_annotated{source.suffix}"
        if not cv2.imwrite(str(output_path), process(frame)):
            raise RuntimeError(f"Could not save annotated image: {output_path}")
    else:
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {source}")
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        output_path = output_dir / f"{source.stem}_annotated.mp4"
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not writer.isOpened():
            capture.release()
            raise RuntimeError(f"Could not create output video: {output_path}")
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                writer.write(process(frame))
        finally:
            capture.release()
            writer.release()

    print(f"Annotated output saved to: {output_path}")


if __name__ == "__main__":
    main()