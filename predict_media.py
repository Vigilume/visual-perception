"""Save media annotated with YOLO26s detections and RTMPose-S keypoints."""

import argparse
from pathlib import Path

import cv2

from src.detection.detection import detect_batch, load_detector
from src.pose.rtmpose_s import RtmposeSEstimator
from src.tracking.tracking import ByteTrack

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".mpeg", ".mpg", ".webm"}
DEFAULT_POSE = "models/pose/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504/end2end.onnx"
# RTMPose confidence is the product of the SimCC X/Y peak probabilities,
# which is much smaller than the usual single-axis confidence score.
DEFAULT_KEYPOINT_CONF = 1e-6
SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8),
            (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def annotate(frame, detections, people, poses, keypoint_conf=DEFAULT_KEYPOINT_CONF):
    canvas = frame.copy()
    for item in detections + people:
        x1, y1, x2, y2 = map(int, item["xyxy"])
        label = f'{item["class_name"]} {item["confidence"]:.2f}'
        track_id = item.get("track_id")
        if track_id is not None:
            label += f" id:{track_id}"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(canvas, label, (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 200, 0), 1, cv2.LINE_AA)
    for pose in poses:
        points = pose["keypoints"]
        for x, y, score in points:
            if score >= keypoint_conf:
                cv2.circle(canvas, (int(x), int(y)), 3, (0, 0, 255), -1)
        for first, second in SKELETON:
            if points[first][2] >= keypoint_conf and points[second][2] >= keypoint_conf:
                cv2.line(canvas, tuple(map(int, points[first][:2])),
                         tuple(map(int, points[second][:2])), (255, 100, 0), 2)
    return canvas


def main():
    parser = argparse.ArgumentParser(description="Annotate media with YOLO26s + RTMPose-S.")
    parser.add_argument("input", help="Path to an image or video")
    parser.add_argument("--detector-weights", default="models/detection/yolo26s.pt")
    parser.add_argument("--pose-weights", default=DEFAULT_POSE)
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
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    detector = load_detector(args.detector_weights)
    pose = RtmposeSEstimator(args.pose_weights, device=args.device)
    is_video = suffix in VIDEO_EXTENSIONS
    tracker = ByteTrack(args.tracker) if is_video else None

    def process(frame):
        _, detections, people = detect_batch(
            detector, [frame], imgsz=args.imgsz, conf=args.det_conf,
            device=args.device, tracker=tracker, agnostic_nms=True,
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
