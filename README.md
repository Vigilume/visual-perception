# Visual Perception Pipeline

This project processes images or videos with YOLO26s and RTMPose-S and writes one machine-readable JSON record per source frame. YOLO26s detects every COCO class, including people; its person boxes are passed to the top-down RTMPose-S estimator. Optional ByteTrack IDs are written in the JSON Lines (`.jsonl`) output.

## 1. Pipeline overview

For each decoded frame, `run_pipeline.py`:

1. Reads the image/video and preserves the source frame index.
2. Runs YOLO26s on all 80 COCO classes with class agnostic NMS. The default confidence threshold is `0.10` (the runner allows `0.10–0.15`).
3. Passes YOLO26s person boxes to RTMPose-S, which estimates 17 COCO body keypoints per person using the bundled SimCC ONNX model.
4. For videos, applies persistent ByteTrack IDs to YOLO26s detections. Images are not tracked. ByteTrack does not provide ReID embeddings here.
5. Writes processed frames as JSONL. If the video decoder reports a frame-index gap, the output includes explicit `skipped` records for the missing indices.

For each ordered frame batch, YOLO26s detections feed RTMPose-S for pose estimation. The main command writes `<input-name>_predictions.jsonl` into the selected output directory. `predict_media.py` saves annotated media with the same models; it does not produce the pipeline JSONL schema.

## 2. Output schema

The contract is [`schemas/frame_record.schema.json`](schemas/frame_record.schema.json). Each line is a complete JSON object; metadata is repeated on every line.

| Field | Meaning |
|---|---|
| `schema_version` | Currently `"1.0"`. |
| `status` | `"processed"` or `"skipped"`. |
| `camera_id` | Stable source/camera identifier supplied by the caller. |
| `frame_id`, `timestamp` | Source frame index and Unix epoch seconds. For video: start epoch + frame index / source FPS. For a still image: supplied capture epoch. |
| `timestamp_source` | Indicates which timestamp rule was used. |
| `frame_size` | `[width, height]` in pixels. |
| `frame_gap_before`, `skipped_frames_before` | Whether and how many source indices were missing before this record. |
| `model_info` | Model weight paths, input dimensions, confidence/NMS settings, class policy and keypoint convention. |
| `tracker_info` | Tracker configuration for the YOLO26s detections; `enabled` is false for still images. |
| `models_run` | Whether detector and pose inference ran for this record. Both are false for skipped frames. |
| `detections` | YOLO26s detections for non-person COCO classes. |
| `people` | Person detections from YOLO26s. |
| `poses` | RTMPose-S keypoints linked to each person by `detection_index`. |
| `skip_reason` | Present on skipped records; currently `"decoder_frame_gap"`. |

Each detection/person object has `index`, `class_id`, `class_name`, `confidence`, `xyxy`, `track_id`, and `track_source`. `xyxy` is `[x1, y1, x2, y2]` in original-frame pixels. A missing track ID is JSON `null`. YOLO26s uses COCO class IDs 0–79; bag-related IDs are backpack `24`, handbag `26`, suitcase `28`. Person entries use class ID `0` and source `yolo26s`.

Each pose has `detection_index`, `track_id`, and `keypoints`. `keypoints` has exactly 17 `[x, y, confidence]` triples in original-frame pixel coordinates, ordered as `nose`, `left_eye`, `right_eye`, `left_ear`, `right_ear`, `left_shoulder`, `right_shoulder`, `left_elbow`, `right_elbow`, `left_wrist`, `right_wrist`, `left_hip`, `right_hip`, `left_knee`, `right_knee`, `left_ankle`, `right_ankle`.

JSON Schema checks record shapes and types. The supplied validator also checks pose-to-person links, unique person indices, increasing frame IDs, reported frame gaps, monotonic timestamps, and a constant camera ID. Run it with:

```bash
python tools/validate_jsonl.py results/VIRAT_S_000101_predictions.jsonl
```

## 3. Requirements and model files

- Python **3.10+** for the project code (Python 3.11 or 3.12 is a practical choice for broader TensorRT wheel availability).
- Packages in [`requirements.txt`](requirements.txt): `ultralytics`, `opencv-python-headless`, `numpy`, `PyYAML`, `jsonschema`, and `onnxruntime`.
- For GPU inference: an NVIDIA GPU, working NVIDIA driver, CUDA-enabled PyTorch build, and CUDA/TensorRT versions compatible with that driver and GPU. CPU inference is available without TensorRT.
- Detector weights: [`yolo26s.pt` download](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt) → `models/detection/yolo26s.pt`.
- Pose weights: [RTMPose-S ONNX package download](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip) → extract `end2end.onnx` to `models/pose/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504/end2end.onnx`.

Both model files are present in this checkout. Use the download links above if you need to restore them. Generated TensorRT `.engine` files are created locally and are not included. Install `onnxruntime-gpu` instead of `onnxruntime` to run RTMPose-S with CUDA when a compatible GPU runtime is available; otherwise ONNX Runtime uses the CPU provider.

## 4. Run locally

### 4.1 Open the project and create an environment

Open a terminal in `D:\visual_perception_2` (the directory containing `run_pipeline.py`), then create and activate a virtual environment.

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**Linux/macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 4.2 Install PyTorch and project requirements

Install the PyTorch build suited to the machine **first**. For NVIDIA GPU use, select the CUDA build supported by the installed driver using the official [PyTorch installation selector](https://pytorch.org/get-started/locally/). For CPU-only use, choose the CPU build. Then install project packages:

```bash
python -m pip install -r requirements.txt
```

Check GPU availability when using CUDA:

```bash
python -c "import torch; print('torch:', torch.__version__, 'CUDA:', torch.version.cuda, 'available:', torch.cuda.is_available())"
nvidia-smi
```

### 4.3 Run an image or video

Use the actual Unix epoch capture time for the image or the video's first frame. For videos, frame timestamps are calculated from this time and the source FPS. If video FPS metadata is missing or incorrect, pass `--source-fps`.

```bash
python run_pipeline.py work/VIRAT_S_000101.mp4 \
  --camera-id camera_01 \
  --capture-start-epoch 1795363200.0 \
  --detector-weights models/detection/yolo26s.pt \
  --pose-weights models/pose/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504/end2end.onnx \
  --tracker configs/trackers/bytetrack_buffer_60.yaml \
  --output results
```

PowerShell equivalent (use backticks for line continuation):

```powershell
python run_pipeline.py work/VIRAT_S_000101.mp4 `
  --camera-id camera_01 `
  --capture-start-epoch 1795363200.0 `
  --detector-weights models/detection/yolo26s.pt `
  --pose-weights models/pose/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504/end2end.onnx `
  --tracker configs/trackers/bytetrack_buffer_60.yaml `
  --output results
```

For a still image, give its capture epoch in the same argument and use an image path. Useful options:

| Option | Default | Purpose |
|---|---:|---|
| `--device` | `0` | Ultralytics device (`0` for first GPU, or `cpu`). |
| `--imgsz` | `640` | Inference image size. |
| `--batch-size` | `4` | Frames per inference batch; must be at least 1. |
| `--det-conf` | `0.10` | Object confidence threshold (allowed range `0.10–0.15`). |
| `--nms-iou` | `0.70` | NMS IoU threshold. |
| `--max-detections` | `300` | Maximum detections per frame. |
| `--start-frame` | `0` | Starting source frame index. Output IDs retain source numbering. |
| `--max-frames` | all | Limit processed source frames. |
| `--source-fps` | video metadata | Override the video's reported frame rate. |
| `--tracker` | built-in defaults | Set the shared ByteTrack config for all detected classes. Legacy `--object-tracker` and `--person-tracker` options also select this same shared tracker. |

Available tracker configs use buffers of 30, 60, or 90 **processed tracker frames** (not seconds): `configs/trackers/bytetrack_buffer_{30,60,90}.yaml`. YOLO26s tracks all classes in one stream; the default is Ultralytics' built-in `bytetrack.yaml`.

The command prints a summary with processed/skipped counts, inference and end-to-end FPS, elapsed time, and output path.

## 5. TensorRT GPU optimization (optional)

TensorRT can improve NVIDIA GPU inference speed. YOLO26s can run through Ultralytics TensorRT engines. RTMPose-S is provided as ONNX and uses ONNX Runtime by default. Serialized engines are hardware/runtime/platform dependent and should be rebuilt when those change. See the [Ultralytics TensorRT guide](https://docs.ultralytics.com/integrations/tensorrt/) and the [NVIDIA TensorRT support matrix](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html).

### 5.1 Install TensorRT

First get the CUDA-enabled PyTorch installation working and verify `torch.cuda.is_available()` and `nvidia-smi`. Install the TensorRT Python package matching the CUDA **major version** reported by `torch.version.cuda`. For example:

```bash
# CUDA 12.x PyTorch
python -m pip install --upgrade tensorrt-cu12

# CUDA 13.x PyTorch (use instead of the CUDA 12 command above)
python -m pip install --upgrade tensorrt-cu13
```

On Windows, follow NVIDIA's current [TensorRT pip installation guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/install-pip.html) for supported Python, driver and wheel combinations. On Linux, the same CUDA-matched pip wheel is the straightforward Python setup. Jetson users should use the TensorRT version supplied for their JetPack release. Confirm the installation:

```bash
python -c "import tensorrt as trt; print('TensorRT:', trt.__version__)"
```

Do not install a TensorRT wheel solely because it is the newest version: its CUDA variant, Python version, OS, GPU, and driver must fit the environment.

### 5.2 Export YOLO26s to an FP16 engine

Export on the GPU that will run inference. These example settings use `imgsz=640`, dynamic batch up to 4, and FP16:

```python
from ultralytics import YOLO

detector_engine = YOLO("models/detection/yolo26s.pt").export(
    format="engine", imgsz=640, batch=4, dynamic=True,
    half=True, device=0, workspace=4,
)
print(detector_engine)
```

Pass the detector engine path to `--detector-weights`. RTMPose-S continues to use its ONNX file through ONNX Runtime. Keep inference shapes within each engine's profile.

Example using the resulting engines:

```bash
python run_pipeline.py work/VIRAT_S_000101.mp4 \
  --camera-id camera_01 \
  --capture-start-epoch 1795363200.0 \
  --detector-weights models/detection/yolo26s.engine \
  --pose-weights models/pose/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504/end2end.onnx \
  --output results --device 0 --imgsz 640 --batch-size 4
```

## Project layout

```text
visual_perception_2/
├── configs/trackers/       # ByteTrack buffer variants
├── models/                 # Detector/pose weights (local files)
├── schemas/                # JSON Schema for frame records
├── src/detection/          # Object detection adapter
├── src/pose/               # Top-down RTMPose-S ONNX adapter
├── src/tracking/           # Persistent ByteTrack adapter
├── tools/validate_jsonl.py # JSONL/schema/link/order validation
├── work/                   # Local input videos
├── run_pipeline.py         # Main JSONL pipeline
├── predict_media.py        # YOLO26s + RTMPose-S annotated-media helper
└── requirements.txt
```

The current `work/` folder contains `20261118_131943.mp4`, `mot17_preview.mp4`, and `VIRAT_S_000101.mp4`. Pipeline results are written to `results/` by default; annotated media from `predict_media.py` is written to `outputs/` by default. These output folders are created when the commands run.

