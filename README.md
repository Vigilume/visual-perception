# Visual Perception Pipeline

This project processes images or videos with **YOLO26s**, **RTMPose-S**, and optional **OSNet-AIN Person Re-Identification (Re-ID)**, writing one machine-readable JSON record per source frame. YOLO26s detects all 80 COCO classes, including people; its person boxes are passed to the top-down RTMPose-S estimator. For videos, ByteTrack assigns persistent track IDs, and optional OSNet-AIN Re-ID merges fragmented person IDs across occlusions and re-entries.

## 1. Pipeline overview

For each decoded frame, `run_pipeline.py`:

1. Reads the image/video and preserves the source frame index.
2. Runs YOLO26s on all 80 COCO classes with class-agnostic NMS. The default confidence threshold is `0.10` (the runner allows `0.10–0.15`).
3. Passes YOLO26s person boxes to RTMPose-S, which estimates 17 COCO body keypoints per person using the bundled SimCC ONNX model.
4. For videos, applies persistent ByteTrack IDs to YOLO26s detections. Images are not tracked.
5. *(Optional, `--enable-reid`)* Extracts L2-normalized appearance embeddings for tracked person crops using **OSNet-AIN (`osnet_ain_x1_0_msmt17`)** into `TrackletBank`. After processing the video, `build_global_id_map()` merges fragmented tracklets **highest-similarity-first** using exact non-contiguous appearance segments (with `overlap_tolerance_sec = 2.0` to absorb ByteTrack's 60-frame buffer handoffs) and remaps `track_id` values in the output JSONL.
6. Writes processed frames as `<input-name>_predictions.jsonl` (and `<input-name>_tracklets.npz` when Re-ID is enabled). If the video decoder reports a frame-index gap, the output includes explicit `skipped` records for the missing indices.

`predict_media.py` renders annotated videos/images. Passing `--from-jsonl <predictions.jsonl>` draws the finalized (Re-ID–merged) boxes, IDs, and skeletons directly from the pipeline output without re-running model inference.

## 2. Output schema

The contract is [`schemas/frame_record.schema.json`](schemas/frame_record.schema.json). Each line is a complete JSON object; metadata is repeated on every line.

| Field | Meaning |
| --- | --- |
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

When `--enable-reid` is active, the pipeline also writes `<input-name>_tracklets.npz` containing per-person `track_ids`, L2-normalized `embeddings`, `start_times`, `end_times`, and `num_samples` for downstream evaluation or multi-camera matching.

JSON Schema checks record shapes and types. The supplied validator also checks pose-to-person links, unique person indices, increasing frame IDs, reported frame gaps, monotonic timestamps, and a constant camera ID. Run it with:

```bash
python tools/validate_jsonl.py results/VIRAT_S_000101_predictions.jsonl
```

## 3. Requirements and model files

* Python **3.10+** for the project code (Python 3.11 or 3.12 is a practical choice for broader TensorRT wheel availability).
* Packages in [`requirements.txt`](requirements.txt): `ultralytics`, `opencv-python-headless`, `numpy`, `PyYAML`, `jsonschema`, and `onnxruntime`.
* For GPU inference: an NVIDIA GPU, working NVIDIA driver, CUDA-enabled PyTorch build, and CUDA/TensorRT versions compatible with that driver and GPU. CPU inference is available without TensorRT.
* Detector weights: [`yolo26s.pt` download](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt) → `models/detection/yolo26s.pt`.
* Pose weights: [RTMPose-S ONNX package download](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip) → extract `end2end.onnx` to `models/pose/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504/end2end.onnx`.
* Re-ID weights: [OSNet-AIN ONNX download (`osnet_ain_x1_0_msmt17.onnx`, input `256x128`)](https://huggingface.co/mprib/osnet-ain-x1-0-msmt17-onnx/blob/main/osnet_ain_x1_0_msmt17.onnx) → `models/reid/osnet_ain_x1_0_msmt17.onnx`.

Generated TensorRT `.engine` files are hardware-specific and created locally (not tracked in git). Install `onnxruntime-gpu` instead of `onnxruntime` to run RTMPose-S and OSNet-AIN with CUDA when TensorRT is not used.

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

**Bash (with Re-ID enabled):**

```bash
python run_pipeline.py work/VIRAT_S_000101.mp4 \
  --camera-id camera_01 \
  --capture-start-epoch 1795363200.0 \
  --detector-weights models/detection/yolo26s.pt \
  --pose-weights models/pose/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504/end2end.onnx \
  --tracker configs/trackers/bytetrack_buffer_60.yaml \
  --enable-reid \
  --reid-threshold 0.65 \
  --output results
```

**Windows PowerShell:**

```powershell
python run_pipeline.py work/VIRAT_S_000101.mp4 `
  --camera-id camera_01 `
  --capture-start-epoch 1795363200.0 `
  --detector-weights models/detection/yolo26s.pt `
  --pose-weights models/pose/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504/end2end.onnx `
  --tracker configs/trackers/bytetrack_buffer_60.yaml `
  --enable-reid `
  --reid-threshold 0.65 `
  --output results
```

**Render annotated video from the finalized JSONL (no re-inference):**

```bash
python predict_media.py work/VIRAT_S_000101.mp4 \
  --from-jsonl results/VIRAT_S_000101_predictions.jsonl \
  --output outputs
```

Useful options:

| Option | Default | Purpose |
| --- | ---: | --- |
| `--device` | `0` | Ultralytics device (`0` for first GPU, or `cpu`). |
| `--imgsz` | `640` | Inference image size. |
| `--batch-size` | `4` | Frames per inference batch; must be at least 1. |
| `--det-conf` | `0.10` | Object confidence threshold (allowed range `0.10–0.15`). |
| `--nms-iou` | `0.70` | NMS IoU threshold. |
| `--max-detections` | `300` | Maximum detections per frame. |
| `--start-frame` | `0` | Starting source frame index. Output IDs retain source numbering. |
| `--max-frames` | all | Limit processed source frames. |
| `--source-fps` | video metadata | Override the video's reported frame rate. |
| `--tracker` | built-in defaults | Shared ByteTrack config for all detected classes (`bytetrack_buffer_{30,60,90}.yaml`). |
| `--enable-reid` | `false` | Enable OSNet-AIN person Re-ID tracklet merging and `.npz` bank export. |
| `--reid-threshold` | `0.65` | Cosine similarity threshold for merging non-overlapping tracklets (can be raised to `0.70–0.72` for busier scenes). |

Available tracker configs use buffers of 30, 60, or 90 **processed tracker frames** (not seconds): `configs/trackers/bytetrack_buffer_{30,60,90}.yaml`.

## 5. TensorRT GPU optimization (optional)

All three models (**YOLO26s FP16**, **RTMPose-S FP32**, and **OSNet-AIN FP32**) can run as serialized TensorRT `.engine` files for real-time NVIDIA GPU inference. Serialized engines are hardware- and TensorRT-version dependent and must be built on the target GPU.

### 5.1 Install TensorRT

Install the TensorRT Python package matching the CUDA **major version** reported by `torch.version.cuda`:

```bash
# CUDA 12.x PyTorch
python -m pip install --upgrade tensorrt-cu12

# CUDA 13.x PyTorch
python -m pip install --upgrade tensorrt-cu13
```

Confirm the installation:

```bash
python -c "import tensorrt as trt; print('TensorRT:', trt.__version__)"
```

### 5.2 Export YOLO26s to an FP16 engine

```python
from ultralytics import YOLO

detector_engine = YOLO("models/detection/yolo26s.pt").export(
    format="engine", imgsz=640, batch=4, dynamic=True,
    half=True, device=0, workspace=4,
)
print(detector_engine)
```

RTMPose-S (`256x192`, dynamic batch `1..64`) and OSNet-AIN (`256x128`, dynamic batch `1..64`) can be compiled to FP32 TensorRT engines using `trt.OnnxParser` and routed through the `TensorRTSession` adapter (see the Colab TensorRT notebook).

### 5.3 Benchmark summary (NVIDIA T4, 3,027 frames, Re-ID enabled)

| Metric | Result |
| --- | ---: |
| **Pure Model Inference (YOLO FP16 + RTMPose FP32 + OSNet FP32)** | **36.05 FPS** |
| **End-to-End JSONL + Re-ID Pipeline (without video export)** | **23.81 FPS** |
| **Annotated Video Export (`--from-jsonl`)** | **30.62 FPS** |
| **OSNet-AIN TensorRT vs. ONNX Runtime CUDA** | **1.53x–2.22x speedup** (up to 968.7 crops/s) |
| **OSNet-AIN Numerical Parity (TRT FP32 vs. ORT CUDA FP32)** | **1.000000** cosine sim (`max_abs_err = 7.1e-7`) |

## 6. Extending to Multi-Camera Re-ID (MTMC)

Because each camera run already outputs synchronized Unix-epoch `timestamp` values, a constant `camera_id`, and an L2-normalized tracklet bank (`*_tracklets.npz`), this pipeline extends cleanly to **Multi-Target Multi-Camera (MTMC)** tracking as a **Stage 2 cross-camera association** step without modifying the per-camera inference code.

### 6.1 Architecture flow

```text
Camera 1 ──► run_pipeline.py --camera-id cam_01 --enable-reid ──► cam_01_predictions.jsonl + cam_01_tracklets.npz
Camera 2 ──► run_pipeline.py --camera-id cam_02 --enable-reid ──► cam_02_predictions.jsonl + cam_02_tracklets.npz
Camera N ──► run_pipeline.py --camera-id cam_N  --enable-reid ──► cam_N_predictions.jsonl  + cam_N_tracklets.npz
                                                                             │
                                                                             ▼
                                                            Stage 2: Cross-Camera Matcher
                                                        (OSNet cosine sim + camera topology)
                                                                             │
                                                                             ▼
                                                   global_id_map: (camera_id, local_id) → global_id
```

### 6.2 Implementation steps

1. **Synchronize camera clocks:** Pass each camera's true Unix epoch start time via `--capture-start-epoch` (NTP-synced in live deployments) and a unique `--camera-id`.
2. **Run Stage 1 per camera:** Execute `run_pipeline.py --enable-reid` independently per camera (in parallel across workers/GPUs). This resolves intra-camera fragmentation first and produces one clean embedding per person per camera in `*_tracklets.npz`.
3. **Define camera topology & spatio-temporal constraints:**
   * **Non-overlapping cameras:** Disallow merges when two tracklets from different cameras overlap in time (a person cannot be in two non-overlapping zones simultaneously), and enforce a realistic travel-time window `[min_travel_sec, max_travel_sec]` between camera pairs.
   * **Overlapping cameras:** Allow simultaneous timestamps for camera pairs whose fields of view overlap.
4. **Cross-camera clustering:** Load all `*_tracklets.npz` files, compute pairwise cosine similarity between L2-normalized embeddings across cameras, and merge pairs **highest-similarity-first** (similar to `TrackletBank.build_global_id_map()`) subject to the topology constraints.
   * *Threshold tip:* Cross-camera lighting and viewpoint shifts slightly lower cosine similarity compared to single-camera re-entries; start with a cross-camera threshold around `0.62–0.68` and calibrate on your camera pairs.
5. **Assign `global_person_id`:** Map every `(camera_id, local_track_id)` pair to its unified `global_person_id` when writing to your downstream database or post-processed JSONL files.

## Project layout

```text
visual_perception_2/
├── configs/trackers/       # ByteTrack buffer variants (30, 60, 90 frames)
├── models/
│   ├── detection/          # YOLO26s weights / .engine
│   ├── pose/               # RTMPose-S ONNX / .engine
│   └── reid/               # OSNet-AIN ONNX / .engine
├── schemas/                # JSON Schema for frame records
├── src/detection/          # Object detection adapter
├── src/pose/               # Top-down RTMPose-S ONNX/TRT adapter
├── src/reid/               # OSNet-AIN extractor & TrackletBank merging
├── src/tracking/           # Persistent ByteTrack adapter
├── tools/validate_jsonl.py # JSONL/schema/link/order validation
├── work/                   # Local input videos
├── run_pipeline.py         # Main JSONL + Re-ID pipeline
├── predict_media.py        # Annotated-media renderer (supports --from-jsonl)
└── requirements.txt
```

Pipeline results (`*_predictions.jsonl` and `*_tracklets.npz`) are written to `results/` by default; annotated media from `predict_media.py` is written to `outputs/` by default.