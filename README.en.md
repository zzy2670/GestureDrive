# GestureDrive · Two-stage hand gesture recognition and motion control for differential-drive robots

[中文](README.md) · [Interactive demo](https://zzy2670.github.io/GestureDrive/en.html) · [Inference video](media/demo_en.mp4) · [Pretrained weights v1.0.0](https://github.com/zzy2670/GestureDrive/releases/tag/v1.0.0)

GestureDrive reads RGB frames from a monocular camera, a video or a sequence of images. SSDLite320 locates the hands and ResNet classifies each crop. An arbiter combines all votes in a frame into one command. A ROS 1 controller converts it to linear and angular velocity.

With merged labels, ResNet-18 returned the correct command for **91.84%** of images from held-out HaGRID participants. Inference averaged **33.07 ms** per image on eight CPU threads.

<a href="media/demo_en.mp4"><img width="100%" src="media/hero_gesture_control_en.gif" alt="Detection, arbitration and drive replay"></a>

The [replay data](benchmarks/replay.json) records boxes, class probabilities and votes. Faces are blurred in the single-hand photographs. For the two-hand tests, the detector and classifier ran again on pairs of crops joined into a single image. The animation integrates commanded velocities to draw the path.

## Hand detection and gesture classification

![Figure 1 · From monocular images to differential-drive commands](media/fig1_cascade_vision_control_architecture_en.png)

### From a bounding box to a classifier input

SSDLite320-MobileNetV3 predicts hand locations on a 320 × 320 input. The released model retains boxes with a detection score of at least 0.30.

Each square crop shares the center of its box and spans 1.2 times the longer side. The margin keeps context around the fingertips and wrist. The classifier receives a 224 × 224 image.

The [inference module](src/gesture_control/inference.py) normalizes the RGB channels and estimates six class probabilities. The release also uses 0.30 for classification. Detection scores select regions to crop. Classification scores determine which hands vote.

### Training the head and fine-tuning the final residual stage

ResNet-18, ResNet-34 and ResNet-50 share the crop pipeline and a two-stage training schedule.

1. Freeze the backbone, cache training and validation features, and fit a six-class head.
2. Unfreeze `layer4` and update the last residual stage together with the head. Earlier stages stay frozen.

With original labels, Optuna TPE ranks head settings by validation macro F1. Each merged-label run trains a new head using the [selected settings](configs/frozen_heads.json) for the same split and depth.

### Optional MediaPipe landmark baseline

The [geometric classifier](src/gesture_control/mediapipe_baseline.py) estimates finger extension from relative hand landmark positions. Using the same command IDs and arbitration rules lets you compare its decisions with those of the image classifier.

## Gesture labels and velocity commands

The original scheme assigns the V signs `peace` and `peace_inverted` to forward. Two raised fingers held together belong to the other class.

The [merged scheme](benchmarks/semantic_merge.json) adds `two_up` and `two_up_inverted` to forward. The target remains ID 1 across both wrist orientations and both finger spacings.

| Gesture (merged) | Model index | Controller ID | Action | Linear (m/s) | Angular (rad/s) |
|---|---:|---:|---|---:|---:|
| Other | 0 | 0 | Abstain | 0 | 0 |
| V sign or two fingers together | 1 | 1 | Forward | +0.20 | 0 |
| Open palm | 2 | 2 | Reverse | −0.20 | 0 |
| Thumb up | 4 | 3 | Turn left | 0 | +0.80 |
| Thumb down | 5 | 4 | Turn right | 0 | −0.80 |
| Fist | 3 | 5 | Stop | 0 | 0 |

The [index conversion](src/gesture_control/arbitration.py) maps fist from model index 3 to controller ID 5. Velocities refer to the final frame decision. One abstaining hand leaves the other votes in effect.

### Convolutional filters and class activation

![Figure 2 · Conv1 filters, layer weights and Grad-CAM overlays on hand crops](media/fig2_feature_filters_and_gradcam_en.png)

The 64 filters in Conv1 span 7 × 7 pixels each and show patterns of color and edge orientation. Each crop is paired with a Grad-CAM map from `layer4`, showing where the response falls relative to finger gaps, palm edges and the thumb.

![Figure 6 · Single-hand predictions, two-finger poses, conflicting votes and a Gazebo drive schematic](media/fig6_example_gallery_and_ros_gazebo_en.png)

In Figure 6, forward scores for the four two-finger examples are 0.847, 0.882, 0.919 and 0.931. The last panel shows a kinematic example, integrating velocity commands at 20 Hz over the floor plan of `workshop.world`.

## Multi-hand arbitration and the ROS watchdog

![Reverse, stop override and zero velocity on conflicting directions](media/arbitration_override_loop_en.gif)

The arbiter processes each frame independently. It drops ID 0 votes and applies the first matching rule.

| Active votes | Example | Output |
|---|---|---|
| Includes a fist | 2, 5, 3 | 5, stop immediately |
| One distinct direction | 1, 1 | 1, forward |
| Multiple directions | 2, 3 | 0, zero velocity |
| No active votes | Empty frame or all abstain | 0, zero velocity |

![Figure 3 · All 36 two-hand combinations and three example scenes](media/fig3_safety_arbitration_matrix_and_cases_en.png)

The [exhaustive test](scripts/verify_metrics_and_arbitration.py) covers all 1,555 sequences of length 0 through 4, including the empty sequence, repeated votes and every ordering.

### Motion command lifetime

The [prediction bridge](ros_bridge/gesture_drive_control/scripts/prediction_bridge.py) reads one JSON object per line and publishes to `/gesture_drive_control/command`. The [controller](ros_bridge/gesture_drive_control/scripts/controller.py) publishes `geometry_msgs/Twist` on `/gesture_drive_control/cmd_vel`.

1. Timestamps must increase. A message may trail the host clock by up to 0.75 s or lead it by up to 0.25 s.
2. Motion requires `accepted=true` and confidence ≥ 0.80. A stop, an empty decision or an invalid message immediately clears both velocities.
3. A 20 Hz watchdog tracks time since the last accepted motion command. The first check after 0.60 s without renewal sets both velocities to zero.

![Confidence threshold, repeated forward commands and watchdog timeout](media/ros_watchdog_braking_en.gif)

## Cross-subject evaluation and CPU latency

Protocol A splits individual images at random. Protocol B partitions by [participant ID](benchmarks/subject_split_audit.json), with 6,379 people in training, 797 in validation and 797 in testing. The sets are disjoint.

| Split | Training images | Validation images | Test images | Test hand boxes |
|---|---:|---:|---:|---:|
| A | 25,468 | 3,185 | 3,180 | 3,917 |
| B | 25,274 | 3,457 | 3,102 | 3,759 |

Image accuracy and macro F1 use the final command for each image. Crop accuracy uses individual hands cropped from ground-truth boxes. The [results file](benchmarks/variants.csv) also lists median and 95th-percentile latency.

| Network | Labels | Split | Image accuracy | Crop accuracy | Macro F1 | CPU (ms/image) |
|---|---|---|---:|---:|---:|---:|
| ResNet-18 | Original | A | 93.62% | 99.34% | 0.9045 | 32.69 |
| ResNet-34 | Original | A | 93.14% | 99.18% | 0.8976 | 43.39 |
| ResNet-50 | Original | A | 94.34% | 99.44% | 0.9137 | 50.65 |
| ResNet-18 | Original | B | 93.07% | 99.15% | 0.8982 | 32.89 |
| ResNet-34 | Original | B | 92.68% | 99.12% | 0.8940 | 43.30 |
| ResNet-50 | Original | B | 93.33% | 99.02% | 0.9037 | 49.62 |
| ResNet-18 | Merged | A | 91.95% | 99.06% | 0.8952 | 32.90 |
| ResNet-34 | Merged | A | 92.17% | 98.90% | 0.8971 | 43.88 |
| ResNet-50 | Merged | A | 92.89% | 99.36% | 0.9056 | 49.98 |
| ResNet-18 | Merged | B | 91.84% | 99.07% | 0.8944 | 33.07 |
| ResNet-34 | Merged | B | 91.81% | 99.07% | 0.8936 | 43.25 |
| ResNet-50 | Merged | B | 92.42% | 98.94% | 0.9013 | 50.55 |

The [CPU benchmark](benchmarks/cpu.json) used eight threads. Each configuration ran three passes over the same 100 validation images from protocol A. Timing the full pipeline and the classifier separately produced 7,200 measurements. The table gives mean full-image latency.

![Figure 4 · Accuracy and CPU latency under both split protocols](media/fig4_ab_protocol_and_latency_pareto_en.png)

On protocol B with merged labels, ResNet-50 classified 18 more images correctly than ResNet-18. That gain of 0.58 percentage points cost 17.47 ms per image. ResNet-34 got one fewer image right than ResNet-18.

### Error breakdown and hardware limits

With merged labels on protocol B, ResNet-18 classified 3,724 of 3,759 annotated hands correctly (99.07%). The full pipeline returned the correct command for 2,849 of 3,102 images (91.84%).

Of the 253 incorrect decisions, 137 came from images with no detected hand. For the remaining 116 images with detections, comparing predicted and annotated boxes and classifying both crops helps isolate localization and classification errors.

![Figure 5 · Image errors by detection outcome and the watchdog braking timeline](media/fig5_error_decomposition_and_watchdog_dynamics_en.png)

In the [missed fist example](examples/3.jpg), the detector returned no fist box, so the arbiter received no stop vote. A physical robot needs a hardware emergency stop independent of the camera, inference process and ROS connection.

## Installation, streaming and Gazebo integration

### Set up the model and predict one image

Run these commands in Bash from the repository root with Python 3.12. Save `gesture-drive-resnet18-merged-b.zip` from the [release](https://github.com/zzy2670/GestureDrive/releases/tag/v1.0.0) in that directory.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/verify_download.py
~~~

The script checks the archive against the [SHA-256 digest](benchmarks/SHA256SUMS.txt). After it prints `OK`, extract the weights and set the configuration path.

~~~bash
python -m zipfile -e gesture-drive-resnet18-merged-b.zip checkpoints
CFG="$PWD/checkpoints/ResNet18/config.json"
python scripts/predict.py examples/two_up.jpg --config "$CFG"
python scripts/predict.py examples/2.jpg --config "$CFG" --details
~~~

The first prediction prints `1`. The second lists boxes, probabilities and votes for an open palm. Read `prediction` for the model index and `wire` for the controller ID.

### Camera, video and image directories

Install OpenCV for capture, video decoding and preview. Each invocation below selects one input. Press Q in the preview window to quit.

~~~bash
python -m pip install opencv-python
python scripts/live_control.py --config "$CFG" --camera 0 --show
python scripts/live_control.py --config "$CFG" --video input.mp4 --jsonl video.jsonl
python scripts/live_control.py --config "$CFG" --images examples --interval 0.4 --jsonl images.jsonl
~~~

Replace `input.mp4` with a camera recording. In directory mode, `--interval` sets the minimum time between frame starts in seconds.

The [streaming script](scripts/live_control.py) prints one JSON object per line. The optional `--jsonl` file receives a copy in append mode. The stream ends with a stop command.

| Field | Meaning |
|---|---|
| `timestamp` | Unix time in seconds |
| `command` | Controller ID after arbitration, 0–5 |
| `confidence` | Command confidence |
| `accepted` | Whether the vision process accepted the command |

### Run the landmark comparison

Install `mediapipe` separately and save a MediaPipe Hand Landmarker model as `hand_landmarker.task`. The default rules use 21 landmarks per hand. The module also accepts a fitted multilayer perceptron.

~~~bash
python -m pip install mediapipe
PYTHONPATH=src python - <<'PY'
from gesture_control.mediapipe_baseline import MediaPipeRecognizer
with MediaPipeRecognizer("hand_landmarker.task") as model:
    print(model.predict_path("examples/peace.jpg")["command_id"])
PY
~~~

### Start ROS 1 and Gazebo

On a host with ROS Noetic, Gazebo Classic, `gazebo_ros` and `gazebo_plugins`, open a fresh terminal to build the [ROS package](ros_bridge/README.md).

~~~bash
source /opt/ros/noetic/setup.bash
mkdir -p ~/gesture_ws/src
cp -R ros_bridge/gesture_drive_control ~/gesture_ws/src/
cd ~/gesture_ws
catkin_make
source devel/setup.bash
roslaunch gesture_drive_control workshop.launch
~~~

The [launch file](ros_bridge/gesture_drive_control/launch/workshop.launch) loads `workshop.world` and the differential-drive robot. The Gazebo plugin consumes velocity commands and publishes odometry on `/gesture_drive_control/odom`.

In a second terminal at the repository root, use the virtual environment for vision and the system Python for ROS nodes.

~~~bash
source ~/gesture_ws/devel/setup.bash
CFG="$PWD/checkpoints/ResNet18/config.json"
.venv/bin/python scripts/live_control.py --config "$CFG" --camera 0 \
  | rosrun gesture_drive_control prediction_bridge.py
~~~

### Batch inference and replay

After closing the camera stream, send a batch in a fixed order. Each line names an image relative to the manifest.

~~~bash
printf '%s\n' examples/peace.jpg examples/2.jpg examples/empty.png > frames.txt
rosrun gesture_drive_control run_images.py --config "$CFG" \
  --python "$PWD/.venv/bin/python" --live-script "$PWD/scripts/live_control.py" \
  --manifest frames.txt --output batch.jsonl \
  | rosrun gesture_drive_control prediction_bridge.py
~~~

The bridge assigns a fresh timestamp to each replayed record. Run the integration check separately to test displacement, yaw direction, invalid messages and timeout braking.

~~~bash
rosrun gesture_drive_control prediction_bridge.py --input batch.jsonl --replay --interval 0.4
rosrun gesture_drive_control check_integration.py
~~~

The controller logs commands, velocities and stop reasons to `~/.ros/gesture_drive_control_commands.csv`. To launch a headless simulation using the model settings, close the running simulation first.

~~~bash
rosrun gesture_drive_control launch_sim.py --config "$CFG" --gui false
~~~

## Reproducing the 12 configurations

The [configuration tree](configs/variants/) is keyed by label scheme, protocol and depth. Each `config.json` specifies the classifier architecture, preprocessing, thresholds and [weight digests](benchmarks/checkpoints.json).

~~~text
configs/variants/
├── merged/
│   ├── A/{resnet18,resnet34,resnet50}/config.json
│   └── B/{resnet18,resnet34,resnet50}/config.json
└── unmerged/
    ├── A/{resnet18,resnet34,resnet50}/config.json
    └── B/{resnet18,resnet34,resnet50}/config.json
~~~

The release contains the merged protocol B ResNet-18 and its detector. For another configuration, place the matching `weights/classifier.pt` and `weights/detector.pt` relative to that configuration file.

Follow the [data layout](configs/README.md) to prepare HaGRID images, annotations, split manifests, pretrained backbones and both detectors. Set `VISION` to the data root and `RUNS` to a separate output directory.

The Bash loop checks inputs on the CPU before training and evaluating each variant. Training defaults to CUDA.

~~~bash
set -e
: "${VISION:?Set VISION}" "${RUNS:?Set RUNS}"
for labels in unmerged merged; do
  flags=()
  if [[ "$labels" == merged ]]; then flags+=(--merged); fi
  for split in A B; do
    for arch in resnet18 resnet34 resnet50; do
      run="$RUNS/$labels/$split/$arch"
      stage() {
        python scripts/train.py --vision "$VISION" --out "$run" \
          --protocol "$split" --arch "$arch" "${flags[@]}" "$@"
      }
      stage smoke --device cpu
      stage prepare
      stage features --batch-size 128
      stage search --epochs 18 --batch-size 512 --trials 24
      stage finetune --epochs 18 --batch-size 128 --lr 0.0001 --patience 4
      stage reuse-detector
      stage calibrate --batch-size 32
      stage evaluate --batch-size 32
    done
  done
done
~~~

Preparation checks the split against the [manifest digests](configs/manifests.json). Calibration selects thresholds on validation data. Evaluation saves crop classification, detection and full-image results separately.

## Repository layout and offline checks

~~~text
GestureDrive/
├── README.md
├── README.en.md
├── LICENSE
├── requirements.txt
├── benchmarks/
│   ├── variants.csv, cpu.json, checkpoints.json, SHA256SUMS.txt
│   └── semantic_merge.json, subject_split_audit.json, replay.json, extract.py
├── configs/
│   ├── README.md, manifests.json, frozen_heads.json
│   └── variants/
├── docs/
│   ├── index.html, en.html, style.css, app.js
│   └── media/
├── examples/
├── media/
├── ros_bridge/
│   ├── README.md
│   └── gesture_drive_control/
│       ├── CMakeLists.txt, package.xml
│       ├── launch/workshop.launch
│       ├── models/robot.sdf
│       ├── worlds/workshop.world
│       └── scripts/
│           ├── prediction_bridge.py, controller.py
│           └── launch_sim.py, run_images.py, check_integration.py
├── scripts/
│   ├── assets/
│   ├── predict.py, live_control.py, train.py, visualize.py
│   ├── build_publication_figures.py, render.py, replay.py
│   └── verify_download.py, verify_metrics_and_arbitration.py, verify_repo.py
├── src/gesture_control/
│   ├── __init__.py, arbitration.py, inference.py, training.py
│   └── stream.py, command_adapter.py, mediapipe_baseline.py, visualization.py
└── tests/
    ├── test_arbitration_and_metrics.py, test_publication.py
    └── test_stream.py, test_mediapipe_baseline.py
~~~

Use a full Git checkout with the dependencies above and FFmpeg’s `ffprobe` on PATH. Offline verification checks the tests, benchmark data, configurations, media copies, local links and commit history.

~~~bash
python scripts/verify_repo.py
git fsck --full
~~~

Regenerating the six bilingual figures and animations requires Microsoft YaHei, DejaVu Sans, Arial and FFmpeg with libx264. These commands update both `media/` and `docs/media/`.

~~~bash
python scripts/build_publication_figures.py
python scripts/render.py
~~~

The code uses the [MIT license](LICENSE). HaGRID example images and TorchVision pretrained weights retain their respective upstream terms.
