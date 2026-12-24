# GestureDrive 面向差速移动机器人的两阶段手势识别与多手冲突仲裁

[English](README.en.md) · [交互演示](https://zzy2670.github.io/GestureDrive/) · [推理视频](media/demo.mp4) · [预训练权重 v1.0.0](https://github.com/zzy2670/GestureDrive/releases/tag/v1.0.0)

GestureDrive 从单目 RGB 相机、视频或图像序列读取画面。SSDLite320 定位手部，ResNet 逐手分类，仲裁器将同一帧的手势合成一条指令。ROS 1 控制器按指令设置差速底盘的线速度和角速度。

在 HaGRID 受试者隔离测试中，合并标签版 ResNet-18 的整图指令准确率为 **91.84%**。使用 8 个 CPU 线程时，平均每张图像耗时 **33.07 ms**。

<a href="media/demo.mp4"><img width="100%" src="media/hero_gesture_control_zh.gif" alt="从手部检测到差速控制的推理回放"></a>

[回放数据](benchmarks/replay.json)记录每只手的检测框、类别概率和投票。单手样本经过人脸模糊处理。双手拼接测试样本由两幅手部裁剪图组成，模型对拼接后的整图重新推理。动画中的轨迹由指令速度积分得到。

## 两阶段手部检测与分类架构

![图 1 · 单目相机、手部检测器、分类器与差速底盘的连接关系](media/fig1_cascade_vision_control_architecture_zh.png)

### 检测框与分类输入

SSDLite320-MobileNetV3 在 320 × 320 像素的输入上预测手部位置。发布模型保留检测置信度达到 0.30 的框。

以每个框的中心为裁剪中心，取长边的 1.2 倍作为正方形边长。外扩区域保留指尖和手腕附近的图像，随后将裁剪图缩放至 224 × 224 像素。

[推理模块](src/gesture_control/inference.py)对 RGB 通道归一化后计算六类概率。发布模型的分类阈值也是 0.30。检测分数决定裁剪哪些区域，分类分数决定哪些手参与投票。

### 分类头训练与残差层微调

ResNet-18、ResNet-34 和 ResNet-50 共用相同的裁剪流程。训练分两步进行。

1. 冻结骨干网络，缓存训练集和验证集的特征，在这些特征上训练六分类头。
2. 解冻 `layer4`，联合更新最后一个残差阶段和分类头。其余骨干参数保持固定。

原始标签实验用 Optuna TPE 搜索分类头的超参数，以验证集宏平均 F1 排序。合并标签实验沿用相同协议和网络深度下的[最优超参数](configs/frozen_heads.json)，重新训练分类头。

### 可选的 MediaPipe 关键点基线

[几何规则分类器](src/gesture_control/mediapipe_baseline.py)根据手部关键点之间的相对位置判断手指伸展状态。对照实验可以保留相同的控制器编号和仲裁规则，比较几何判据与图像分类结果。

## 手势标签与速度映射

原始标签将 `peace`、`peace_inverted` 两种 V 形手势归为前进，双指并拢归入其他类。

[合并标签](benchmarks/semantic_merge.json)将 `two_up` 和 `two_up_inverted` 也归入前进。手腕翻转或两指间距变化时，这四种姿态对应同一目标指令 ID 1。

| 手势（合并标签） | 模型索引 | 控制器 ID | 动作 | 线速度 (m/s) | 角速度 (rad/s) |
|---|---:|---:|---|---:|---:|
| 其他 | 0 | 0 | 弃权 | 0 | 0 |
| V 形或双指并拢 | 1 | 1 | 前进 | +0.20 | 0 |
| 张掌 | 2 | 2 | 后退 | −0.20 | 0 |
| 拇指向上 | 4 | 3 | 左转 | 0 | +0.80 |
| 拇指向下 | 5 | 4 | 右转 | 0 | −0.80 |
| 握拳 | 3 | 5 | 急停 | 0 | 0 |

[编号转换](src/gesture_control/arbitration.py)发生在分类和控制之间。握拳在模型中是第 3 号类别，发往 ROS 的编号是 5。表中速度对应整帧的最终指令，单只手弃权时其余手仍可决定运动方向。

### 卷积核与分类响应

![图 2 · Conv1 卷积核、各层权重与手部裁剪图的 Grad-CAM 对照](media/fig2_feature_filters_and_gradcam_zh.png)

Conv1 的 64 组 7 × 7 卷积核呈现不同方向的边缘和颜色组合。右侧将同一裁剪图与 `layer4` 的 Grad-CAM 热图配对，可对照指间空隙、掌缘和拇指附近的响应分布。

![图 6 · 单手识别、双指姿态、双手冲突与 Gazebo 差速底盘运动示意](media/fig6_example_gallery_and_ros_gazebo_zh.png)

图 6 中，四张双指样本的前进置信度依次为 0.847、0.882、0.919 和 0.931。右下图按 20 Hz 对速度指令积分，将计算轨迹绘在 `workshop.world` 的平面布局上。

## 多手冲突仲裁与 ROS 看门狗控制

![张掌后退、握拳急停与方向冲突归零](media/arbitration_override_loop_zh.gif)

每帧独立仲裁。程序先移除 ID 0，再按下表顺序判断剩余投票。

| 有效投票 | 示例 | 输出 |
|---|---|---|
| 包含握拳 | 2、5、3 | 5，立即停车 |
| 只有一个运动方向 | 1、1 | 1，前进 |
| 两个或更多方向 | 2、3 | 0，速度归零 |
| 没有有效投票 | 空帧或全部弃权 | 0，速度归零 |

![图 3 · 双手投票的 36 种组合与三种典型场景](media/fig3_safety_arbitration_matrix_and_cases_zh.png)

[穷举测试](scripts/verify_metrics_and_arbitration.py)覆盖长度 0 至 4 的全部 1,555 条投票序列，包括空序列、重复投票和不同排列顺序。

### 运动指令的有效期

[预测桥接节点](ros_bridge/gesture_drive_control/scripts/prediction_bridge.py)逐行读取 JSON，将消息发往 `/gesture_drive_control/command`。[控制器](ros_bridge/gesture_drive_control/scripts/controller.py)发布 `geometry_msgs/Twist`，默认话题为 `/gesture_drive_control/cmd_vel`。

1. 时间戳须递增。按主机时钟计算，消息最多可滞后 0.75 s 或超前 0.25 s。
2. 运动指令须满足 `accepted=true` 且置信度 ≥ 0.80。急停、无有效指令或消息无效时，控制器立即将两项速度置零。
3. 看门狗按 20 Hz 检查上次有效运动指令的接收时间。若超过 0.60 s 未收到续发指令，下一次检查将速度置零。

![置信度门限、前进指令续发与超时制动时序](media/ros_watchdog_braking_zh.gif)

## 跨受试者评测与延迟分析

协议 A 随机划分图像。协议 B 按[受试者编号](benchmarks/subject_split_audit.json)划分，训练、验证、测试集分别包含 6,379、797、797 人，三者互不重叠。

| 协议 | 训练图像 | 验证图像 | 测试图像 | 测试手部标注框 |
|---|---:|---:|---:|---:|
| A | 25,468 | 3,185 | 3,180 | 3,917 |
| B | 25,274 | 3,457 | 3,102 | 3,759 |

整图准确率与宏平均 F1 按每张图像的最终指令计算。标注框准确率按真值框裁剪后的每只手计算。[逐项结果](benchmarks/variants.csv)还列出耗时中位数和第 95 百分位数。

| 网络 | 标签 | 协议 | 整图准确率 | 标注框准确率 | 宏平均 F1 | CPU (ms/图) |
|---|---|---|---:|---:|---:|---:|
| ResNet-18 | 原始 | A | 93.62% | 99.34% | 0.9045 | 32.69 |
| ResNet-34 | 原始 | A | 93.14% | 99.18% | 0.8976 | 43.39 |
| ResNet-50 | 原始 | A | 94.34% | 99.44% | 0.9137 | 50.65 |
| ResNet-18 | 原始 | B | 93.07% | 99.15% | 0.8982 | 32.89 |
| ResNet-34 | 原始 | B | 92.68% | 99.12% | 0.8940 | 43.30 |
| ResNet-50 | 原始 | B | 93.33% | 99.02% | 0.9037 | 49.62 |
| ResNet-18 | 合并 | A | 91.95% | 99.06% | 0.8952 | 32.90 |
| ResNet-34 | 合并 | A | 92.17% | 98.90% | 0.8971 | 43.88 |
| ResNet-50 | 合并 | A | 92.89% | 99.36% | 0.9056 | 49.98 |
| ResNet-18 | 合并 | B | 91.84% | 99.07% | 0.8944 | 33.07 |
| ResNet-34 | 合并 | B | 91.81% | 99.07% | 0.8936 | 43.25 |
| ResNet-50 | 合并 | B | 92.42% | 98.94% | 0.9013 | 50.55 |

[CPU 测试](benchmarks/cpu.json)固定使用 8 个线程。每种配置在协议 A 验证集的同一批 100 张图像上重复三次，分别记录整图推理和分类器耗时，共 7,200 次计时。表中列出整图均值。

![图 4 · 两种划分协议下的准确率与 CPU 耗时](media/fig4_ab_protocol_and_latency_pareto_zh.png)

协议 B 合并标签实验中，ResNet-50 比 ResNet-18 多判对 18 张图像，整图准确率高 0.58 个百分点，平均每张多用 17.47 ms。ResNet-34 比 ResNet-18 少判对 1 张。

### 误差分解与实机边界条件

协议 B 合并标签版 ResNet-18 对 3,759 只手中的 3,724 只分类正确（99.07%）。从整图推理时，3,102 张图像中有 2,849 张指令正确（91.84%）。

253 张错误图像中，137 张在第一阶段没有检出手部框。其余 116 张有检测框，排查时可将预测框与标注框对齐，再比较两种裁剪下的分类结果，定位框偏移或分类错误。

![图 5 · 整图错误按检测结果分解及看门狗制动时序](media/fig5_error_decomposition_and_watchdog_dynamics_zh.png)

[握拳漏检样本](examples/3.jpg)中，检测器没有给出握拳框，仲裁器因而收不到急停票。实机应配备独立于相机、识别程序和 ROS 通信的硬件急停装置。

## 安装、实时推理与 Gazebo 联调

### 安装与单张图像推理

以下命令从仓库根目录运行，使用 Python 3.12 和 Bash。将[发布包](https://github.com/zzy2670/GestureDrive/releases/tag/v1.0.0)中的 `gesture-drive-resnet18-merged-b.zip` 下载到根目录。

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/verify_download.py
~~~

脚本按 [SHA-256 清单](benchmarks/SHA256SUMS.txt)校验压缩包。看到 `OK` 后解压并设置配置路径。

~~~bash
python -m zipfile -e gesture-drive-resnet18-merged-b.zip checkpoints
CFG="$PWD/checkpoints/ResNet18/config.json"
python scripts/predict.py examples/two_up.jpg --config "$CFG"
python scripts/predict.py examples/2.jpg --config "$CFG" --details
~~~

第一张图像输出 `1`。第二条推理命令列出张掌样本的检测框、分类概率和投票。`prediction` 是模型索引，`wire` 是控制器编号。

### 摄像头、视频与图像目录

摄像头、视频解码和预览窗口需要 OpenCV。下面三条推理命令分别选择一种输入。预览时按 Q 结束。

~~~bash
python -m pip install opencv-python
python scripts/live_control.py --config "$CFG" --camera 0 --show
python scripts/live_control.py --config "$CFG" --video input.mp4 --jsonl video.jsonl
python scripts/live_control.py --config "$CFG" --images examples --interval 0.4 --jsonl images.jsonl
~~~

把 `input.mp4` 换成相机录制的原始视频。图像目录模式用 `--interval` 设置最小帧间隔，单位为秒。

[实时推理脚本](scripts/live_control.py)逐行向标准输出写入 JSON。`--jsonl` 同时将记录追加到文件。结束时程序发送停车指令。

| 字段 | 含义 |
|---|---|
| `timestamp` | Unix 时间戳，单位为秒 |
| `command` | 仲裁后的控制器编号 0–5 |
| `confidence` | 指令置信度 |
| `accepted` | 视觉端是否接受该指令 |

### 关键点对照实验

另行安装 `mediapipe`，将 MediaPipe Hand Landmarker 模型保存为 `hand_landmarker.task`。默认规则使用每只手的 21 个关键点。模块也支持传入已训练的多层感知机。

~~~bash
python -m pip install mediapipe
PYTHONPATH=src python - <<'PY'
from gesture_control.mediapipe_baseline import MediaPipeRecognizer
with MediaPipeRecognizer("hand_landmarker.task") as model:
    print(model.predict_path("examples/peace.jpg")["command_id"])
PY
~~~

### 启动 ROS 1 和 Gazebo

在装有 ROS Noetic、Gazebo Classic、`gazebo_ros` 和 `gazebo_plugins` 的主机上，打开新终端构建 [ROS 包](ros_bridge/README.md)。

~~~bash
source /opt/ros/noetic/setup.bash
mkdir -p ~/gesture_ws/src
cp -R ros_bridge/gesture_drive_control ~/gesture_ws/src/
cd ~/gesture_ws
catkin_make
source devel/setup.bash
roslaunch gesture_drive_control workshop.launch
~~~

[启动文件](ros_bridge/gesture_drive_control/launch/workshop.launch)加载 `workshop.world` 和差速底盘模型。Gazebo 插件接收速度指令，通过 `/gesture_drive_control/odom` 发布里程计数据。

在第二个终端回到仓库根目录，使用虚拟环境中的 Python 运行视觉模型，ROS 节点使用系统 Python。

~~~bash
source ~/gesture_ws/devel/setup.bash
CFG="$PWD/checkpoints/ResNet18/config.json"
.venv/bin/python scripts/live_control.py --config "$CFG" --camera 0 \
  | rosrun gesture_drive_control prediction_bridge.py
~~~

### 按清单测试与回放

结束摄像头进程后，可按清单顺序发送图像。每行写一个相对于清单文件的路径。

~~~bash
printf '%s\n' examples/peace.jpg examples/2.jpg examples/empty.png > frames.txt
rosrun gesture_drive_control run_images.py --config "$CFG" \
  --python "$PWD/.venv/bin/python" --live-script "$PWD/scripts/live_control.py" \
  --manifest frames.txt --output batch.jsonl \
  | rosrun gesture_drive_control prediction_bridge.py
~~~

回放时桥接节点为每条历史记录赋予新的时间戳。联调测试单独运行，检查里程计位移、转角方向、无效消息和超时停车。

~~~bash
rosrun gesture_drive_control prediction_bridge.py --input batch.jsonl --replay --interval 0.4
rosrun gesture_drive_control check_integration.py
~~~

控制器将指令、速度及停车原因写入 `~/.ros/gesture_drive_control_commands.csv`。若要按模型配置启动无界面仿真，先关闭现有仿真，再运行下列命令。

~~~bash
rosrun gesture_drive_control launch_sim.py --config "$CFG" --gui false
~~~

## 12 组配置与训练复现

[配置目录](configs/variants/)按标签、协议和网络深度组织。每份 `config.json` 指定分类器结构、预处理参数、阈值和[权重摘要](benchmarks/checkpoints.json)。

~~~text
configs/variants/
├── merged/
│   ├── A/{resnet18,resnet34,resnet50}/config.json
│   └── B/{resnet18,resnet34,resnet50}/config.json
└── unmerged/
    ├── A/{resnet18,resnet34,resnet50}/config.json
    └── B/{resnet18,resnet34,resnet50}/config.json
~~~

发布包提供合并标签、协议 B 的 ResNet-18 和配套检测器。使用其他配置时，将相应权重放在配置文件同级的 `weights/classifier.pt` 和 `weights/detector.pt`。

训练前按[数据目录说明](configs/README.md)准备 HaGRID 图像、标注、划分清单、预训练骨干和两套检测器。设置 `VISION` 指向数据根目录，`RUNS` 指向独立输出目录。

以下 Bash 脚本先在 CPU 上检查输入，再按配置分别训练和评测。训练阶段默认使用 CUDA。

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

数据准备阶段按[清单摘要](configs/manifests.json)核对划分。校准阶段在验证集选择阈值，评测阶段分别保存标注框分类、手部检测和整图结果。

## 工程目录与离线校验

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

在完整的 Git 仓库中安装上述依赖，并将 FFmpeg 的 `ffprobe` 加入 PATH。离线检查覆盖单元测试、评测数据、配置、媒体副本、本地链接和提交历史。

~~~bash
python scripts/verify_repo.py
git fsck --full
~~~

重绘六幅双语图与回放动画需要微软雅黑、DejaVu Sans、Arial 及支持 libx264 的 FFmpeg。以下命令同时更新 `media/` 和 `docs/media/`。

~~~bash
python scripts/build_publication_figures.py
python scripts/render.py
~~~

代码采用 [MIT 许可](LICENSE)。HaGRID 样例图像与 TorchVision 预训练权重沿用各自的上游许可。
