# MotionRecall

**基于多模态大模型的鲁棒多目标跟踪与感知数据闭环系统**

两名穿着相似的舞者交叉后，检测器可能依然能框出两个人，跟踪器却把他们的 ID 对调了。MotionRecall 研究如何利用行人之前的位置、运动方向和可靠的外观特征，把遮挡后重新出现的检测框接回原轨迹。

项目从可复现的行人跟踪基线起步，后续将把跟踪失效的片段送入离线分析流程。例如，可以检索“相似着装的舞者交叉后互换 ID”，定位到原视频的具体帧，再用同一片段比较算法修改前后的轨迹。这些经过复核的片段将组成回归样本集。

**当前已接入 CLIP-ReID。** DanceTrack 跟踪实验可切换 ByteTrack、BoT-SORT 或带外观关联的 BoT-SORT。三种方法可以逐帧回放同一份 YOLO 检测结果，并分别输出轨迹、身份指标和关联耗时。

## 系统架构

实线表示当前可运行的数据流，虚线表示计划接入的模块。

```mermaid
flowchart TD
    Frames["DanceTrack 序列帧"] --> Det["YOLO 行人检测"]
    Det --> Base["ByteTrack / BoT-SORT"]
    Base --> Tracks["逐序列 MOT 轨迹文件"]
    Tracks --> Eval["TrackEval 评测"]
    GT["身份与边框标注"] --> Eval

    Det --> ReID["行人裁剪与 CLIP-ReID 外观编码"]
    ReID --> Fixed["BoT-SORT 固定权重外观关联"]
    Fixed --> Tracks
    Fixed -.-> Assoc["遮挡感知关联与时序记忆库"]
    Assoc -.-> Tracks

    Tracks -.-> Events["定位困难片段"]
    GT -.-> Events
    Events -.-> Search["Qwen-VL 描述与 CLIP / FAISS 检索"]
    Search -.-> Cases["人工复核与回归样本集"]
    Cases -.-> Eval
```

**逐帧跟踪。** 当前按数字帧号读取图像，同一序列内延续跟踪状态，切换序列时重新初始化。两种基线共用 YOLO 权重、行人类别和检测置信度阈值。BoT-SORT 使用当前依赖版本自带的配置，默认关闭 ReID，便于后续单独测量引入外观特征的收益。

**固定权重外观关联。** `botsort-clipreid` 按检测框裁剪行人，用在 Market-1501 上训练的 CLIP-ReID ViT-B/16 批量编码。输入为 256×128（高×宽）的 RGB 图像，拼接最终的 CLS 特征与投影后得到 1,280 维向量，再做 L2 归一化。轨迹采用 BoT-SORT 原有的指数平滑外观特征。

在高置信度匹配及未确认轨迹匹配中，当预测框与检测框的 IoU 不低于 0.5 且双方具有有效特征时，关联代价为 `(1 − w) × 几何代价 + w × (1 − 余弦相似度) / 2`。几何代价沿用 BoT-SORT 的 IoU 与检测置信度融合结果，默认 `w = 0.5`。其余候选沿用几何代价，低置信度的第二轮匹配沿用 IoU。

**遮挡后的身份恢复。** 计划在候选匹配阶段先用运动预测限定搜索范围，再结合检测框重叠程度、检测置信度和裁剪质量调整运动与外观的权重。每条轨迹只保留有限个高质量历史特征，避免遮挡时把另一个人的外观写入记忆库。目标重新出现时，可与遮挡前的多个观测进行匹配。

**离线分析与回归。** 计划用轨迹与真值的逐帧对应关系定位身份切换，在事件前后截取短片段。Qwen-VL 根据关键帧给出场景描述和待复核的失效原因，CLIP 将关键帧与文本查询编码到同一向量空间，FAISS 按相似度召回片段。每条记录保留序列名、帧范围和相关轨迹 ID，使检索结果能回到原视频，也能用于下一版算法的回归评测。

## 技术栈

| 技术 | 在项目中的用途 | 接入进度 |
| --- | --- | --- |
| Python 3.11、PyTorch、CUDA | Python 组织数据与实验流程，PyTorch 执行模型推理。默认使用 CPU，支持指定 CUDA 设备 | 基线已接入，GPU 可选 |
| Ultralytics YOLO11n | 逐帧输出行人框和置信度，默认权重为 `yolo11n.pt` | 已接入 |
| ByteTrack、BoT-SORT、lap | 用两种关联策略生成轨迹，lap 用于求解候选轨迹与检测框的线性分配 | 已接入 |
| TrackEval | 对齐预测轨迹与真值，计算 HOTA、CLEAR 和 Identity 系列指标 | 已接入 |
| CLIP-ReID、OpenCLIP | 使用 OpenCLIP 的 ViT-B/16 加载论文作者的行人权重，提取身份特征并计算匹配代价 | 已接入 |
| Qwen-VL | 描述困难片段中可观察到的遮挡、交叉和外观干扰，辅助人工分析 | 第 4 周计划 |
| CLIP、FAISS | 为场景关键帧建立向量索引，支持文本查询和相似片段检索 | 第 4 周计划 |

当前基线的依赖版本见 [requirements.txt](requirements.txt)。

## 快速开始

在 Python 3.11 虚拟环境中，从仓库根目录运行以下命令。先将 DanceTrack 验证集解压到下方目录。`track` 读取图像，`eval` 还需要每个序列的 `gt/gt.txt`。数据来源见 [DanceTrack 官方仓库](https://github.com/DanceTrack/DanceTrack)。

```text
data/DanceTrack/val/
└── <序列名>/
    ├── img1/          # 数字文件名，从第 1 帧开始连续编号
    ├── gt/gt.txt      # 身份与边框标注
    └── seqinfo.ini    # 可选，存在时检查标注的序列长度
```

```shell
python -m pip install -r requirements.txt
python -m motionrecall inspect data/DanceTrack/val

python -m motionrecall track data/DanceTrack/val --tracker bytetrack
python -m motionrecall eval data/DanceTrack/val --tracker bytetrack

python -m motionrecall track data/DanceTrack/val --tracker botsort
python -m motionrecall eval data/DanceTrack/val --tracker botsort
```

默认跟踪 COCO 行人类别，检测置信度阈值为 `0.1`。首次推理会在缺少权重时下载 YOLO11n。使用本地权重可为 `track` 添加 `--weights <权重路径>`，使用首张 CUDA 显卡可添加 `--device 0`。不同实验可通过 `--output` 指定不同的结果目录，同一实验的 `track` 和 `eval` 需使用相同目录。

| 默认输出 | 内容 |
| --- | --- |
| `runs/val/<tracker>/data/<序列名>.txt` | 每行对应一帧中的一个已分配 ID 的目标，依次写入帧号、轨迹 ID、左上角坐标、宽、高、置信度和三个占位值 |
| `runs/val/<tracker>/pedestrian_summary.txt` | 行人类别的汇总指标。HOTA 衡量检测与关联的综合表现，IDF1 衡量身份保持质量，IDSW 统计身份切换次数 |
| `runs/val/<tracker>/pedestrian_detailed.csv` | 逐序列的详细指标，可用于查找身份切换集中的序列 |
| `runs/val/<tracker>/timing.csv` | 逐序列帧数和跟踪器更新时间（秒），包含相机运动补偿和启用的外观编码 |

### 复现共享检测的三组对照

将作者发布的 Market-1501 **ViT-CLIP-ReID**（步长 16）权重保存为 `data/clipreid_market1501.pth`。加载器按原模型的视觉层名称和形状校验权重。以下命令使用首张 CUDA 显卡，CPU 环境可将 `--device 0` 改为 `--device cpu`。[作者权重](https://drive.google.com/file/d/1GnyAVeNOg3Yug1KBBWMKKbT2x43O5Ch7/view) · [官方配置](https://github.com/Syliz517/CLIP-ReID/blob/master/configs/person/vit_clipreid.yml)

```shell
python -m pip install -r requirements-reid.txt
python -m motionrecall detect data/DanceTrack/val --device 0 --batch-size 8 --output runs/week2/detections

python -m motionrecall track data/DanceTrack/val --tracker bytetrack --detections runs/week2/detections --output runs/week2
python -m motionrecall track data/DanceTrack/val --tracker botsort --detections runs/week2/detections --output runs/week2
python -m motionrecall track data/DanceTrack/val --tracker botsort-clipreid --reid-weights data/clipreid_market1501.pth --device 0 --detections runs/week2/detections --output runs/week2

python -m motionrecall eval data/DanceTrack/val --tracker bytetrack --output runs/week2
python -m motionrecall eval data/DanceTrack/val --tracker botsort --output runs/week2
python -m motionrecall eval data/DanceTrack/val --tracker botsort-clipreid --output runs/week2
```

`detect` 将每个序列的边框、置信度、类别与帧偏移写入 `runs/week2/detections/val/<序列名>.npz`。更换图像或检测器权重后需重新生成缓存。单独跟踪时可省略 `--detections` 在线运行 YOLO。`--reid-batch-size` 控制每批行人裁剪数（默认 16），`--appearance-weight` 控制固定外观权重（0 到 1）。

## 代码结构

| 模块 | 入口与职责 |
| --- | --- |
| [motionrecall/\_\_main\_\_.py](motionrecall/__main__.py) | 提供 `inspect`、`detect`、`track` 和 `eval` 命令 |
| [motionrecall/dataset.py](motionrecall/dataset.py) | 枚举序列，检查帧号连续性，并在有 `seqinfo.ini` 时核对帧数 |
| [motionrecall/baseline.py](motionrecall/baseline.py) | 调用检测器与跟踪器，将结果写为 MOTChallenge 十列格式 |
| [motionrecall/detections.py](motionrecall/detections.py) | 批量检测，按原始帧顺序缓存与回放检测框 |
| [motionrecall/reid.py](motionrecall/reid.py) | 加载行人权重，裁剪检测框并提取归一化描述子 |
| [motionrecall/association.py](motionrecall/association.py) | 创建三种跟踪器，在 BoT-SORT 候选匹配中融合外观代价 |
| [motionrecall/evaluation.py](motionrecall/evaluation.py) | 配置 DanceTrack 的真值与预测路径，调用 TrackEval 生成报告 |

## 六周实施计划

### 第 1 周 · 建立可复现的基线（进行中）

- 在完整 DanceTrack 验证集上检查序列和帧数，固定检测器权重、类别和阈值，分别运行 ByteTrack 与 BoT-SORT。
- 交付两种基线的逐序列轨迹和指标表，记录运行命令、依赖版本与设备。从 IDSW 较多的序列中保留原始帧和轨迹，供后续逐例比较。

### 第 2 周 · 接入 CLIP-ReID

- 按检测框裁剪行人，批量提取并归一化外观向量，在 BoT-SORT 的候选匹配中引入余弦距离，先采用固定的运动与外观权重。
- 在相同检测结果上对比关闭和启用 CLIP-ReID 时的 IDF1、IDSW 及每帧耗时。检查交叉或遮挡前后的匹配，记录外观特征帮助恢复身份和导致误匹配的案例。

### 第 3 周 · 实现遮挡感知关联和时序记忆库

- 用检测框重叠程度估计可见性，结合置信度、裁剪质量和历史特征一致性动态计算关联权重。为每条轨迹设计记忆容量、特征写入和淘汰规则。
- 为动态权重和记忆库分别提供实验开关。回放同一组遮挡片段，检查目标重新出现后的第一次匹配是否找回原 ID，并排查遮挡期间写入的错误外观特征。

### 第 4 周 · 挖掘与检索困难片段

- 从有标注的序列提取身份切换事件，对无标注序列用轨迹中断、目标交叉等信号筛选疑似片段。用 Qwen-VL 为候选片段生成描述与原因标签，记录复核结果。
- 建立 CLIP 关键帧特征的 FAISS 索引。以“多人交叉且遮挡严重”等查询评估前 5 条结果的相关性，并验证能否定位到原序列和起止帧。

### 第 5 周 · 消融实验、跨数据集验证与速度优化

- 在外观基线上分别启用动态权重、记忆库及两者组合。固定检测设置，分别统计整体及遮挡、相似外观、快速运动等场景的表现。HOTA 和 IDF1 报告相对基线的百分点差，IDSW 报告次数，并在基线次数大于零时计算变化百分比。
- 适配 MOT17 的标注与评测预处理，在有标注的留出序列上验证，公布序列清单和检测来源。分段计时检测、外观编码和关联，优化耗时最高的环节，并在相同设备和输入尺寸下复测吞吐量。

### 第 6 周 · 可视化与项目交付

- 实现轨迹叠加回放与困难片段检索界面，支持跳到事件帧，并排查看基线和改进方法在同一时刻分配的 ID。
- 发布可复现实验配置、消融表和实验报告，附代表性成功与失败案例。演示视频从一次身份切换开始，展示如何检索同类片段、修改关联策略，并重跑回归样本验证效果。
