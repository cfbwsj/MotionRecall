# MotionRecall

**基于多模态大模型的鲁棒多目标跟踪与感知数据闭环系统**

两名穿着相似的舞者交叉后，检测器可能依然能框出两个人，跟踪器却把他们的 ID 对调了。MotionRecall 研究如何利用行人之前的位置、运动方向和可靠的外观特征，把遮挡后重新出现的检测框接回原轨迹。

项目从可复现的行人跟踪基线起步，后续将把跟踪失效的片段送入离线分析流程。例如，可以检索“相似着装的舞者交叉后互换 ID”，定位到原视频的具体帧，再用同一片段比较算法修改前后的轨迹。这些经过复核的片段将组成回归样本集。

**开发进度 3/6。** 已完成 DanceTrack 基线、CLIP-ReID 接入及遮挡感知关联与时序记忆库。第 2 周完成了全验证集对比，第 3 周在指定片段上检查遮挡结束后的身份恢复。

## 第 3 周 · 遮挡结束后的首次匹配

四种配置回放相同的 374 帧，覆盖 `dancetrack0004` 的第 1–100、670–760 帧，以及 `dancetrack0043` 的第 1–183 帧。每个窗口独立建轨，四组共享逐帧检测框和 CLIP-ReID 特征。评测用真值框重叠作为遮挡的近似判据。当一个行人连续至少 3 帧有一半以上面积被另一个真值框覆盖，且前后都有低于该阈值的观测时，计为一次事件。三个窗口共得到 28 次事件。

用 IoU ≥ 0.5 的一对一匹配读取遮挡前最后一帧与结束后第一帧的预测 ID。两帧 ID 相同计为恢复，遮挡前缺匹配的事件单列。表中每行合计 28 次。[逐事件帧号、ID 与记忆写入记录](experiments/dancetrack-occlusions-week3.csv)

| 配置 | 恢复原 ID | 换成其他 ID | 结束后缺匹配 | 遮挡前缺匹配 |
| --- | ---: | ---: | ---: | ---: |
| 第 2 周固定权重 | 11 | 7 | 8 | 2 |
| 仅动态权重 | 15 | 2 | 9 | 2 |
| 仅时序记忆库 | 15 | 2 | 9 | 2 |
| 动态权重 + 时序记忆库 | 16 | 1 | 9 | 2 |

在 `dancetrack0004` 中，真值目标 3 从第 682 帧到第 698 帧，固定权重把轨迹 ID 从 2 换成了 3，两项改动同时启用时保持为 2。仍有未恢复的情况。以 `dancetrack0043` 的目标 4 为例，组合配置在第 139 帧匹配到 ID 4，重叠期间向该轨迹写入了 3 条更符合其他行人的特征，第 144 帧缺少匹配。

写入核查沿用遮挡前分配给该行人的轨迹 ID，逐次比较实际入库的检测框与当帧真值框。最高 IoU 至少为 0.5 且比次高值至少高 0.1 时才判定身份。仅记忆库组记录到 27 条同人、5 条异人写入，组合组为 27 条同人、3 条异人写入，两组各有 0 条身份无法判定。这里的恢复次数与写入次数只覆盖上述窗口，全验证集消融列在第 5 周计划中。

## 第 2 周 · DanceTrack 完整验证集

在官方验证集的 25 个序列、25,508 帧上运行 YOLO11n，将 261,777 个行人检测框缓存后分别交给三种跟踪器。检测置信度阈值为 0.1，CLIP-ReID 使用 Market-1501 权重和固定外观权重 0.5。下表采用 TrackEval 的全序列合并结果。[逐序列指标与耗时](experiments/dancetrack-val-week2.csv)

| 跟踪方法 | HOTA ↑ | IDF1 ↑ | IDSW ↓ | 跟踪器更新（毫秒/帧） |
| --- | ---: | ---: | ---: | ---: |
| ByteTrack | 27.80 | 27.64 | 4,564 | 5.31 |
| BoT-SORT | **30.38** | **28.72** | **4,189** | 82.50 |
| BoT-SORT + CLIP-ReID | 29.43 | 26.99 | 5,284 | 218.75 |

加入固定权重外观关联后，9 个序列的 IDF1 上升。全验证集 HOTA 下降 0.95 个百分点，IDF1 下降 1.73 个百分点，身份切换增加 1,095 次（26.14%）。以 `dancetrack0004` 为例，按真值身份核对了以下两处差异。

| 真值目标与帧号 | BoT-SORT 轨迹 ID | 加入 CLIP-ReID 后的轨迹 ID | 画面与匹配结果 |
| --- | --- | --- | --- |
| GT 3，第 720 → 730 帧 | 203 → 182 | 118 → 118 | 坐姿舞者与后方队员的框重叠，外观分支在两个观测点保持同一 ID |
| GT 1，第 17 → 18 帧 | 3 → 3 | 3 → 6 | 舞者俯身，前景有相似着装的队员，外观分支在相邻帧引入了一次切换 |

实验使用 RTX 3050 Ti Laptop GPU（4 GB）、PyTorch 2.0.0+cu118、Ultralytics 8.3.203 和 TrackEval 1.0.0。耗时按跟踪器更新总秒数除以总帧数计算，包含启用的光流补偿、行人裁剪和外观推理。图像读取、共享 YOLO 检测及结果写盘单独执行。部分序列生成检测缓存时与跟踪并行。全量实验结束后，在 `dancetrack0043` 的 183 帧上依次单独复测，三种方法按表中顺序分别耗时 4.30、84.25 和 207.81 毫秒/帧。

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
    ReID --> Assoc["可选动态权重与轨迹记忆库"]
    Assoc --> Tracks

    Tracks -.-> Events["定位困难片段"]
    GT -.-> Events
    Events -.-> Search["Qwen-VL 描述与 CLIP / FAISS 检索"]
    Search -.-> Cases["人工复核与回归样本集"]
    Cases -.-> Eval
```

**逐帧跟踪。** 当前按数字帧号读取图像，同一序列内延续跟踪状态，切换序列时重新初始化。两种基线共用 YOLO 权重、行人类别和检测置信度阈值。BoT-SORT 使用当前依赖版本自带的配置，默认关闭 ReID，便于后续单独测量引入外观特征的收益。

**固定权重外观关联。** `botsort-clipreid` 按检测框裁剪行人，用在 Market-1501 上训练的 CLIP-ReID ViT-B/16 批量编码。输入为 256×128（高×宽）的 RGB 图像，拼接最终的 CLS 特征与投影后得到 1,280 维向量，再做 L2 归一化。轨迹采用 BoT-SORT 原有的指数平滑外观特征。

在高置信度匹配及未确认轨迹匹配中，当预测框与检测框的 IoU 不低于 0.5 且双方具有有效特征时，关联代价为 `(1 − w) × 几何代价 + w × (1 − 余弦相似度) / 2`。几何代价沿用 BoT-SORT 的 IoU 与检测置信度融合结果，默认 `w = 0.5`。其余候选沿用几何代价，低置信度的第二轮匹配沿用 IoU。

**遮挡感知关联。** 在按置信度分组前，用其他检测框对当前框的最大覆盖面积比例估计遮挡程度。观测质量 `q` 为置信度、未被覆盖比例、裁剪保留面积比例和分辨率系数的乘积。裁剪宽度低于 32 像素或高度低于 64 像素时，分辨率系数按比例下降。启用 `--adaptive` 后，空间门限内每对候选的外观权重为 `w × q × max(0, 历史特征与当前特征的余弦相似度)`。低质量观测更多地依赖运动预测。单独启用动态权重时，历史特征取 BoT-SORT 的指数平滑向量。

**时序记忆库。** 启用 `--memory` 后，每条轨迹最多保存 8 个观测。写入要求有效外观向量、`q ≥ 0.5`，已有历史时还要求与历史代表向量的余弦相似度至少为 0.5。队满后淘汰最早一次合格观测，按各自质量加权求和并归一化得到新的代表向量。暂时失去目标时保留该轨迹的记忆，重新激活时沿用。没有合格历史时使用几何代价。容量与阈值是本次回放固定使用的工程参数。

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

### 复现第 3 周

`botsort-clipreid` 支持独立添加 `--adaptive` 和 `--memory`。两个开关均省略时使用第 2 周的固定权重。跟踪和评测使用同一组开关，各组合会写入各自的结果目录。以下命令依次复现上面的片段回放，以及在整个验证集上运行组合配置。

```shell
python -m experiments.replay_occlusions --device 0 --output runs/week3/occlusions.csv
python -m motionrecall track data/DanceTrack/val --tracker botsort-clipreid --adaptive --memory --reid-weights data/clipreid_market1501.pth --device 0 --detections runs/week2/detections --output runs/week3
python -m motionrecall eval data/DanceTrack/val --tracker botsort-clipreid --adaptive --memory --output runs/week3
```

## 代码结构

| 模块 | 入口与职责 |
| --- | --- |
| [motionrecall/\_\_main\_\_.py](motionrecall/__main__.py) | 提供 `inspect`、`detect`、`track` 和 `eval` 命令 |
| [motionrecall/dataset.py](motionrecall/dataset.py) | 枚举序列，检查帧号连续性，并在有 `seqinfo.ini` 时核对帧数 |
| [motionrecall/baseline.py](motionrecall/baseline.py) | 调用检测器与跟踪器，将结果写为 MOTChallenge 十列格式 |
| [motionrecall/detections.py](motionrecall/detections.py) | 批量检测，按原始帧顺序缓存与回放检测框 |
| [motionrecall/reid.py](motionrecall/reid.py) | 加载行人权重，裁剪检测框并提取归一化描述子 |
| [motionrecall/association.py](motionrecall/association.py) | 创建三种跟踪器，在 BoT-SORT 候选匹配中融合外观代价 |
| [motionrecall/occlusion.py](motionrecall/occlusion.py) | 估计可见性和裁剪质量，管理轨迹的历史样本 |
| [motionrecall/evaluation.py](motionrecall/evaluation.py) | 配置 DanceTrack 的真值与预测路径，调用 TrackEval 生成报告 |

## 六周实施计划

### 第 1 周 · 建立可复现的基线（已完成）

- 已校验 25 个序列的帧数，在固定检测结果上完成 ByteTrack 和 BoT-SORT 基线。每个序列都生成了 MOT 格式轨迹和 TrackEval 指标。

### 第 2 周 · 接入 CLIP-ReID（已完成）

- 已实现批量外观编码和固定权重关联。在同一行人裁剪上与作者的 CPU 参考实现核对，1,280 维归一化向量的最大逐元素绝对误差为 4.3×10⁻⁸。
- 已对照完整验证集的身份指标与跟踪耗时，并核查了同一序列中保持原 ID 和发生额外切换的片段。

### 第 3 周 · 实现遮挡感知关联和时序记忆库（已完成）

- 已实现两个独立开关，并在相同检测框和外观向量上回放四种组合，记录重叠结束后第一帧的身份与遮挡期间的写入情况。

### 第 4 周 · 挖掘与检索困难片段

- 从有标注的序列提取身份切换事件，对无标注序列用轨迹中断、目标交叉等信号筛选疑似片段。用 Qwen-VL 为候选片段生成描述与原因标签，记录复核结果。
- 建立 CLIP 关键帧特征的 FAISS 索引。以“多人交叉且遮挡严重”等查询评估前 5 条结果的相关性，并验证能否定位到原序列和起止帧。

### 第 5 周 · 消融实验、跨数据集验证与速度优化

- 在外观基线上分别启用动态权重、记忆库及两者组合。固定检测设置，分别统计整体及遮挡、相似外观、快速运动等场景的表现。HOTA 和 IDF1 报告相对基线的百分点差，IDSW 报告次数，并在基线次数大于零时计算变化百分比。
- 适配 MOT17 的标注与评测预处理，在有标注的留出序列上验证，公布序列清单和检测来源。分段计时检测、外观编码和关联，优化耗时最高的环节，并在相同设备和输入尺寸下复测吞吐量。

### 第 6 周 · 可视化与项目交付

- 实现轨迹叠加回放与困难片段检索界面，支持跳到事件帧，并排查看基线和改进方法在同一时刻分配的 ID。
- 发布可复现实验配置、消融表和实验报告，附代表性成功与失败案例。演示视频从一次身份切换开始，展示如何检索同类片段、修改关联策略，并重跑回归样本验证效果。
