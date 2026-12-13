# MotionRecall

**基于多模态大模型的鲁棒多目标跟踪与感知数据闭环系统**

MotionRecall 面向单摄像头视频中的行人多目标跟踪（MOT）。给定按时间排列的图像，系统为每个行人输出逐帧位置和轨迹 ID。遇到遮挡、交叉或相似服装导致的身份切换，研究人员可以从指标定位到出错的帧，检索相似场景，再用同一段输入验证关联策略的改动。

**开发进度 6/6。** 在 DanceTrack 全验证集上，相比固定权重的 BoT-SORT + CLIP-ReID，仅启用时序记忆库使 HOTA 提高 **4.00 个百分点**，IDF1 提高 **6.78 个百分点**，身份切换减少 **29.35%**。MOT17 的两条留出序列上，IDF1 提高 0.93 个百分点。

[观看 45 秒演示](docs/demo.mp4) · [阅读实验报告](docs/experiment-report.md) · [查看消融表](experiments/ablation-week5.csv) · [查看逐事件回归](experiments/regression-week6.csv)

[项目背景与用途](#项目背景与用途) · [系统架构](#系统架构) · [技术栈](#技术栈) · [算法流程](#算法流程) · [模块说明](#代码结构) · [快速开始](#快速开始) · [实验结果](#实验结果)

## 项目背景与用途

多目标跟踪要在每一帧找到行人，还要判断眼前的行人对应之前的哪条轨迹。两名穿着相似的舞者交叉时，检测器可能在交叉前后都框出了两个人，跟踪器却把两人的编号对调。把这些框连成轨迹后，一条轨迹就会包含两个人的运动片段，影响后续的路径统计和动作分析。

在 `dancetrack0004` 中，人工标注为 GT 1 的舞者俯身时与队友重叠。第 17 帧，固定权重和时序记忆库两组都给该目标分配了 ID 3。第 18 帧，固定权重组改用了 ID 6，记忆库组仍然是 ID 3。同一序列第 420 帧，另一目标的真值框被队友的框覆盖约 89%，四组策略都发生了切换。[逐事件预测 ID](experiments/regression-week6.csv) · [覆盖率与换位记录](experiments/dancetrack-retrieval-week4.csv)

研究这类问题时，单看全序列的切换总数，很难知道一次改动修复了哪些错误，又在哪些画面引入了新的错误。MotionRecall 把这些片段保存为可重复检查的样本。每次改动都能回到相同的观察点核查，再通过全量评测判断整体效果。

| 使用场景 | 系统如何处理 | 可以核查的结果 |
| --- | --- | --- |
| 比较跟踪算法 | 让多个跟踪器读取相同的 YOLO 检测框，再逐项启用动态权重和记忆库 | 每条序列的轨迹、全量指标和困难窗口的差异 |
| 分析身份切换 | 按真值目标定位上次匹配帧和切换帧，保留前后画面 | 原始帧号、遮挡位置、切换前后的预测 ID |
| 查找同类错误 | 用 Qwen2-VL 描述带框关键帧，用中文查询检索相似场景 | 片段排名、模型提出的可见因素和人工复核意见 |
| 验证策略改动 | 在相同输入上重跑关联，逐帧比对预测框与目标匹配 | 哪些片段保持了 ID、哪些仍切换、哪些缺少匹配 |

[![MotionRecall 双路回放，固定权重与动态权重在第 178 帧的 ID 对照](docs/review.png)](docs/demo.mp4)

## 系统架构

命令行负责批量跟踪、评测、样本挖掘和索引构建。本机 Web 服务读取同一批文件，向浏览器提供原帧和轨迹。研究人员可以先在浏览器中定位问题，再选择一种策略重跑。每条新轨迹的编号由跟踪器在序列内分配，人工标注中的身份编号（GT ID）用于离线评测和跨策略对齐。

```mermaid
flowchart TD
    Frames["按帧号排列的图像"] --> Det["YOLO11n 行人检测"]
    Det --> Base["ByteTrack 或原始 BoT-SORT"]
    Det --> ReID["CLIP-ReID 行人外观编码"]
    Frames --> GMC["稀疏光流与相机运动补偿"]
    Det --> Inputs["检测框、外观向量、相机运动"]
    ReID --> Inputs
    GMC --> Inputs
    Inputs --> Assoc["BoT-SORT 预测与关联"]
    Assoc --> Tracks["逐序列 MOT 轨迹"]
    Base --> Tracks
    Tracks --> Eval["TrackEval 全序列与窗口评测"]
    GT["行人真值标注"] --> Eval
    GT --> Events["身份切换定位与片段提取"]
    Tracks --> Events
    Events --> Panel["带框拼图 → Qwen2-VL 分析与人工复核"]
    Events --> Index["原始关键帧 → Chinese-CLIP 与 FAISS"]
    Events --> Viewer["事件定位与双路同步回放"]
    Panel --> Viewer
    Index --> Viewer
    Tracks --> Viewer
    Viewer --> Choice["选择关联策略"]
    Choice --> Rerun["从序列首帧重跑"]
    Inputs --> Rerun
    Rerun --> Diff["核对窗口内预测框与目标匹配"]
    Tracks --> Diff
```

跟踪和评测按序列名与原始帧号读取文件。挖掘模块为每个事件生成 `case_id`。例如 `dancetrack0004-18-id_switch-1` 对应序列 `dancetrack0004` 第 18 帧的身份切换，末尾的 `1` 是真值目标编号。模型描述、检索排名、复核记录与回归结果都可通过这个编号关联。

浏览器通过 `GET /api/cases` 获取事件和各策略的判断，通过 `GET /api/clip` 和 `GET /api/frame` 读取轨迹与原图。两个 Canvas 共享同一帧图像，各自绘制当前策略的预测框、ID 和短轨迹。启用语义检索后，`GET /api/search` 返回按相似度排列的片段。启用重跑后，`POST /api/replay` 返回两个观察点的 ID 和窗口核对结果。

## 技术栈

### 系统开发技术

| 组成 | 技术 | 在项目中的职责 |
| --- | --- | --- |
| 命令行与实验调度 | Python 3.11、argparse、pathlib | 解析数据目录、模型权重、设备和跟踪选项，按序列组织实验 |
| 本机服务 | Python `ThreadingHTTPServer`、HTTP、JSON | 在 `127.0.0.1` 提供界面、原帧和查询接口。用互斥锁串行执行重跑，避免跟踪器共享 ID 计数器时相互干扰 |
| 可视化 | HTML、CSS、原生 JavaScript、Canvas 2D | 渲染片段列表、时间轴和两套轨迹，支持目标高亮、逐帧跳转和播放速度控制 |
| 数据读写 | NumPy NPZ、MOT TXT、JSONL、JSON、CSV | 保存数值数组、预测轨迹、事件、单条复核记录和汇总指标。关键输出先写临时文件，完成后再替换目标文件 |
| 并行计算与校验 | concurrent.futures、hashlib、unittest | 并行处理光流与外观编码，独立进程执行 FAISS 运算，用 SHA-256 核查实验输入，以自动化测试覆盖边界情况 |

### 后端算法技术

| 环节 | 技术 | 处理对象与作用 |
| --- | --- | --- |
| 检测与图像处理 | Ultralytics YOLO11n、OpenCV、Pillow | 从整帧图像检测行人，裁剪行人区域，计算稀疏光流并绘制关键帧拼图 |
| 运动预测与分配 | ByteTrack、BoT-SORT、卡尔曼滤波、lap | 预测轨迹的位置与尺度，分两轮处理不同置信度的框，求解一对一匹配 |
| 行人外观 | PyTorch、OpenCLIP、CLIP-ReID ViT-B/16、CUDA | 对单个行人裁剪做批量推理，以余弦相似度衡量检测与轨迹的外观一致性。ReID 在 CPU 上使用 FP32，在 CUDA 上使用 FP16 |
| 关联与记忆 | NumPy、IoU、质量加权特征聚合 | 估计可见性，调整每个候选对的外观权重，过滤不可靠的历史观测 |
| 事件定位与评测 | SciPy、TrackEval | 对齐真值与预测，提取身份切换，并计算 HOTA、IDF1、IDSW |
| 画面分析 | Qwen2-VL-2B-Instruct、llama.cpp、Requests | 通过本机多模态接口读取带框拼图，生成场景描述与候选原因标签 |
| 中文检索 | Transformers、Chinese-CLIP ViT-B/16、FAISS CPU | 将整帧画面和中文查询编码到同一向量空间，在片段索引中进行精确内积检索 |

CLIP-ReID 处理单人裁剪，结果进入逐帧关联。Chinese-CLIP 处理场景和查询文本，Qwen2-VL 处理事件拼图。后两者在跟踪完成后按需运行，研究人员根据复核结果选择要验证的关联策略。

依赖按任务安装。[跟踪与评测](requirements.txt) · [行人重识别](requirements-reid.txt) · [多模态分析与检索](requirements-cases.txt)

## 算法流程

### 1. 从图像序列获得行人检测框

`inspect` 检查每个序列的 `img1/`，要求数字帧号从 1 开始且连续，存在 `seqinfo.ini` 时再核对总帧数。`detect` 让 YOLO11n 只检测行人类别，置信度阈值为 0.1。输出包含边框坐标、置信度和类别。每帧检测数可以不同，因此缓存用偏移量记录各帧在数组中的起止位置。遇到没有检测框的帧，跟踪器也会推进一帧。

`track` 可以边检测边跟踪，也可以读取已保存的检测结果。比较多种策略时，使用同一份检测缓存能保证它们看到相同的候选框。

### 2. 预测轨迹位置并提取外观

项目提供三种跟踪入口。`bytetrack` 利用运动预测和分级匹配建立基线。`botsort` 使用 Ultralytics 自带的 BoT-SORT 配置，启用相机运动补偿，默认关闭内置 ReID。`botsort-clipreid` 在 BoT-SORT 上接入行人外观编码，也是动态权重和时序记忆库的实验入口。

- **运动信息。** BoT-SORT 用卡尔曼滤波预测已有轨迹在当前帧的中心位置、宽度和高度。稀疏光流估计相邻画面的整体运动，再用仿射变换修正轨迹位置，减小镜头移动对位置匹配的影响。
- **外观信息。** `botsort-clipreid` 将检测框裁到图像边界内，转成 RGB 并缩放到 256×128（高×宽）。加载 Market-1501 行人权重后，编码器拼接 768 维 CLS 特征与 512 维投影，得到 1,280 维向量，再做 L2 归一化。无效裁剪保留原检测行的位置，避免后续特征与检测框错位。
- **并行执行。** 使用 `--parallel-motion` 时，CPU 在外观编码期间计算当前帧的稀疏光流。跟踪器在分配 ID 前取得对应的相机运动结果，按帧顺序更新状态。

### 3. 计算遮挡程度与匹配代价

在高置信度匹配和未确认轨迹匹配中，`botsort-clipreid` 先计算轨迹预测框与检测框的交并比（IoU）。当 IoU 至少为 0.5，且双方都有有效外观向量时，才把外观代价加入该候选对。

| 量 | 计算方式 | 解释 |
| --- | --- | --- |
| 几何代价 `G` | `1 − IoU × 检测置信度` | 默认开启 `fuse_score`，框越重合、检测越可靠，代价越低 |
| 外观代价 `A` | `(1 − s) / 2` | `s` 为轨迹历史向量与当前检测向量的余弦相似度 |
| 观测质量 `q` | `检测置信度 × 可见比例 × 裁剪保留比例 × 分辨率系数` | 衡量当前行人裁剪适合参与外观匹配的程度 |
| 外观权重 `α` | 固定组取 `w`，动态组取 `w × q × max(0, s)` | `w` 由 `--appearance-weight` 设置，默认 0.5 |
| 最终代价 `C` | `(1 − α) × G + α × A` | 对有效候选做加权融合，其余候选沿用几何代价 |

系统在检测框按置信度分组前估计观测质量。可见比例取 `1 − 其他检测框对当前框的最大覆盖率`。覆盖率以当前框面积为分母，IoU 则以两框并集面积为分母。裁剪保留比例衡量原检测框有多少落在画面内。分辨率系数取 `min(1, 裁剪宽度 / 32, 裁剪高度 / 64)`。

例如，取默认权重上限 `w = 0.5`。某个检测的置信度为 0.9，裁剪完整且分辨率充足，与历史外观的相似度为 0.8。无遮挡时，动态权重为 `0.5 × 0.9 × 0.8 = 0.36`。如果另一检测框覆盖它的 75%，权重就降为 `0.36 × 0.25 = 0.09`，此时匹配更多地依赖运动预测得到的位置。

### 4. 分配 ID 并更新轨迹记忆

1. 用活跃轨迹和暂时丢失的轨迹匹配高置信度检测框。默认高分阈值为 0.25，`lap` 在线性分配时限制最大匹配代价。成功匹配后更新轨迹或沿用原 ID 重新激活。
2. 对第一轮未匹配的活跃轨迹，用置信度大于 0.1 且低于 0.25 的检测框按 IoU 再匹配一次。用剩余高分框确认新近建立的轨迹，符合建轨条件的框分配新 ID。
3. 暂时丢失的轨迹在缓冲期内仍有机会恢复。超过保留期限后移除。切换到新序列时重新初始化跟踪器。

`--adaptive` 控制当前匹配使用多少外观信息，`--memory` 控制未来匹配所用的历史向量如何生成。两项开关独立，四种组合共享同一套检测、特征和相机运动输入。

| 策略 | 外观权重 | 历史外观如何更新 |
| --- | --- | --- |
| `fixed` | 固定 | BoT-SORT 的指数平滑向量 |
| `adaptive` | 按候选对动态调整 | 指数平滑向量 |
| `memory` | 固定 | 通过质量筛选的时序记忆库 |
| `adaptive-memory` | 按候选对动态调整 | 通过质量筛选的时序记忆库 |

记忆库最多保存 8 个观测。建轨、更新或重新激活时，写入要求当前特征有效且 `q ≥ 0.5`。已有历史时，当前向量与历史代表向量的余弦相似度还需至少为 0.5。队满后移除最早的合格观测，对保留特征按质量加权求和并归一化。历史为空时，跟踪器依靠几何代价匹配。即使某次检测成功更新了位置，低质量裁剪也会被挡在记忆库外。

### 5. 从轨迹提取困难片段

系统按 MOTChallenge 十列格式保存预测轨迹。`eval` 用 TrackEval 汇总 HOTA、IDF1 和 IDSW。`cases mine` 再从轨迹中提取能定位到原始画面的事件。

| 数据条件 | 事件判据 | 输出与用途 |
| --- | --- | --- |
| 有行人真值标注 | 在 IoU ≥ 0.5 的候选中，按 CLEAR 的连续匹配优先规则做一对一分配。同一 GT 当前分得的预测 ID 与上次匹配不同，记录一次切换 | `id_switch`，包含上次匹配帧、事件帧、GT ID 和两个预测 ID |
| 无标注或指定 `--labels off` | 同一预测 ID 缺失至少两帧后重现，或两条轨迹的 IoU 达到 0.4，记录重叠段起点 | `track_gap` 和 `track_overlap`，用作待查线索，身份是否发生切换需进一步核实 |

默认从上次观测前 8 帧取到事件后 8 帧，遇到序列边界时截断。片段起点、上次观测、事件帧和片段终点经去重后成为关键帧，清单保留相对图像路径、帧号和相关框。

### 6. 描述画面、检索同类场景并回归验证

1. **分析可见因素。** `cases describe` 按时间顺序拼接带框关键帧，通过本机 llama.cpp 服务调用 Qwen2-VL。程序校验描述和最多三个标签，允许模型标记依据不足。`cases review` 单独记录复核结论及理由。
2. **按中文查询检索。** `cases index` 对原始关键帧逐帧编码和归一化，取均值后再次归一化，每个片段对应一个向量。`cases search` 用同一 Chinese-CLIP 模型编码查询，FAISS `IndexFlatIP` 按内积排序。关键帧平均向量保留场景信息，确认两人是否交换位置还需要查看帧序。
3. **在相同时间点比较。** `view` 用有标注的 DanceTrack 切换清单定位同一 GT。每种策略独立分配预测 ID，界面比较每组在两个指定观察点的 ID 是否相同。任一端缺乏匹配时单列为 `missing`。
4. **从首帧重跑。** 单片段回归从序列第 1 帧运行到片段末尾，批量回归运行到该序列最后一个入选窗口的末尾。这样可以重建此前的运动状态与外观记忆。程序逐帧核对窗口内全部预测框、ID 及事件目标的匹配。窗口一致性用于检查能否复现已有结果，改动的整体收益由全序列评测衡量。

## 代码结构

### 跟踪与评测模块

| 模块 | 主要职责 | 下游使用的数据 |
| --- | --- | --- |
| [命令入口](motionrecall/__main__.py) | 分派 `inspect`、`detect`、`track`、`eval`、`cases`、`view`，检查跟踪器与开关组合 | 运行参数、输出目录与策略名称 |
| [序列读取](motionrecall/dataset.py) | 构造 `Sequence`，核对帧号和序列长度 | 序列名与有序帧路径 |
| [检测与回放](motionrecall/detections.py) | 批量推理、保存检测、回放时检查帧名与图像尺寸 | 原图、行人框及按帧索引的 NPZ |
| [跟踪主循环](motionrecall/baseline.py) | 逐序列创建跟踪器，逐帧调用 `update`，裁剪越界框并写入结果 | MOT 轨迹 TXT 与跟踪耗时 |
| [行人重识别](motionrecall/reid.py) | `ClipReID` 加载视觉编码器，处理有效裁剪并还原检测顺序 | 每个检测对应一行的 1,280 维特征矩阵 |
| [数据关联](motionrecall/association.py) | `make_tracker` 创建跟踪器，`ClipBoTSORT` 计算候选代价，`ParallelMotion` 协调光流任务 | 关联代价矩阵及更新后的轨迹 |
| [观测质量与记忆](motionrecall/occlusion.py) | `observation_quality` 估计可靠性，`MemoryTrack` 管理每条轨迹的样本与更新时机 | 质量分、历史样本队列和代表向量 |
| [指标评测](motionrecall/evaluation.py) | 为 TrackEval 配置真值、序列长度、预测目录和 MOT17 行人预处理 | 总体与逐序列的检测、关联和身份指标 |
| [文件写入](motionrecall/files.py) | 在目标目录创建临时文件，写完后替换目标，异常时清理临时文件 | 供跟踪、索引与实验程序共享的 `atomic_open` |

### 数据闭环与界面模块

| 模块 | 输入与处理 | 输出 |
| --- | --- | --- |
| [事件挖掘](motionrecall/mining.py) | 读取 MOT 框，匹配真值或检查预测轨迹间的重叠和中断 | 带时间窗口与关键帧的事件 |
| [片段管理](motionrecall/cases.py) | 管理五个 `cases` 子命令，核对事件 ID 的唯一性，按事件保存记录 | JSONL 清单、模型分析和复核 JSON |
| [多模态分析](motionrecall/case_analysis.py) | 绘制目标框和帧号，发送关键帧拼图并检查返回字段 | 场景描述和候选标签 |
| [语义检索](motionrecall/case_search.py) | `SceneEncoder` 编码图像与文本，建立索引并核对编码器指纹 | FAISS 索引、事件映射、查询相似度 |
| [回放数据](motionrecall/review.py) | `ReviewSet` 从序列起点匹配四组轨迹，核对基线事件与清单 | 各组窗口内的框、GT 匹配和两端 ID |
| [本机后端](motionrecall/viewer.py) | 提供静态页面和 HTTP 接口，按配置启用检索与重跑 | 原帧图像、事件列表、排名与回归结果 |
| [页面](motionrecall/web/index.html) · [样式](motionrecall/web/viewer.css) · [交互](motionrecall/web/viewer.js) | 读取同一事件的原图和两组轨迹，处理搜索、筛选和时间轴操作 | 双路回放、目标高亮、复核说明和重跑反馈 |

### 实验与回归模块

| 入口 | 对应的实验问题 |
| --- | --- |
| [遮挡回放](experiments/replay_occlusions.py) | 遮挡结束后第一帧能否接回原 ID，遮挡期间有哪些特征进入记忆库？ |
| [共享输入准备](experiments/prepare_ablation.py) | 如何只计算一次外观向量和相机运动，并用帧名、检测文件与权重哈希校验缓存？ |
| [四组消融](experiments/ablation.py) · [困难窗口分组](experiments/scenes.py) | 在统一输入上，两项改动分别对全序列、遮挡、外观相似和快速运动窗口产生什么影响？ |
| [分段测速](experiments/profile_tracking.py) | 检测、外观编码和关联分别耗时多少，光流并行后预测轨迹能否保持一致？ |
| [批量回归](experiments/regression.py) · [路径配置](experiments/week6.json) | 从已保存的输入重跑后，每个事件窗口与对应策略的历史结果是否一致？ |
| [自动化测试](tests/) | 空帧、遮挡重激活、低质量特征、缺匹配、过期清单和索引不一致等边界条件能否得到正确处理？ |

## 快速开始

仓库提供源码、复核记录、实验表格、报告与演示视频。查看已发布的结果可以直接打开 [实验报告](docs/experiment-report.md) 或 [演示视频](docs/demo.mp4)。交互式回放按原帧号读取本机数据。`data/` 存放数据集和模型权重，`runs/` 存放本机生成的轨迹、缓存和索引，两者均由 Git 忽略。

| 想运行的功能 | 准备步骤 |
| --- | --- |
| 运行 ByteTrack 或 BoT-SORT | 按下方目录放置图像，安装基础依赖。运行 `eval` 时再提供行人标注 |
| 验证记忆库或动态权重 | 完成[共享检测与行人编码](#复现共享检测的三组对照)，再运行[四组消融](#复现第-5-周)中的 DanceTrack 命令 |
| 打开双路回放 | 准备 DanceTrack 原图、真值和四组轨迹，按[回放步骤](#复现第-6-周)生成基线事件清单 |
| 加入中文检索或重跑 | 语义检索需按[建索引步骤](#复现第-4-周)为同一份清单生成索引。重跑还需检测、外观、相机运动缓存及对应的 ReID 权重 |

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

### 复现第 4 周

先生成第 2 周的轨迹。以下命令在仓库根目录执行，`--per-sequence 3` 从每个序列的事件列表等距取样。省略它和所有 `--sequence` 即可生成全量清单。分析时分别为不同跟踪方法指定输出目录，保留各自的预测 ID。

```shell
python -m pip install -r requirements-cases.txt
python -m motionrecall cases mine data/DanceTrack/val runs/week2/val/botsort-clipreid/data --labels required --sequence dancetrack0004 --sequence dancetrack0005 --sequence dancetrack0019 --sequence dancetrack0043 --per-sequence 3 --output runs/week4/sample.jsonl
python -m motionrecall cases mine data/DanceTrack/val runs/week2/val/botsort-clipreid/data --labels off --sequence dancetrack0043 --output runs/week4/unlabelled.jsonl
```

**生成描述并复核。** 安装带多模态支持的 `llama-server` 后，下载模型和视觉投影权重，在终端启动本机服务。实验使用 llama.cpp b13171，文本权重 Q4_K_M，视觉投影 Q8_0。[llama.cpp 发行版](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) · [Qwen2-VL 模型文件](https://huggingface.co/ggml-org/Qwen2-VL-2B-Instruct-GGUF/tree/main)

```shell
huggingface-cli download ggml-org/Qwen2-VL-2B-Instruct-GGUF Qwen2-VL-2B-Instruct-Q4_K_M.gguf mmproj-Qwen2-VL-2B-Instruct-Q8_0.gguf --local-dir data/week4
llama-server -m data/week4/Qwen2-VL-2B-Instruct-Q4_K_M.gguf --mmproj data/week4/mmproj-Qwen2-VL-2B-Instruct-Q8_0.gguf --alias qwen2-vl --host 127.0.0.1 --port 8080 -c 4096 -np 1
```

在另一终端运行下面的命令。每个片段写入独立 JSON。可以用 `--case-id` 重跑单个片段。`review` 保存复核结论和理由。检查时将描述、标签与原帧对照，身份切换本身可通过清单中的 `gt_id`、`track_ids`、`before` 和 `frame` 核查。

```shell
python -m motionrecall cases describe runs/week4/sample.jsonl data/DanceTrack/val --output runs/week4/qwen
python -m motionrecall cases review runs/week4/sample.jsonl dancetrack0004-18-id_switch-1 confirmed --note "目标俯身时与同穿白色短装的队员重叠，画面支持相似着装标签" --output runs/week4/reviews
```

**建立索引并运行中文查询。** 下载 OFA-Sys 的中文图文模型。在同一台机器上可为 `index` 和 `search` 追加 `--device cuda:0`。索引文件同时保存 FAISS 数据、片段映射和模型指纹，查询端会检查编码器是否匹配。检索和 Qwen 分析可以独立运行。[Chinese-CLIP 权重及词表](https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16/tree/36e679e65c2a2fead755ae21162091293ad37834)

```shell
huggingface-cli download OFA-Sys/chinese-clip-vit-base-patch16 config.json preprocessor_config.json vocab.txt pytorch_model.bin --revision 36e679e65c2a2fead755ae21162091293ad37834 --local-dir data/week4/chinese-clip
python -m motionrecall cases index runs/week4/sample.jsonl data/DanceTrack/val --model-dir data/week4/chinese-clip --output runs/week4/search.npz
python -m motionrecall cases search runs/week4/search.npz "多人交叉且遮挡严重" --model-dir data/week4/chinese-clip --top-k 5
python -m motionrecall cases search runs/week4/search.npz "户外树下穿白裙挥红绸的舞者" --model-dir data/week4/chinese-clip --top-k 5
```

### 复现第 5 周

先按第 2 周的说明准备依赖、行人权重和 DanceTrack 检测缓存。在 `data/yolo11n.pt` 放置同一份检测器权重。从 MOT17 的 `train` 目录取出 `MOT17-09-FRCNN` 和 `MOT17-13-FRCNN`，保留各序列的 `img1`、`gt/gt.txt` 和 `seqinfo.ini`，放在 `data/MOT17/holdout/` 下。这两条序列用于留出验证，每个视频只取一份。目录名中的 FRCNN 是数据集的命名，实验检测框全部来自 YOLO11n，置信度阈值为 0.1。[MOT17 官方数据](https://motchallenge.net/data/MOT17/)

```shell
python -m motionrecall detect data/MOT17/holdout --weights data/yolo11n.pt --device 0 --batch-size 8 --output runs/week5/detections
python -m experiments.prepare_ablation data/MOT17/holdout --detections runs/week5/detections --device 0
python -m experiments.ablation data/MOT17/holdout --benchmark MOT17 --detections runs/week5/detections

python -m experiments.prepare_ablation data/DanceTrack/val --detections runs/week2/detections --device 0
python -m experiments.ablation data/DanceTrack/val --benchmark DanceTrack --detections runs/week2/detections
```

`prepare_ablation` 按序列保存特征和稀疏光流估计的仿射变换。输入图像保持一致时，可加 `--resume` 继续生成缓存。程序会核对检测文件、权重的 SHA-256 和帧名。更换图像后需重新生成检测和外观缓存。`ablation` 从头运行四组关联，在 `runs/week5/val` 和 `runs/week5/holdout` 下分别生成轨迹、`ablation.csv` 和 `windows.csv`。每条序列只初始化一次跟踪状态，每组使用独立的 ID 计数。

**困难场景分组。** 按连续 100 帧分窗，末段不足 50 帧时并入上一窗。每个窗口用以下逐帧分数的均值排序。每个数据集对每项分数分别取正分窗口的前四分之一，个数向上取整，允许一窗多标签。

| 分组 | 逐帧分数 |
| --- | --- |
| 遮挡 | 一名行人的真值框被另一名行人的框覆盖的最大面积比例 |
| 相似外观 | 以 IoU ≥ 0.5 将检测与不同真值行人一对一匹配，再取已匹配行人之间最大的 CLIP-ReID 余弦相似度 |
| 快速运动 | 同一真值行人相邻两帧的中心位移除以当前框高，在全帧取最大值。相机运动也会影响这一分数 |

帧内缺少有效观测时该项记零。分组只使用真值与各配置共享的输入。跟踪时保留跨窗状态，评分时将每个入选窗口视为独立片段，用 TrackEval 合并指标。跨窗切换只计入完整序列评测。MOT17 启用行人预处理，剔除与干扰类别匹配的预测和无效标注。使用常规 `eval` 命令时也需指定 `--benchmark MOT17`。

**并行光流与测速。** 在常规 `track` 命令上添加 `--parallel-motion`，即可让 CPU 稀疏光流和当前帧的 CLIP-ReID 编码并行。关联阶段按帧顺序读取相机运动。下面两条命令分别用于独立复算 MOT17 固定权重组和比较串行、并行耗时。

```shell
python -m motionrecall eval data/MOT17/holdout --benchmark MOT17 --tracker botsort-clipreid --output runs/week5
python -m experiments.profile_tracking --device 0 --output runs/week5/profile.csv
```

### 复现第 6 周

界面使用 DanceTrack 有标注的 `id_switch` 清单、原图、真值和第 5 周四组轨迹。以下命令从仓库根目录执行，所有相对路径以当前工作目录为基准。已准备好与固定组轨迹匹配的第 4 周 `sample.jsonl` 时，可直接执行第二条命令。[默认路径配置](experiments/week6.json)

```shell
python -m motionrecall cases mine data/DanceTrack/val runs/week5/val/botsort-clipreid/data --labels required --sequence dancetrack0004 --sequence dancetrack0005 --sequence dancetrack0019 --sequence dancetrack0043 --per-sequence 3 --output runs/week4/sample.jsonl
python -m motionrecall view
```

打开 [本机轨迹复核界面](http://127.0.0.1:8765/)。可按序列、事件帧号、复核文字搜索，按右侧策略的结果筛选。选择片段会定位到事件帧，左右键逐帧查看，点击「上次匹配」或「事件帧」在两端跳转。橙色和绿色高亮框分别对应基线和对照策略。当前帧缺少预测匹配时，用黄色虚线标出可用的 GT 框。地址栏的片段链接可用于再次打开同一事件。

**语义检索与单片段回归。** 按第 4 周生成 `runs/week4/search.npz`，按第 5 周准备缓存后，用下面的命令启动。`--semantic` 和 `--rerun` 可分别启用。前者加载本地 Chinese-CLIP 和 FAISS 索引，后者读取检测、外观向量及相机运动缓存。界面中的 Qwen 描述和复核意见来自[已提交的 CSV](experiments/dancetrack-qwen-week4.csv)。更换样本集时同步更新 `reviews`，也可移除该字段。

```shell
python -m motionrecall view --semantic --rerun
```

选择「语义检索」，输入「户外树下穿白裙挥红绸的舞者」后回车。打开第三条结果，切换右侧的「时序记忆库」和「动态权重」，再点「重跑当前策略」。界面核对当前策略和已保存结果是否一致，并显示重跑得到的两个 ID。服务监听 `127.0.0.1`，可通过 `--port` 指定端口，用 `Ctrl+C` 退出。

**批量回归。** 依次重跑每个入选序列的四组关联，按片段输出 `same`、`changed` 或 `missing` 以及与保存窗口的逐帧对比结果。输出文件默认为 `runs/week6/regression.csv`。出现差异时命令返回非零退出码。可用 `--config` 指定另一份路径配置。

```shell
python -m experiments.regression --config experiments/week6.json
python -m unittest discover -s tests -v
```

## 实验结果

全序列评测采用 TrackEval 合并结果。HOTA 同时考虑检测和关联表现，IDF1 衡量整段序列的身份一致性，两者以百分制展示。IDSW 统计身份切换次数，数值越低越好。片段回归另外统计两个观察点的 ID 是否相同，便于定位具体问题。

### 第 6 周 · 轨迹复核与样本回归

在 `dancetrack0043` 中，穿白裙的舞者同时举起红绸。第 177 到 178 帧，固定权重把 GT 7 的 ID 从 46 换成了 55，记忆库组也从 1 换成了 4。把右侧策略切换为动态权重，两个观察点都匹配到 ID 119。点击「重跑当前策略」可从第 1 帧重新执行关联，核对窗口内每帧的预测框和该目标的匹配结果。

回归选用第 4 周已复核的 12 个基线切换片段。每种策略独立编号，比较同一真值目标在基线上次匹配帧和事件帧的预测 ID。仅记忆库组有 6 个片段的两端 ID 相同，5 个不同，1 个缺少匹配。四组策略共 48 个窗口的重跑结果均与第 5 周保存的窗口一致。全序列指标见下节。[界面启动和批量回归](#复现第-6-周)

### 第 5 周 · 四组消融和跨数据集验证

四组使用同一份 YOLO11n 检测、Market-1501 CLIP-ReID 特征和相机运动估计。以第 2 周固定权重的 `botsort-clipreid` 为对照，保持外观权重上限 0.5 和所有跟踪阈值一致。各项变化均由未四舍五入的指标计算。HOTA、IDF1 的差值单位是百分点，IDSW 的变化率以同组固定权重的切换次数为分母，基线为零时留空。

#### DanceTrack 完整验证集

在 25 个序列、25,508 帧上，固定权重组输出的 193,351 条轨迹记录逐文件复现了第 2 周结果。仅启用时序记忆库的配置在四组中表现最好，24 个序列的 IDF1 上升。唯一回落的 `dancetrack0026` 上，IDF1 下降了 0.15 个百分点。[两个数据集的逐序列、分场景及汇总指标](experiments/ablation-week5.csv)

| 配置 | HOTA ↑ | IDF1 ↑ | IDSW ↓ | Δ HOTA | Δ IDF1 | IDSW 变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 固定权重 | 29.43 | 26.99 | 5,284 | — | — | — |
| 仅动态权重 | 30.44 | 28.55 | 4,358 | +1.00 | +1.56 | −17.52% |
| 仅记忆库 | **33.43** | **33.77** | **3,733** | +4.00 | +6.78 | −29.35% |
| 动态权重 + 记忆库 | 32.54 | 31.60 | 3,866 | +3.11 | +4.61 | −26.84% |

以第 2 周原始 BoT-SORT 为另一参照，CLIP-ReID 加记忆库的 HOTA 提高 3.05 个百分点，IDF1 提高 5.05 个百分点，IDSW 从 4,189 次降至 3,733 次，减少 10.89%。

下表是仅记忆库组与固定权重组在困难窗口上的差值。每种场景单独选出 64 个窗口，同一窗口可以属于多个场景。各组指标采用窗口内的身份对应关系。[各窗口的帧号、得分与分类](experiments/windows-week5.csv)

| DanceTrack 场景 | 帧数 | Δ HOTA | Δ IDF1 | IDSW 前后对照 |
| --- | ---: | ---: | ---: | ---: |
| 遮挡 | 6,424 | +2.73 | +4.18 | 1,648 → 1,136 |
| 相似外观 | 6,415 | +2.46 | +4.13 | 1,980 → 1,382 |
| 快速运动 | 6,396 | +2.49 | +4.22 | 1,562 → 1,129 |

#### MOT17 留出验证

采用 `MOT17-09-FRCNN` 的 525 帧和 `MOT17-13-FRCNN` 的 750 帧，共 1,275 帧。两条序列均使用 DanceTrack 实验中的模型和参数。TrackEval 按 MOT17 规则处理干扰目标后，保留 16,967 个有效行人标注框。

| 配置 | HOTA ↑ | IDF1 ↑ | IDSW ↓ | Δ HOTA | Δ IDF1 | IDSW 变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 固定权重 | 36.13 | 44.32 | 201 | — | — | — |
| 仅动态权重 | 35.99 | 44.88 | 160 | −0.14 | +0.56 | −20.40% |
| 仅记忆库 | **36.71** | **45.24** | **115** | +0.58 | +0.93 | −42.79% |
| 动态权重 + 记忆库 | 36.19 | 45.00 | 121 | +0.06 | +0.68 | −39.80% |

仅记忆库组的汇总指标最好，收益主要来自 `MOT17-09`，该序列的 IDF1 提高了 3.24 个百分点。`MOT17-13` 的切换从 104 次降至 40 次，IDF1 却下降 0.55 个百分点。后者说明切换次数减少时，仍需结合全轨迹身份匹配质量评估效果。

#### 在线跟踪速度

在 RTX 3050 Ti Laptop GPU（4 GB）上对 `dancetrack0043` 的 183 帧开启动态权重与记忆库。YOLO11n 逐帧在线检测，`imgsz=640`，CLIP-ReID 输入为 256×128。串行和并行模式各预热 8 帧，再按串行、并行、并行、串行的顺序运行四轮。计时从检测器接收图像到跟踪器返回结果，图像解码与写盘另计。[四轮耗时和轨迹哈希](experiments/profile-week5.csv)

| 模式 | 检测 ms/帧 | 外观编码 ms/帧 | 关联及光流等待 ms/帧 | 合计 ms/帧 | FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 串行 | 43.86 | 98.45 | 80.12 | 222.43 | 4.50 |
| 并行光流 | 37.59 | 85.87 | 7.76 | 131.21 | 7.62 |

串行模式中外观编码耗时最长。并行模式让 CPU 在编码期间同步计算光流，表中“关联及光流等待”只计编码结束后仍需等待的部分和其他跟踪开销。按各模式两轮总帧数除以总耗时计算，该序列吞吐量提高 69.52%。四次逐帧跟踪输出的 SHA-256 一致。两种模式的检测和编码耗时也有波动。

### 第 4 周 · 从身份切换检索回原画面

对第 2 周 BoT-SORT + CLIP-ReID 的轨迹运行 `cases mine`，从 DanceTrack 验证集提取到 **5,284 次身份切换**。25 个序列的事件数分别与 TrackEval 的 IDSW 列一致。关闭标注后，`dancetrack0043` 的 183 帧产生了 64 次轨迹框重叠和 47 次中断后重现，这 111 条记录保留为待查线索。

从 `dancetrack0004/0005/0019/0043` 各按时间顺序等距选取 3 个切换事件，共 12 个片段。Qwen2-VL 读取带目标框和帧号的关键帧拼图，给出描述和候选原因。检索使用原始关键帧的 Chinese-CLIP 图像特征，每个片段在 FAISS 索引中占一行。两条查询的前五项均能定位到原始序列、事件帧和片段起止帧。[模型输出与复核记录](experiments/dancetrack-qwen-week4.csv) · [逐条检索结果](experiments/dancetrack-retrieval-week4.csv)

| 中文查询 | 前五项中相关 | 核查方法 |
| --- | ---: | --- |
| 多人交叉且遮挡严重 | 1/5 | 对事件目标和同一名舞伴，要求片段内两框中心的左右次序发生交换，且对方框至少一次覆盖目标框面积的 50%。命中的是 `dancetrack0004` 第 409–428 帧 |
| 户外树下穿白裙挥红绸的舞者 | 3/5 | 查看关键帧确认户外树木、白裙和红绸。样本库中符合条件的三个片段均来自 `dancetrack0043`，排在第 1–3 位 |

这些数值描述这 12 个片段上的检索表现。第一条查询排名最高的片段确实有舞者重叠，但目标与舞伴在窗口内没有左右换位。当前索引对关键帧向量取均值，帧顺序相反时仍会得到同一向量。

Qwen 在 12 条样本中有 11 条给出“相似外观”，1 条给出“姿态变化”。逐条回看关键帧后，8 条的可见因素得到支持，4 条的归因仍有疑问。例如在 `dancetrack0004` 第 420 帧，另一舞者的框覆盖了目标框约 89%，模型只提到姿态变化。复核列评价画面是否支持标签。要判断某一因素是否导致 ID 切换，还需对照跟踪器的关联过程。

### 第 3 周 · 遮挡结束后的首次匹配

四种配置回放相同的 374 帧，覆盖 `dancetrack0004` 的第 1–100、670–760 帧，以及 `dancetrack0043` 的第 1–183 帧。每个窗口独立建轨，四组共享逐帧检测框和 CLIP-ReID 特征。评测用真值框重叠作为遮挡的近似判据。当一个行人连续至少 3 帧有一半以上面积被另一个真值框覆盖，且前后都有低于该阈值的观测时，计为一次事件。三个窗口共得到 28 次事件。

用 IoU ≥ 0.5 的一对一匹配读取遮挡前最后一帧与结束后第一帧的预测 ID。两帧 ID 相同计为恢复，遮挡前缺匹配的事件单列。表中每行合计 28 次。[逐事件帧号、ID 与记忆写入记录](experiments/dancetrack-occlusions-week3.csv)

| 配置 | 恢复原 ID | 换成其他 ID | 结束后缺匹配 | 遮挡前缺匹配 |
| --- | ---: | ---: | ---: | ---: |
| 第 2 周固定权重 | 11 | 7 | 8 | 2 |
| 仅动态权重 | 15 | 2 | 9 | 2 |
| 仅时序记忆库 | 15 | 2 | 9 | 2 |
| 动态权重 + 时序记忆库 | 16 | 1 | 9 | 2 |

在 `dancetrack0004` 中，真值目标 3 从第 682 帧到第 698 帧，固定权重把轨迹 ID 从 2 换成了 3，两项改动同时启用时保持为 2。仍有未恢复的情况。以 `dancetrack0043` 的目标 4 为例，组合配置在第 139 帧匹配到 ID 4，重叠期间向该轨迹写入了 3 条更符合其他行人的特征，第 144 帧缺少匹配。

写入核查沿用遮挡前分配给该行人的轨迹 ID，逐次比较实际入库的检测框与当帧真值框。最高 IoU 至少为 0.5 且比次高值至少高 0.1 时才判定身份。仅记忆库组记录到 27 条同人、5 条异人写入，组合组为 27 条同人、3 条异人写入，两组各有 0 条身份无法判定。这里的恢复次数与写入次数只覆盖上述窗口，完整序列的汇总见第 5 周。

### 第 2 周 · DanceTrack 完整验证集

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

## 六周实施计划

### 第 1 周 · 建立可复现的基线（已完成）

- 已校验 25 个序列的帧数，在固定检测结果上完成 ByteTrack 和 BoT-SORT 基线。每个序列都生成了 MOT 格式轨迹和 TrackEval 指标。

### 第 2 周 · 接入 CLIP-ReID（已完成）

- 已实现批量外观编码和固定权重关联。在同一行人裁剪上与作者的 CPU 参考实现核对，1,280 维归一化向量的最大逐元素绝对误差为 4.3×10⁻⁸。
- 已对照完整验证集的身份指标与跟踪耗时，并核查了同一序列中保持原 ID 和发生额外切换的片段。

### 第 3 周 · 实现遮挡感知关联和时序记忆库（已完成）

- 已实现两个独立开关，并在相同检测框和外观向量上回放四种组合，记录重叠结束后第一帧的身份与遮挡期间的写入情况。

### 第 4 周 · 挖掘与检索困难片段（已完成）

- 已实现有标注和无标注两条挖掘路径，逐序列核对 IDSW，并用 Qwen2-VL 分析抽样片段。
- 已建立关键帧索引，核查两条中文查询各自前五项的相关性，保留原序列帧号、模型判断及复核记录。

### 第 5 周 · 消融实验、跨数据集验证与速度优化（已完成）

- 已在 DanceTrack 验证集与 MOT17 留出序列上对照四组关联策略，分别报告整体、逐序列和三类困难窗口的 HOTA、IDF1、IDSW 及其变化。
- 已接入 MOT17 评测预处理和并行光流，按相同配置分段计时并核对轨迹输出。

### 第 6 周 · 可视化与项目交付（已完成）

- 已接入双路同步回放、事件跳转、关键词与中文语义检索，可切换三种改进策略并对当前片段重跑关联。
- 已发布回归配置和逐事件明细，覆盖四组策略的 48 个窗口。实验报告和演示视频展示了身份保持、持续切换与缺少匹配的案例及复核方法。
