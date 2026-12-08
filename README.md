# MotionRecall

面向遮挡、相似外观和身份切换的多目标跟踪研究项目。初版在 DanceTrack 上提供统一的 YOLO 行人检测、ByteTrack / BoT-SORT 跟踪和 TrackEval 评测入口，便于在同一检测器下比较关联策略。

## 快速开始

使用 Python 3.11 虚拟环境，在仓库根目录运行。将 DanceTrack 验证集解压到 `data/DanceTrack/val/`，使每个序列包含 `img1/` 和 `gt/gt.txt`。

```shell
python -m pip install -r requirements.txt
python -m motionrecall inspect data/DanceTrack/val
python -m motionrecall track data/DanceTrack/val --tracker bytetrack
python -m motionrecall eval data/DanceTrack/val --tracker bytetrack
```

将后两条命令中的 `bytetrack` 换成 `botsort` 即可运行另一组基线。默认使用 CPU 和 COCO 行人类别，首次推理会下载 YOLO11n 权重。已有本地权重可通过 `--weights` 指定，CUDA 环境可加 `--device 0`。轨迹保存在 `runs/val/<tracker>/data/`，评测汇总位于同级的 `pedestrian_summary.txt`，包含 HOTA、IDF1 和身份切换次数 IDSW。

## 代码结构

- `motionrecall/dataset.py` 读取序列并检查帧号连续性。
- `motionrecall/baseline.py` 逐序列跟踪并写出 MOTChallenge 格式的轨迹。
- `motionrecall/evaluation.py` 调用 TrackEval 对齐轨迹与真值。

目前处于第 1 周的基线搭建阶段。后续将接入 CLIP-ReID、遮挡感知关联和时序记忆库，再使用 Qwen-VL 与 FAISS 挖掘及检索困难片段，并在 DanceTrack 和 MOT17 上完成消融实验。
