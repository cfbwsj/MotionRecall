"""Replay four association variants on identical inputs and evaluate with TrackEval."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np
import trackeval

from experiments.prepare_ablation import digest
from experiments.replay_occlusions import VARIANTS
from experiments.scenes import scene_windows, slice_data
from motionrecall.association import make_tracker
from motionrecall.baseline import write_rows
from motionrecall.dataset import read_split
from motionrecall.detections import replay
from motionrecall.evaluation import tracking_dataset
from motionrecall.files import atomic_open


class Frame(NamedTuple):
    shape: tuple
    features: np.ndarray
    warp: np.ndarray


class RecordedMotion:
    def apply(self, frame, detections):
        return frame.warp


def load_frames(sequence, detections, inputs, weights_hash):
    with np.load(inputs, allow_pickle=False) as cache:
        if cache["weights"].item() != weights_hash or cache["detections"].item() != digest(detections):
            raise ValueError(f"{inputs}: weights or detection file changed, regenerate inputs")
        if cache["frames"].tolist() != [p.name for p in sequence.frames]:
            raise ValueError(f"{inputs}: frame names differ")
        vectors, warps = cache["vectors"], cache["warps"]
    boxes = [b for _, b in replay(sequence, detections, need_image=False)]
    if vectors.shape != (sum(map(len, boxes)), 1280) or warps.shape != (len(boxes), 2, 3):
        raise ValueError(f"{inputs}: invalid vector or motion dimensions")
    frames = []
    offset = 0
    for det, warp in zip(boxes, warps, strict=True):
        features = vectors[offset:offset + len(det)]
        frames.append((Frame(det.orig_shape, features, warp), det))
        offset += len(det)
    return frames


def replay_variants(sequence, frames, folder):
    names = []
    for label, adaptive, memory in VARIANTS:
        name = "botsort-clipreid" + ("" if label == "fixed" else "-" + label)
        names.append(name)
        tracker = make_tracker("botsort-clipreid", lambda frame, _: frame.features,
                               adaptive=adaptive, memory=memory)
        tracker.gmc = RecordedMotion()
        with atomic_open(folder / name / "data" / f"{sequence.name}.txt", "w", encoding="utf-8") as out:
            for i, (frame, boxes) in enumerate(frames, 1):
                write_rows(out, i, tracker.update(boxes, frame), frame.shape)
    return names


def score(metrics, data):
    return [metric.eval_sequence(data) for metric in metrics]


def combine(metrics, results):
    hota, clear, identity = [
        metric.combine_sequences({k: values[i] for k, values in results.items()})
        for i, metric in enumerate(metrics)
    ]
    return 100 * hota["HOTA"].mean(), 100 * identity["IDF1"], int(clear["IDSW"])


def compare(values, base):
    hota, idf1, switches = values
    relative = "" if base[2] == 0 else f"{100 * (switches - base[2]) / base[2]:.4f}"
    return (f"{hota:.5f}", f"{idf1:.5f}", switches, f"{hota-base[0]:+.5f}",
            f"{idf1-base[1]:+.5f}", relative)


def write_report(folder, benchmark, metrics, totals, windows, lengths):
    groups = {"overall": list(lengths)}
    groups.update({seq: [seq] for seq in lengths})
    for category in ("occlusion", "similarity", "speed"):
        eligible = [key for key, values in windows.items() if values[category] > 0]
        ranked = sorted(eligible, key=lambda k: (-windows[k][category], k))
        groups[category] = ranked[:(len(ranked) + 3) // 4]
    with atomic_open(folder / "windows.csv", "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["benchmark", "sequence", "start", "end", "occlusion", "similarity", "speed", "groups"])
        for key, scores in windows.items():
            seq, start, stop = key
            tags = [name for name in scores if key in groups[name]]
            writer.writerow([benchmark, seq, start + 1, stop, *[f"{v:.6f}" for v in scores.values()], "|".join(tags)])
    with atomic_open(folder / "ablation.csv", "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["benchmark", "group", "variant", "frames", "HOTA_percent", "IDF1_percent",
                         "IDSW", "HOTA_delta_pp", "IDF1_delta_pp", "IDSW_change_percent"])
        for group, keys in groups.items():
            if not keys:
                continue
            count = sum(lengths[k] if isinstance(k, str) else k[2] - k[1] for k in keys)
            for variant, _, _ in VARIANTS:
                result = combine(metrics, {k: totals[variant][k] for k in keys})
                if variant == "fixed":
                    baseline = result
                writer.writerow([benchmark, group, variant, count, *compare(result, baseline)])
                if group == "overall":
                    print(benchmark, variant, *compare(result, baseline))


def run(args, sequences):
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    weights_hash = digest(args.reid_weights)
    split_name = args.split.resolve().name
    folder = args.output / split_name
    totals, windows, lengths = defaultdict(dict), {}, {}
    for sequence in sequences:
        path = Path(split_name) / f"{sequence.name}.npz"
        frames = load_frames(sequence, args.detections / path, args.inputs / path, weights_hash)
        trackers = replay_variants(sequence, frames, folder)
        dataset = tracking_dataset(args.split, [sequence], folder, trackers, args.benchmark)
        lengths[sequence.name] = len(frames)
        for (label, _, _), tracker in zip(VARIANTS, trackers, strict=True):
            raw = dataset.get_raw_seq_data(tracker, sequence.name)
            data = dataset.get_preprocessed_seq_data(raw, "pedestrian")
            totals[label][sequence.name] = score(metrics, data)
            if label == "fixed":
                sections = scene_windows(sequence.name, data, frames)
                windows.update(sections)
            for key in sections:
                totals[label][key] = score(metrics, slice_data(data, *key[1:]))
        print(f"{sequence.name}: evaluated {len(frames)} frames", flush=True)
    write_report(folder, args.benchmark, metrics, totals, windows, lengths)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", type=Path)
    parser.add_argument("--benchmark", choices=("DanceTrack", "MOT17"), required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=Path("runs/week5/inputs"))
    parser.add_argument("--output", type=Path, default=Path("runs/week5"))
    parser.add_argument("--reid-weights", type=Path, default=Path("data/clipreid_market1501.pth"))
    return parser.parse_args()


if __name__ == "__main__":
    args = arguments()
    run(args, read_split(args.split))
