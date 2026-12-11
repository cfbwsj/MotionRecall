"""Reproduce the week-three paired occlusion replay on DanceTrack validation frames."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from motionrecall.association import make_tracker
from motionrecall.dataset import read_split
from motionrecall.detections import read_frame, replay
from motionrecall.files import atomic_open
from motionrecall.reid import ClipReID


WINDOWS = (("dancetrack0004", 1, 100), ("dancetrack0004", 670, 760), ("dancetrack0043", 1, 183))
VARIANTS = (("fixed", False, False), ("adaptive", True, False),
            ("memory", False, True), ("adaptive-memory", True, True))


def intersection(a, b):
    left = np.maximum(a[:, None, :2], b[None, :, :2])
    right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    return np.maximum(0, right - left).prod(axis=2)


def iou(a, b):
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    common = intersection(a, b)
    return common / np.maximum(area_a[:, None] + area_b - common, 1e-8)


def occlusion_events(labels, start, end):
    """Require a clear frame on both sides of >=3 consecutive covered frames."""
    covered = {}
    for frame in range(start, end + 1):
        ids, boxes = labels[frame]
        if len(boxes):
            overlaps = intersection(boxes, boxes)
            np.fill_diagonal(overlaps, 0)
            area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
            flags = overlaps.max(axis=1) >= 0.5 * area
            covered.update({(frame, identity): flag for identity, flag in zip(ids, flags)})
    events = []
    for (first, identity), flag in covered.items():
        if not flag or covered.get((first - 1, identity), True):
            continue
        after = first + 1
        while covered.get((after, identity), False):
            after += 1
        if after - first >= 3 and (after, identity) in covered:
            events.append((identity, first - 1, after))
    return events


def assign(ids, gt_boxes, tracks):
    if not len(ids) or not len(tracks):
        return {}
    similarity = iou(gt_boxes, tracks[:, :4])
    # Maximize the number of valid one-to-one matches first, then their overlaps.
    eligible = similarity >= 0.5
    scores = eligible * (min(similarity.shape) + 1 + similarity)
    rr, cc = linear_sum_assignment(-scores)
    return {ids[r]: int(tracks[c, 4]) for r, c in zip(rr, cc) if eligible[r, c]}


def source_identity(sample, ids, boxes):
    if not len(ids):
        return None
    scores = iou(sample.box[None, :], boxes)[0]
    order = scores.argsort()
    best = order[-1]
    if scores[best] < 0.5 or (len(order) > 1 and scores[best] - scores[order[-2]] < 0.1):
        return None
    return ids[best]


def run_window(sequence, first, last, split, cache, encoder):
    table = np.loadtxt(split / sequence.name / "gt/gt.txt", delimiter=",", ndmin=2)
    table = table[(table[:, 6] != 0) & (table[:, 7] == 1)]
    labels, frames = {}, []
    for i, (_, boxes) in enumerate(replay(sequence, cache, need_image=False), 1):
        if i < first:
            continue
        if i > last:
            break
        gt = table[table[:, 0] == i]
        xyxy = gt[:, 2:6].copy()
        xyxy[:, 2:] += xyxy[:, :2]
        labels[i] = (gt[:, 1].astype(int), xyxy)
        path = sequence.frames[i - 1]
        frames.append((path, boxes, encoder(read_frame(path), boxes.xyxy)))
    events = occlusion_events(labels, first, last)
    for variant, adaptive, memory in VARIANTS:
        features = iter(frame[2] for frame in frames)
        tracker = make_tracker("botsort-clipreid", lambda image, boxes: next(features).copy(),
                               adaptive=adaptive, memory=memory)
        assignments, writes = {}, {}
        for frame, (path, boxes, _) in enumerate(frames, first):
            tracks = tracker.update(boxes, read_frame(path))
            ids, truth = labels[frame]
            assignments[frame] = assign(ids, truth, tracks)
            if memory:
                for track in tracker.tracked_stracks:
                    if track.memory and track.memory[-1].frame == tracker.frame_id:
                        writes[frame, track.track_id] = source_identity(track.memory[-1], ids, truth)
        for identity, before, after in events:
            old, new = assignments[before].get(identity), assignments[after].get(identity)
            if old is None:
                outcome = "missing-before"
            elif new is None:
                outcome = "missing-after"
            else:
                outcome = "recovered" if new == old else "switched"
            counts = ("", "", "")
            if memory and old is not None:
                sources = [writes[f, old] for f in range(before + 1, after) if (f, old) in writes]
                counts = (sources.count(identity), sum(s is not None and s != identity for s in sources),
                          sources.count(None))
            yield (sequence.name, first, last, identity, before, after, variant,
                   old, new, outcome, *counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=Path("data/DanceTrack/val"))
    parser.add_argument("--detections", type=Path, default=Path("runs/week2/detections"))
    parser.add_argument("--reid-weights", type=Path, default=Path("data/clipreid_market1501.pth"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("runs/week3/occlusions.csv"))
    args = parser.parse_args()
    sequences = {s.name: s for s in read_split(args.split)}
    encoder = ClipReID(args.reid_weights, args.device)
    with atomic_open(args.output, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("sequence", "window_start", "window_end", "gt_id", "before", "after",
                         "variant", "before_id", "after_id", "outcome", "correct_writes",
                         "wrong_writes", "ambiguous_writes"))
        for name, first, last in WINDOWS:
            cache = args.detections / args.split.name / (name + ".npz")
            writer.writerows(run_window(sequences[name], first, last, args.split, cache, encoder))
            print(f"{name} {first}-{last} complete", flush=True)


if __name__ == "__main__":
    main()
