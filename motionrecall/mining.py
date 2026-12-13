"""Mine confirmed switches and unlabelled tracking warnings from MOT trajectories."""
import csv
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from .dataset import read_split


def read_boxes(path, length, *, truth=False):
    """Group MOT xywh rows by frame and identity, keeping marked pedestrians in GT."""
    frames = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for line, row in enumerate(csv.reader(stream), 1):
            if not row:
                continue
            try:
                if truth and (float(row[6]) == 0 or int(row[7]) != 1):
                    continue
                frame, identity = map(int, row[:2])
                x, y, w, h = map(float, row[2:6])
                if not 1 <= frame <= length or identity in frames[frame]:
                    raise ValueError("invalid frame or duplicate identity")
                if min(w, h) <= 0 or not np.isfinite([x, y, w, h]).all():
                    raise ValueError("invalid bounding box")
                frames[frame][identity] = [x, y, x + w, y + h]
            except (ValueError, IndexError) as exc:
                raise ValueError(f"{path}:{line}: invalid MOT row ({exc})") from exc
    return frames


def overlaps(left, right):
    a, b = np.asarray(left), np.asarray(right)
    wh = np.minimum(a[:, None, 2:], b[:, 2:]) - np.maximum(a[:, None, :2], b[:, :2])
    common = wh.clip(min=0).prod(axis=2)
    areas = (a[:, 2:] - a[:, :2]).prod(axis=1)[:, None]
    return common / (areas + (b[:, 2:] - b[:, :2]).prod(axis=1) - common)


def matches(tracks, truth):
    """Yield CLEAR assignments in sequence order, retaining history across empty frames."""
    previous = {}
    for frame in sorted(truth):
        preds, labels = tracks.get(frame), truth[frame]
        if not preds or not labels:
            continue
        gt_ids, track_ids = sorted(labels), sorted(preds)
        iou = overlaps([labels[i] for i in gt_ids], [preds[i] for i in track_ids])
        # CLEAR favours continuing a previously matched pair within the IoU gate.
        continuation = np.equal.outer([previous.get(i, None) for i in gt_ids], track_ids)
        score = np.where(iou >= 0.5 - np.finfo(float).eps, 1000 * continuation + iou, 0)
        rows, cols = linear_sum_assignment(-score)
        previous = {}
        for r, c in zip(rows, cols):
            if score[r, c] == 0:
                continue
            gid, tid = gt_ids[r], track_ids[c]
            previous[gid] = tid
        yield frame, previous


def switches(tracks, truth):
    last_seen = {}
    for frame, assignments in matches(tracks, truth):
        for gid, tid in assignments.items():
            if gid in last_seen:
                before, old = last_seen[gid]
                if old != tid:
                    yield frame, before, "id_switch", [old, tid], gid
            last_seen[gid] = frame, tid


def warnings(tracks):
    last_seen, active_pairs = {}, set()
    previous_frame = 0
    for frame, boxes in sorted(tracks.items()):
        ids = sorted(boxes)
        for tid in ids:
            before = last_seen.get(tid)
            if before is not None and frame - before >= 3:
                yield frame, before, "track_gap", [tid], None
            last_seen[tid] = frame
        iou = overlaps([boxes[i] for i in ids], [boxes[i] for i in ids])
        pairs = {(ids[r], ids[c]) for r, c in zip(*np.where(np.triu(iou, 1) >= 0.4))}
        if frame != previous_frame + 1:
            active_pairs.clear()
        for pair in sorted(pairs - active_pairs):
            yield frame, max(1, frame - 1), "track_overlap", list(pair), None
        active_pairs, previous_frame = pairs, frame


def mine(split, tracks_dir, sequence_names, labels, radius, limit):
    sequences = read_split(split)
    missing = set(sequence_names) - {s.name for s in sequences}
    if missing:
        raise ValueError(f"unknown sequences: {sorted(missing)}")
    for seq in sequences:
        if sequence_names and seq.name not in sequence_names:
            continue
        n = len(seq.frames)
        tracks = read_boxes(tracks_dir / f"{seq.name}.txt", n)
        gt = split / seq.name / "gt/gt.txt"
        labelled = labels == "required" or (labels == "auto" and gt.is_file())
        truth = read_boxes(gt, n, truth=True) if labelled else {}
        events = list(switches(tracks, truth) if labelled else warnings(tracks))
        if limit and len(events) > limit:
            events = [events[i] for i in np.linspace(0, len(events) - 1, limit, dtype=int)]
        for frame, before, kind, tids, gid in events:
            first, last = max(1, before - radius), min(n, frame + radius)
            keys = sorted({first, before, frame, last})
            ids = [gid] if labelled else tids
            boxes = truth if labelled else tracks
            case_id = "-".join(map(str, [seq.name, frame, kind, *ids]))
            yield dict(case_id=case_id, sequence=seq.name, event=kind, start=first, end=last,
                       before=before, frame=frame, track_ids=tids, gt_id=gid,
                       keyframes=[dict(frame=k, path=seq.frames[k-1].relative_to(split).as_posix(),
                                       boxes=[boxes[k][i] for i in ids if i in boxes.get(k, {})])
                                  for k in keys])
