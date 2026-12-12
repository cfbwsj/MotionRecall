"""Select difficult time windows without using a tracker's decisions."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from experiments.replay_occlusions import intersection, iou


def appearance_similarity(truth, boxes, vectors):
    if len(truth) < 2 or len(boxes) < 2:
        return 0.0
    overlaps = iou(truth, boxes)
    valid = overlaps >= 0.5
    rows, cols = linear_sum_assignment(-valid.astype(float) * (1 + min(overlaps.shape) + overlaps))
    features = vectors[cols[valid[rows, cols]]]
    if len(features) < 2:
        return 0.0
    scores = features @ features.T
    np.fill_diagonal(scores, 0)
    return float(scores.max())


def frame_scores(ids, xywh, previous, frame, detections):
    boxes = xywh.copy()
    boxes[:, 2:] += boxes[:, :2]
    if not len(boxes):
        return (0.0, 0.0, 0.0), {}
    area = xywh[:, 2:].prod(axis=1)
    covered = intersection(boxes, boxes)
    np.fill_diagonal(covered, 0)
    occlusion = (covered / np.maximum(area[:, None], 1)).max()
    similarity = appearance_similarity(boxes, detections.xyxy, frame.features)
    centers = xywh[:, :2] + 0.5 * xywh[:, 2:]
    motion = [np.linalg.norm(center - previous[gid]) / max(height, 1)
              for gid, center, height in zip(ids, centers, xywh[:, 3]) if gid in previous]
    return (occlusion, similarity, max(motion, default=0.0)), dict(zip(ids, centers))


def scene_windows(sequence, data, frames):
    scores, previous = [], {}
    for ids, boxes, (frame, detections) in zip(data["gt_ids"], data["gt_dets"], frames, strict=True):
        stats, previous = frame_scores(ids, boxes, previous, frame, detections)
        scores.append(stats)
    windows = {}
    start = 0
    while start < len(frames):
        stop = len(frames) if len(frames) - start < 150 else start + 100
        means = np.mean(scores[start:stop], axis=0)
        windows[sequence, start, stop] = dict(zip(("occlusion", "similarity", "speed"), means))
        start = stop
    return windows


def slice_data(data, start, stop):
    """Reset identity statistics at window boundaries, keeping the full-run predictions."""
    subset = {"similarity_scores": data["similarity_scores"][start:stop], "num_timesteps": stop - start}
    for side in ("gt", "tracker"):
        key = f"{side}_ids"
        ids = data[key][start:stop]
        unique = np.unique(np.concatenate(ids))
        subset[key] = [np.searchsorted(unique, group) for group in ids]
        subset[f"num_{side}_ids"] = len(unique)
        subset[f"num_{side}_dets"] = sum(map(len, ids))
    return subset
