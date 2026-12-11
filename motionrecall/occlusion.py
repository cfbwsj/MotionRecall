from collections import deque
from dataclasses import dataclass

import numpy as np
from ultralytics.trackers.bot_sort import BOTrack
from ultralytics.trackers.byte_tracker import STrack


def observation_quality(boxes, confidence, shape):
    """Estimate crop reliability before splitting detections into confidence groups."""
    if not len(boxes):
        return np.empty(0, dtype=np.float32)
    height, width = shape[:2]
    valid = np.isfinite(boxes).all(axis=1)
    raw = np.where(valid[:, None], boxes, 0)
    clipped = raw.clip([0, 0, 0, 0], [width, height, width, height])
    size = np.maximum(0, clipped[:, 2:] - clipped[:, :2])
    area = size.prod(axis=1)
    original_area = np.maximum(0, raw[:, 2:] - raw[:, :2]).prod(axis=1)
    lo = np.maximum(clipped[:, None, :2], clipped[None, :, :2])
    hi = np.minimum(clipped[:, None, 2:], clipped[None, :, 2:])
    overlaps = np.maximum(0, hi - lo).prod(axis=2)
    np.fill_diagonal(overlaps, 0)
    visibility = 1 - overlaps.max(axis=1) / np.maximum(area, 1)
    retained = area / np.maximum(original_area, 1)
    resolution = np.minimum(1, np.minimum(size[:, 0] / 32, size[:, 1] / 64))
    quality = confidence * visibility * retained * resolution
    return np.where(np.isfinite(quality), quality, 0).clip(0, 1).astype(np.float32)


@dataclass
class MemorySample:
    frame: int
    box: np.ndarray
    quality: float
    feature: np.ndarray


class MemoryTrack(BOTrack):
    """A BoT-SORT track whose appearance prototype uses only admitted observations."""

    def __init__(self, box, score, cls):
        super().__init__(box, score, cls)
        self.memory = deque(maxlen=8)

    def remember(self, detection, frame):
        feature = detection.curr_feat
        self.curr_feat = feature
        self.quality = detection.quality
        if feature is None or self.quality < 0.5:
            return
        if self.smooth_feat is not None and self.smooth_feat @ feature < 0.5:
            return
        sample = MemorySample(frame, detection.xyxy.copy(), detection.quality, feature.copy())
        self.memory.append(sample)
        pooled = sum(item.quality * item.feature for item in self.memory)
        self.smooth_feat = pooled / np.linalg.norm(pooled)

    def activate(self, kalman_filter, frame_id):
        self.remember(self, frame_id)
        super().activate(kalman_filter, frame_id)

    # STrack handles the same Kalman/ID updates, without BOTrack's unconditional EMA write.
    def update(self, new_track, frame_id):
        self.remember(new_track, frame_id)
        STrack.update(self, new_track, frame_id)

    def re_activate(self, new_track, frame_id, new_id=False):
        self.remember(new_track, frame_id)
        STrack.re_activate(self, new_track, frame_id, new_id)
