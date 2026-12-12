import numpy as np
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.trackers.utils import matching
from ultralytics.utils import YAML, IterableSimpleNamespace
from ultralytics.utils.checks import check_yaml

from .occlusion import MemoryTrack, observation_quality


class ParallelMotion:
    """Start sparse optical flow during appearance inference and join at BoT-SORT's GMC step."""

    def __init__(self, gmc, executor):
        if gmc.method != "sparseOptFlow":
            raise ValueError("Parallel motion requires sparseOptFlow, which is independent of detections")
        self.gmc = gmc
        self.executor = executor

    def start(self, image):
        self.pending = self.executor.submit(self.gmc.apply, image)

    def apply(self, image, detections):
        return self.pending.result()

    def reset_params(self):
        self.gmc.reset_params()


class ClipBoTSORT(BOTSORT):
    def __init__(self, args, extractor, appearance_weight: float, adaptive=False, memory=False):
        super().__init__(args)
        if not 0 <= appearance_weight <= 1:
            raise ValueError("Appearance weight must be in [0, 1]")
        self.extractor = extractor
        self.appearance_weight = appearance_weight
        self.adaptive = adaptive
        self.memory = memory

    def update(self, results, img):
        if isinstance(self.gmc, ParallelMotion):
            self.gmc.start(img)
        features = self.extractor(img, results.xyxy)
        if self.adaptive or self.memory:
            quality = observation_quality(results.xyxy, results.conf, img.shape)
            features = np.column_stack((features, quality))
        # BYTETracker applies the same high/low-confidence masks to boxes and features.
        return super().update(results, img, feats=features)

    def init_track(self, results, features):
        if not len(results):
            return []
        if self.memory:
            boxes = np.column_stack((results.xywh, np.arange(len(results))))
            detections = [MemoryTrack(box, score, cls) for box, score, cls
                          in zip(boxes, results.conf, results.cls, strict=True)]
        else:
            detections = super().init_track(results)
        for detection, feature in zip(detections, features, strict=True):
            if self.adaptive or self.memory:
                detection.quality = float(feature[-1])
                feature = feature[:-1]
            if np.isfinite(feature).all() and feature.any():
                if self.memory:
                    detection.curr_feat = feature / np.linalg.norm(feature)
                else:
                    detection.update_features(feature)
        return detections

    def get_dists(self, tracks, detections):
        spatial = matching.iou_distance(tracks, detections)
        cost = matching.fuse_score(spatial, detections) if self.args.fuse_score else spatial.copy()
        rows = [i for i, track in enumerate(tracks) if track.smooth_feat is not None]
        cols = [j for j, det in enumerate(detections) if det.curr_feat is not None]
        if not rows or not cols or self.appearance_weight == 0:
            return cost

        history = np.stack([tracks[i].smooth_feat for i in rows])
        current = np.stack([detections[j].curr_feat for j in cols])
        similarity = np.clip(history @ current.T, -1, 1)
        appearance = (1 - similarity) / 2
        pairs = np.ix_(rows, cols)
        nearby = spatial[pairs] <= 1 - self.proximity_thresh
        weight = self.appearance_weight
        if self.adaptive:
            quality = np.array([detections[j].quality for j in cols])
            weight = weight * quality * np.maximum(similarity, 0)
        blended = (1 - weight) * cost[pairs] + weight * appearance
        cost[pairs] = np.where(nearby, blended, cost[pairs])
        return cost


def make_tracker(name: str, extractor=None, appearance_weight: float = 0.5, *, adaptive=False, memory=False):
    if (adaptive or memory) and name != "botsort-clipreid":
        raise ValueError("Adaptive association and appearance memory require botsort-clipreid")
    base = "botsort" if name == "botsort-clipreid" else name
    config = IterableSimpleNamespace(**YAML.load(check_yaml(f"{base}.yaml")))
    if name == "botsort-clipreid":
        if extractor is None:
            raise ValueError("botsort-clipreid requires a CLIP-ReID extractor")
        return ClipBoTSORT(config, extractor, appearance_weight, adaptive, memory)
    return {"bytetrack": BYTETracker, "botsort": BOTSORT}[name](config)
