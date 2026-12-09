import numpy as np
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.trackers.utils import matching
from ultralytics.utils import YAML, IterableSimpleNamespace
from ultralytics.utils.checks import check_yaml


class ClipBoTSORT(BOTSORT):
    def __init__(self, args, extractor, appearance_weight: float):
        super().__init__(args)
        if not 0 <= appearance_weight <= 1:
            raise ValueError("Appearance weight must be in [0, 1]")
        self.extractor = extractor
        self.appearance_weight = appearance_weight

    def update(self, results, img):
        features = self.extractor(img, results.xyxy)
        # BYTETracker applies the same high/low-confidence masks to boxes and features.
        return super().update(results, img, feats=features)

    def init_track(self, results, features):
        detections = super().init_track(results)
        if detections:
            for detection, feature in zip(detections, features, strict=True):
                if np.isfinite(feature).all() and feature.any():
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
        appearance = (1 - np.clip(history @ current.T, -1, 1)) / 2
        pairs = np.ix_(rows, cols)
        nearby = spatial[pairs] <= 1 - self.proximity_thresh
        blended = (1 - self.appearance_weight) * cost[pairs] + self.appearance_weight * appearance
        cost[pairs] = np.where(nearby, blended, cost[pairs])
        return cost


def make_tracker(name: str, extractor=None, appearance_weight: float = 0.5):
    base = "botsort" if name == "botsort-clipreid" else name
    config = IterableSimpleNamespace(**YAML.load(check_yaml(f"{base}.yaml")))
    if name == "botsort-clipreid":
        if extractor is None:
            raise ValueError("botsort-clipreid requires a CLIP-ReID extractor")
        return ClipBoTSORT(config, extractor, appearance_weight)
    return {"bytetrack": BYTETracker, "botsort": BOTSORT}[name](config)
