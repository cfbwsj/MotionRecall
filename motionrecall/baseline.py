from pathlib import Path
from time import perf_counter

from .dataset import Sequence
from .detections import predictions, replay
from .files import atomic_open


def track(sequence: Sequence, tracker: str, weights: str, device: str, output: Path, *,
          cache: Path | None = None, extractor=None, appearance_weight: float = 0.5,
          adaptive: bool = False, memory: bool = False) -> float:
    """Write MOT rows and return tracker update time (excludes detection and frame I/O)."""
    from ultralytics.utils.ops import clip_boxes
    from .association import make_tracker

    associator = make_tracker(tracker, extractor, appearance_weight, adaptive=adaptive, memory=memory)
    if cache is None:
        from ultralytics import YOLO
        frames = predictions(sequence, YOLO(weights), device)
    else:
        frames = replay(sequence, cache, need_image=tracker != "bytetrack")

    elapsed = 0.0
    with atomic_open(output, "w", encoding="utf-8") as stream:
        for index, (image, boxes) in enumerate(frames, 1):
            start = perf_counter()
            rows = associator.update(boxes, image)
            elapsed += perf_counter() - start
            if len(rows):
                clip_boxes(rows[:, :4], boxes.orig_shape)
            for x, y, right, bottom, identity, score, _, _ in rows:
                stream.write(
                    f"{index},{int(identity)},{x:.3f},{y:.3f},{right-x:.3f},"
                    f"{bottom-y:.3f},{score:.6f},-1,-1,-1\n"
                )
    return elapsed
