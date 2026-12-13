from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

from .dataset import Sequence
from .detections import predictions, replay
from .files import atomic_open


VARIANTS = (("fixed", False, False), ("adaptive", True, False),
            ("memory", False, True), ("adaptive-memory", True, True))


def tracker_name(label):
    return "botsort-clipreid" + ("" if label == "fixed" else "-" + label)


def write_rows(stream, index, rows, shape):
    from ultralytics.utils.ops import clip_boxes

    if len(rows):
        clip_boxes(rows[:, :4], shape)
    for x, y, right, bottom, identity, score, _, _ in rows:
        stream.write(
            f"{index},{int(identity)},{x:.3f},{y:.3f},{right-x:.3f},"
            f"{bottom-y:.3f},{score:.6f},-1,-1,-1\n"
        )


def track(sequence: Sequence, tracker: str, weights: str, device: str, output: Path, *,
          cache: Path | None = None, extractor=None, appearance_weight: float = 0.5,
          adaptive: bool = False, memory: bool = False, parallel_motion: bool = False) -> float:
    """Write MOT rows and return tracker update time (excludes detection and frame I/O)."""
    from .association import ParallelMotion, make_tracker

    if parallel_motion and tracker != "botsort-clipreid":
        raise ValueError("Parallel motion requires botsort-clipreid")
    associator = make_tracker(tracker, extractor, appearance_weight, adaptive=adaptive, memory=memory)
    if cache is None:
        from ultralytics import YOLO
        frames = predictions(sequence, YOLO(weights), device)
    else:
        frames = replay(sequence, cache, need_image=tracker != "bytetrack")

    elapsed = 0.0
    with atomic_open(output, "w", encoding="utf-8") as stream, ExitStack() as stack:
        if parallel_motion:
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            associator.gmc = ParallelMotion(associator.gmc, pool)
        for index, (image, boxes) in enumerate(frames, 1):
            start = perf_counter()
            rows = associator.update(boxes, image)
            elapsed += perf_counter() - start
            write_rows(stream, index, rows, boxes.orig_shape)
    return elapsed
