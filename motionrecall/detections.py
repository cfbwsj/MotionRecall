from pathlib import Path
from time import perf_counter

import numpy as np

from .dataset import Sequence
from .files import atomic_open


def read_frame(path: Path):
    from ultralytics.utils.patches import imread

    image = imread(str(path))
    if image is None:
        raise ValueError(f"Cannot decode frame: {path}")
    return image


def predictions(sequence: Sequence, detector, device: str, batch_size: int = 1):
    for start in range(0, len(sequence.frames), batch_size):
        images = [read_frame(p) for p in sequence.frames[start:start + batch_size]]
        results = detector.predict(images, classes=[0], conf=0.1, device=device, verbose=False)
        for result in results:
            yield result.orig_img, result.boxes.cpu().numpy()


def save_detections(sequence: Sequence, detector, device: str, batch_size: int, path: Path):
    boxes = []
    offsets = [0]
    shapes = []
    start = perf_counter()
    for image, detections in predictions(sequence, detector, device, batch_size):
        boxes.append(detections.data)
        offsets.append(offsets[-1] + len(detections))
        shapes.append(image.shape[:2])
    seconds = perf_counter() - start
    with atomic_open(path, "wb") as stream:
        np.savez(stream, boxes=np.concatenate(boxes), offsets=offsets, shapes=shapes,
                 frames=[p.name for p in sequence.frames], detection_seconds=seconds)
    return seconds


def replay(sequence: Sequence, path: Path, *, need_image: bool = True):
    from ultralytics.engine.results import Boxes

    with np.load(path, allow_pickle=False) as cache:
        if cache["frames"].tolist() != [p.name for p in sequence.frames]:
            raise ValueError(f"{path}: frame names differ from the input sequence")
        boxes, offsets, shapes = (cache[k] for k in ("boxes", "offsets", "shapes"))
    length = len(sequence.frames)
    if (boxes.ndim != 2 or boxes.shape[1] != 6 or shapes.shape != (length, 2)
            or offsets.shape != (length + 1,) or not np.issubdtype(offsets.dtype, np.integer)
            or offsets[0] != 0 or offsets[-1] != len(boxes) or np.any(np.diff(offsets) < 0)):
        raise ValueError(f"{path}: invalid detection array or frame offsets")
    for i, frame in enumerate(sequence.frames):
        shape = tuple(shapes[i])
        image = read_frame(frame) if need_image else None
        if image is not None and image.shape[:2] != shape:
            raise ValueError(f"{frame}: image size differs from the cached detections")
        yield image, Boxes(boxes[offsets[i]:offsets[i + 1]], shape)
