"""Compute appearance vectors and camera motion once for matched tracking runs."""
import argparse
import hashlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from ultralytics.trackers.utils.gmc import GMC

from motionrecall.dataset import read_split
from motionrecall.detections import read_frame, replay
from motionrecall.files import atomic_open
from motionrecall.reid import ClipReID


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prefetched(paths):
    """Keep a bounded queue and yield frames in sequence order."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = deque()
        for path in paths:
            pending.append(pool.submit(read_frame, path))
            if len(pending) >= 4:
                yield pending.popleft().result()
        for job in pending:
            yield job.result()


def prepare(sequence, detections, encoder, output, weights_hash, resume):
    signature = digest(detections)
    if resume and output.exists():
        with np.load(output, allow_pickle=False) as cache:
            if (cache["detections"].item() == signature and cache["weights"].item() == weights_hash
                    and cache["frames"].tolist() == [p.name for p in sequence.frames]):
                print(f"Reusing {output}", flush=True)
                return
    start = perf_counter()
    gmc = GMC(method="sparseOptFlow")
    vectors, warps = [], []
    frames = replay(sequence, detections, need_image=False)
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i, (image, (_, boxes)) in enumerate(zip(prefetched(sequence.frames), frames, strict=True), 1):
            if image.shape[:2] != boxes.orig_shape:
                raise ValueError(f"{sequence.name}: detection size mismatch at frame {i}")
            motion = pool.submit(gmc.apply, image)
            vectors.append(encoder(image, boxes.xyxy))
            warps.append(motion.result())
            if i % 250 == 0:
                print(f"{sequence.name}: {i}/{len(sequence.frames)} in {perf_counter()-start:.1f}s", flush=True)
    with atomic_open(output, "wb") as stream:
        np.savez(stream, vectors=np.concatenate(vectors), warps=warps, detections=signature,
                 weights=weights_hash, frames=[p.name for p in sequence.frames])
    print(f"{output} ({perf_counter()-start:.1f}s)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", type=Path)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/week5/inputs"))
    parser.add_argument("--reid-weights", type=Path, default=Path("data/clipreid_market1501.pth"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true", help="reuse complete caches for unchanged inputs")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    encoder = ClipReID(args.reid_weights, args.device)
    weights_hash = digest(args.reid_weights)
    for sequence in read_split(args.split):
        relative = Path(args.split.resolve().name) / (sequence.name + ".npz")
        prepare(sequence, args.detections / relative, encoder, args.output / relative, weights_hash, args.resume)


if __name__ == "__main__":
    main()
