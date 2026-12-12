"""Compare serial and overlapped CLIP-ReID updates, with identical online detection settings."""
import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from ultralytics import YOLO

from motionrecall.association import ParallelMotion, make_tracker
from motionrecall.dataset import read_split
from motionrecall.detections import read_frame
from motionrecall.files import atomic_open
from motionrecall.reid import ClipReID


class TimedEncoder:
    def __init__(self, encoder):
        self.encoder = encoder

    def __call__(self, image, boxes):
        start = perf_counter()
        features = self.encoder(image, boxes)
        self.seconds = perf_counter() - start
        return features


def measure(paths, detector, encoder, device, parallel):
    tracker = make_tracker("botsort-clipreid", encoder, adaptive=True, memory=True)
    digest = hashlib.sha256()
    times = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        if parallel:
            tracker.gmc = ParallelMotion(tracker.gmc, pool)
        for path in paths:
            image = read_frame(path)
            start = perf_counter()
            result, = detector.predict(image, classes=[0], conf=0.1, device=device,
                                       verbose=False, imgsz=640)
            boxes = result.boxes.cpu().numpy()
            detected = perf_counter()
            rows = tracker.update(boxes, image)
            end = perf_counter()
            times.append((detected - start, encoder.seconds, end - detected - encoder.seconds, end - start))
            digest.update(np.asarray(rows.shape, dtype=np.int64).tobytes())
            digest.update(rows.tobytes())
    return np.mean(times, axis=0) * 1000, digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=Path("data/DanceTrack/val"))
    parser.add_argument("--sequence", default="dancetrack0043")
    parser.add_argument("--weights", default="data/yolo11n.pt")
    parser.add_argument("--reid-weights", type=Path, default=Path("data/clipreid_market1501.pth"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("runs/week5/profile.csv"))
    args = parser.parse_args()
    sequences = {s.name: s for s in read_split(args.split)}
    paths = sequences[args.sequence].frames
    detector = YOLO(args.weights)
    encoder = TimedEncoder(ClipReID(args.reid_weights, args.device))
    for parallel in (False, True):
        measure(paths[:8], detector, encoder, args.device, parallel)
    records = []
    for number, parallel in enumerate((False, True, True, False), 1):
        times, digest = measure(paths, detector, encoder, args.device, parallel)
        mode = "parallel" if parallel else "serial"
        records.append([args.sequence, number, mode, len(paths), *[f"{v:.4f}" for v in times],
                        f"{1000 / times[-1]:.3f}", digest])
        print(mode, times, digest[:10], flush=True)
    with atomic_open(args.output, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["sequence", "run", "mode", "frames", "detector_ms", "reid_ms",
                         "association_and_motion_wait_ms", "total_ms", "fps", "tracks_sha256"])
        writer.writerows(records)
    if len({r[-1] for r in records}) != 1:
        raise RuntimeError("Track outputs differ across runs. Inspect the recorded hashes.")


if __name__ == "__main__":
    main()
