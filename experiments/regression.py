"""Rerun the association stage and check each event against the stored trajectories."""
import argparse
import csv
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.ablation import load_frames, replay_variants
from experiments.prepare_ablation import digest
from motionrecall.baseline import VARIANTS
from motionrecall.files import atomic_open
from motionrecall.review import ReviewSet, sequence_clips


def rerun(book, cases, variants, weights_hash):
    sequence = book.sequences[cases[0]["sequence"]]
    cache = sequence.name + ".npz"
    frames = load_frames(sequence, book.paths["detections"] / cache, book.paths["inputs"] / cache, weights_hash)
    stop = max(case["end"] for case in cases)
    with TemporaryDirectory() as tmp:
        replay_variants(sequence, frames[:stop], Path(tmp), variants)
        return sequence_clips(sequence, cases, book.truth(sequence.name), Path(tmp), variants)


def run(book, output):
    weights_hash = digest(book.paths["reid_weights"])
    counts = Counter()
    differences = []
    with atomic_open(output, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["case_id", "gt_id", "before", "frame", "variant", "old_id", "new_id",
                         "outcome", "matches_reference_window"])
        for name, group in book.groups.items():
            clips = rerun(book, group, VARIANTS, weights_hash)
            for case in group:
                key = case["case_id"]
                for label, result in clips[key].items():
                    equal = result == book.clips[key][label]
                    if not equal:
                        differences.append((key, label))
                    writer.writerow([key, case["gt_id"], case["before"], case["frame"], label,
                                     result["old"], result["new"], result["outcome"], int(equal)])
                    counts[label, result["outcome"]] += 1
            print(f"{name}: replayed frames 1-{max(c['end'] for c in group)}", flush=True)
    for label, _, _ in VARIANTS:
        print(label, {state: counts[label, state] for state in ("same", "changed", "missing")})
    if differences:
        raise SystemExit(f"Window differences: {differences}")
    print(f"All {sum(counts.values())} windows match the stored boxes and assignments. Results: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("experiments/week6.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/week6/regression.csv"))
    args = parser.parse_args()
    run(ReviewSet(args.config), args.output)
