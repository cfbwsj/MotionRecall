import argparse
import csv
from pathlib import Path

from . import cases
from .dataset import read_split
from .evaluation import evaluate
from .files import atomic_open


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description="MotionRecall · DanceTrack and MOT17 tracking experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    cases.add_commands(commands, positive)
    view = commands.add_parser("view", help="compare ID switches on a local synchronized timeline")
    view.add_argument("--config", type=Path, default=Path("experiments/week6.json"))
    view.add_argument("--port", type=positive, default=8765)
    view.add_argument("--semantic", action="store_true", help="enable Chinese-CLIP / FAISS search")
    view.add_argument("--device", default="cpu", help="device for semantic search")
    view.add_argument("--rerun", action="store_true", help="allow replay from cached tracking inputs")
    inspect = commands.add_parser("inspect", help="check frame order and sequence length")
    detect = commands.add_parser("detect", help="save shared YOLO detections")
    tracking = commands.add_parser("track", help="write MOT trajectories")
    evaluation = commands.add_parser("eval", help="evaluate trajectories with TrackEval")
    evaluation.add_argument("--benchmark", choices=("DanceTrack", "MOT17"), default="DanceTrack")
    for command in (inspect, detect, tracking, evaluation):
        command.add_argument("split", type=Path, help="directory containing sequence folders")
    for command in (tracking, evaluation):
        command.add_argument("--tracker", choices=("bytetrack", "botsort", "botsort-clipreid"),
                             default="bytetrack")
        command.add_argument("--output", type=Path, default=Path("runs"))
        command.add_argument("--adaptive", action="store_true", help="use quality-dependent appearance weights")
        command.add_argument("--memory", action="store_true", help="use a filtered per-track feature bank")
    for command in (detect, tracking):
        command.add_argument("--weights", default="yolo11n.pt")
        command.add_argument("--device", default="cpu", help="cpu or CUDA device index")
    detect.add_argument("--output", type=Path, default=Path("runs/detections"))
    detect.add_argument("--batch-size", type=positive, default=1)
    tracking.add_argument("--detections", type=Path, help="output root from the detect command")
    tracking.add_argument("--reid-weights", type=Path, help="official CLIP-ReID ViT-B/16 checkpoint")
    tracking.add_argument("--reid-batch-size", type=positive, help="maximum crops per batch (default 16)")
    tracking.add_argument("--appearance-weight", type=float, help="cosine cost weight (default 0.5)")
    tracking.add_argument("--parallel-motion", action="store_true", help="overlap sparse optical flow with CLIP-ReID")
    args = parser.parse_args()
    if args.command == "view":
        from .viewer import serve
        serve(args)
        return
    if args.command == "cases":
        cases.run(args)
        return
    if args.command in ("track", "eval"):
        if (args.adaptive or args.memory) and args.tracker != "botsort-clipreid":
            parser.error("--adaptive and --memory require --tracker botsort-clipreid")
        variant = args.tracker + ("-adaptive" if args.adaptive else "") + ("-memory" if args.memory else "")
    sequences = read_split(args.split)
    if args.command == "inspect":
        for sequence in sequences:
            print(f"{sequence.name}\t{len(sequence.frames)} frames")
        return
    split_name = args.split.resolve().name
    output = args.output / split_name
    if args.command == "detect":
        from ultralytics import YOLO
        from .detections import save_detections
        model = YOLO(args.weights)
        for sequence in sequences:
            path = output / f"{sequence.name}.npz"
            seconds = save_detections(sequence, model, args.device, args.batch_size, path)
            print(f"{path} ({seconds:.2f}s)", flush=True)
        return
    if args.command == "eval":
        evaluate(args.split, sequences, output, variant, args.benchmark)
        return

    from .baseline import track
    extractor = None
    appearance_weight = 0.5 if args.appearance_weight is None else args.appearance_weight
    if args.tracker == "botsort-clipreid":
        if not args.reid_weights or not args.reid_weights.is_file():
            parser.error("botsort-clipreid needs an existing --reid-weights file")
        if not 0 <= appearance_weight <= 1:
            parser.error("--appearance-weight must be in [0, 1]")
        from .reid import ClipReID
        extractor = ClipReID(args.reid_weights, args.device, args.reid_batch_size or 16)
    elif args.reid_weights or args.appearance_weight is not None or args.reid_batch_size or args.parallel_motion:
        parser.error("ReID options require --tracker botsort-clipreid")
    track_dir = output / variant
    timings = []
    for sequence in sequences:
        path = track_dir / "data" / f"{sequence.name}.txt"
        cache = args.detections / split_name / f"{sequence.name}.npz" if args.detections else None
        seconds = track(sequence, args.tracker, args.weights, args.device, path, cache=cache,
                        extractor=extractor, appearance_weight=appearance_weight,
                        adaptive=args.adaptive, memory=args.memory, parallel_motion=args.parallel_motion)
        timings.append((sequence.name, len(sequence.frames), f"{seconds:.6f}"))
        print(f"{path} ({seconds:.2f}s tracker)", flush=True)
    with atomic_open(track_dir / "timing.csv", "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sequence", "frames", "tracker_seconds"))
        writer.writerows(timings)


if __name__ == "__main__":
    main()
