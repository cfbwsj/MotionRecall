import argparse
from pathlib import Path

from .baseline import track
from .dataset import read_split
from .evaluation import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="MotionRecall · DanceTrack baseline")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "track", "eval"):
        command = commands.add_parser(name)
        command.add_argument("split", type=Path, help="DanceTrack split directory")
        if name != "inspect":
            command.add_argument("--tracker", choices=("bytetrack", "botsort"), default="bytetrack")
            command.add_argument("--output", type=Path, default=Path("runs"))
        if name == "track":
            command.add_argument("--weights", default="yolo11n.pt")
            command.add_argument("--device", default="cpu", help="cpu or CUDA device index")
    args = parser.parse_args()
    sequences = read_split(args.split)
    if args.command == "inspect":
        for sequence in sequences:
            print(f"{sequence.name}\t{len(sequence.frames)} frames")
        return
    output = args.output / args.split.resolve().name
    if args.command == "eval":
        evaluate(args.split, sequences, output, args.tracker)
        return
    for sequence in sequences:
        path = output / args.tracker / "data" / f"{sequence.name}.txt"
        track(sequence, args.tracker, args.weights, args.device, path)
        print(path)


if __name__ == "__main__":
    main()
