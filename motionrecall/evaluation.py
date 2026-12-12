from pathlib import Path

from .dataset import Sequence


def tracking_dataset(split: Path, sequences: list[Sequence], output: Path,
                     trackers: list[str], benchmark: str):
    import trackeval

    if benchmark not in ("DanceTrack", "MOT17"):
        raise ValueError(f"Unknown benchmark: {benchmark}")
    return trackeval.datasets.MotChallenge2DBox({
        "BENCHMARK": benchmark,
        "GT_FOLDER": str(split),
        "TRACKERS_FOLDER": str(output),
        "TRACKERS_TO_EVAL": trackers,
        "SKIP_SPLIT_FOL": True,
        "SEQ_INFO": {s.name: len(s.frames) for s in sequences},
        "DO_PREPROC": benchmark == "MOT17",
        "PRINT_CONFIG": False,
    })


def evaluate(split: Path, sequences: list[Sequence], output: Path, tracker: str,
             benchmark: str = "DanceTrack") -> None:
    import trackeval

    dataset = tracking_dataset(split, sequences, output, [tracker], benchmark)
    evaluator = trackeval.Evaluator({"BREAK_ON_ERROR": True, "PLOT_CURVES": False})
    metrics = trackeval.metrics
    evaluator.evaluate([dataset], [metrics.HOTA(), metrics.CLEAR(), metrics.Identity()])
