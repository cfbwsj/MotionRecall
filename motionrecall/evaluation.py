from pathlib import Path

from .dataset import Sequence


def evaluate(split: Path, sequences: list[Sequence], output: Path, tracker: str) -> None:
    import trackeval

    dataset = trackeval.datasets.MotChallenge2DBox({
        "BENCHMARK": "DanceTrack",
        "GT_FOLDER": str(split),
        "TRACKERS_FOLDER": str(output),
        "TRACKERS_TO_EVAL": [tracker],
        "SKIP_SPLIT_FOL": True,
        "SEQ_INFO": {s.name: len(s.frames) for s in sequences},
        "DO_PREPROC": False,  # DanceTrack contains only annotated dancers.
    })
    evaluator = trackeval.Evaluator({"BREAK_ON_ERROR": True, "PLOT_CURVES": False})
    metrics = trackeval.metrics
    evaluator.evaluate([dataset], [metrics.HOTA(), metrics.CLEAR(), metrics.Identity()])
