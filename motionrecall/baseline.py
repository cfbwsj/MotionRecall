from pathlib import Path
from tempfile import NamedTemporaryFile

from .dataset import Sequence


def track(sequence: Sequence, tracker: str, weights: str, device: str, output: Path) -> None:
    from ultralytics import YOLO

    # A new predictor per sequence keeps identities and motion history independent.
    model = YOLO(weights)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with pending.open("w", encoding="utf-8") as stream:
            for index, path in enumerate(sequence.frames, 1):
                result = model.track(
                    str(path), persist=True, tracker=f"{tracker}.yaml", classes=[0],
                    conf=0.1, device=device, verbose=False,
                )[0]
                boxes = result.boxes
                if boxes.id is None:
                    continue
                for identity, xyxy, score in zip(
                    boxes.id.tolist(), boxes.xyxy.tolist(), boxes.conf.tolist()
                ):
                    x, y, right, bottom = xyxy
                    stream.write(
                        f"{index},{int(identity)},{x:.3f},{y:.3f},{right-x:.3f},"
                        f"{bottom-y:.3f},{score:.6f},-1,-1,-1\n"
                    )
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
