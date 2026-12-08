from configparser import ConfigParser
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Sequence:
    name: str
    frames: tuple[Path, ...]


def read_split(root: Path) -> list[Sequence]:
    """Read a DanceTrack split and check frame continuity before inference."""
    sequences = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        image_dir = folder / "img1"
        paths = [p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        frames = tuple(sorted(paths, key=lambda p: int(p.stem)))
        if not frames or any(int(p.stem) != i for i, p in enumerate(frames, 1)):
            raise ValueError(f"{image_dir}: expected consecutive frames starting at 1")
        metadata = folder / "seqinfo.ini"
        if metadata.is_file():
            config = ConfigParser()
            config.read(metadata, encoding="utf-8-sig")
            if config.getint("Sequence", "seqLength") != len(frames):
                raise ValueError(f"{folder}: frame count differs from seqinfo.ini")
        sequences.append(Sequence(folder.name, frames))
    if not sequences:
        raise ValueError(f"{root}: no sequences found")
    return sequences
