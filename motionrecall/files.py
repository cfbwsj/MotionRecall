from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def atomic_open(path: Path, mode: str, **kwargs):
    """Publish an output only after the complete file has been closed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(mode, dir=path.parent, delete=False, **kwargs)
    pending = Path(tmp.name)
    try:
        with tmp:
            yield tmp
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
