from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

DEFAULT_INSTRUCTION = "You are a helpful assistant.<|endofprompt|>"


@contextmanager
def local_wetext_snapshot(path):
    """Bind the official normalizers to the declared local FST snapshot while loading."""
    from wetext import wetext

    root = Path(path).resolve()
    for language in ("zh", "en"):
        for role in ("tagger", "verbalizer"):
            if not (root / language / "tn" / (role + ".fst")).is_file():
                raise ValueError("Incomplete WeText snapshot: " + str(root))
    original = wetext.snapshot_download
    wetext.snapshot_download = lambda *args, **kwargs: str(root)
    try:
        yield
    finally:
        wetext.snapshot_download = original
