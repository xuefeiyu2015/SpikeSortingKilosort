"""Give numba a cache folder it can write to, before anything imports it.

SpikeInterface compiles functions with ``cache=True``, and by default numba
caches them inside the package. It first tests that folder with a temporary
file. In an env the user cannot write to -- one an admin installed under
``C:/ProgramData`` -- Windows refuses the file, Python's ``tempfile`` takes that
for a name already in use, and tries again up to 2**31 times: the import never
returns. ``NUMBA_CACHE_DIR`` is the folder numba looks at before that one.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

__all__ = ["use_cache_dir"]

log = logging.getLogger("spikesorting")


def use_cache_dir(cache_dir: str | Path | None) -> None:
    """Point numba at ``<cache_dir>/numba``, unless ``NUMBA_CACHE_DIR`` is set.

    Does nothing without a ``cache_dir``, or with one that is not an absolute
    path here (``D:/...`` read on a Mac).
    """
    if os.environ.get("NUMBA_CACHE_DIR") or cache_dir is None:
        return
    folder = Path(cache_dir) / "numba"
    if not folder.is_absolute():
        return

    # Not tempfile: it is what loops on a folder that refuses.
    probe = folder / f"write_test_{os.getpid()}"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        os.close(os.open(probe, os.O_CREAT | os.O_WRONLY))
        probe.unlink()
    except OSError as error:
        log.warning(
            "cannot write numba's cache to %s (%s). If this env is read-only, importing "
            "SpikeInterface can hang on Windows: set NUMBA_CACHE_DIR to a folder you can "
            "write to", folder, error,
        )
        return

    os.environ["NUMBA_CACHE_DIR"] = str(folder)
    # numba reads the variable once, when it is imported.
    config = sys.modules.get("numba.core.config")
    if config is not None:
        config.CACHE_DIR = str(folder)
