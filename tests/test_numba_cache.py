"""numba's cache must go somewhere writable.

In an env the user cannot write to, numba's own check never returns on Windows:
importing SpikeInterface hung a finished sort for days.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import spikesorting as ss
from spikesorting import _numba_cache, pipeline


def test_numba_is_pointed_at_the_machines_cache_dir(tmp_path):
    _numba_cache.use_cache_dir(tmp_path / "cache")
    assert os.environ["NUMBA_CACHE_DIR"] == str(tmp_path / "cache" / "numba")
    assert list((tmp_path / "cache" / "numba").iterdir()) == []  # the write test is gone


def test_a_folder_the_user_chose_is_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("NUMBA_CACHE_DIR", "/theirs")
    _numba_cache.use_cache_dir(tmp_path / "cache")
    assert os.environ["NUMBA_CACHE_DIR"] == "/theirs"
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize("cache_dir", [None, Path("relative/cache")])
def test_no_usable_cache_dir_changes_nothing(tmp_path, monkeypatch, cache_dir):
    """A relative one is another platform's path: ``D:/...`` read on a Mac."""
    monkeypatch.chdir(tmp_path)
    _numba_cache.use_cache_dir(cache_dir)
    assert "NUMBA_CACHE_DIR" not in os.environ
    assert list(tmp_path.iterdir()) == []


def test_an_unwritable_cache_dir_is_reported_not_used(tmp_path, monkeypatch, caplog):
    def refuse(*args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr(_numba_cache.os, "open", refuse)
    _numba_cache.use_cache_dir(tmp_path)
    assert "NUMBA_CACHE_DIR" not in os.environ
    assert "NUMBA_CACHE_DIR" in caplog.text


def test_a_numba_already_imported_is_told_too(tmp_path, monkeypatch):
    """It reads the variable once, on import; a notebook may have done that."""
    config = SimpleNamespace(CACHE_DIR="")
    monkeypatch.setitem(sys.modules, "numba.core.config", config)
    _numba_cache.use_cache_dir(tmp_path)
    assert config.CACHE_DIR == str(tmp_path / "numba")


def test_numba_really_caches_there(tmp_path):
    pytest.importorskip("numba")
    code = (
        "import sys; from pathlib import Path\n"
        "from spikesorting._numba_cache import use_cache_dir\n"
        "use_cache_dir(Path(sys.argv[1]))\n"
        "import numba, textwrap\n"
        "f = numba.njit(cache=True)(textwrap.dedent)\n"
        "print(f._cache.cache_path)\n"
    )
    src = str(Path(ss.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": src}
    out = subprocess.run([sys.executable, "-c", code, str(tmp_path)], env=env,
                         capture_output=True, text=True, check=True).stdout
    assert Path(out.strip()).is_relative_to(tmp_path / "numba")


@pytest.mark.parametrize("verb", [
    "preprocess", "exam_sync", "sort_with_kilosort", "propose_merges", "extract_sync",
    "export_waveforms", "export_results",
])
def test_every_verb_that_loads_numba_sets_it_first(monkeypatch, verb):
    class Reached(Exception):
        pass

    def stop(cache_dir):
        raise Reached(cache_dir)

    monkeypatch.setattr(pipeline._numba_cache, "use_cache_dir", stop)
    with pytest.raises(Reached, match="/fast"):
        getattr(ss, verb)(SimpleNamespace(cache_dir="/fast"), "neuropixels")
