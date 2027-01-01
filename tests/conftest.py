"""Test configuration.

Puts ``src/`` and ``tools/`` on the path so the suite runs from a checkout
without installing, and provides the synthetic-recording fixtures the
pure-compute tests use. ``tools/`` is there for ``doctor``, which checks the
environment rather than running the pipeline and so lives outside the package.

Nothing here needs a GPU, Kilosort, SpikeInterface or real recordings -- that is
the point. These tests cover the layer that must be correct before any rig time
is spent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "tools"))


@pytest.fixture(autouse=True)
def _own_numba_cache(monkeypatch):
    """The verbs set NUMBA_CACHE_DIR for the process; each test starts and ends without."""
    monkeypatch.setenv("NUMBA_CACHE_DIR", "")
    monkeypatch.delenv("NUMBA_CACHE_DIR")
    config = sys.modules.get("numba.core.config")
    if config is not None:
        monkeypatch.setattr(config, "CACHE_DIR", config.CACHE_DIR)


@pytest.fixture
def fs() -> float:
    return 30000.0


def square_wave(
    duration_s: float,
    fs: float,
    period_s: float = 1.0,
    duty: float = 0.5,
    phase_s: float = 0.0,
) -> np.ndarray:
    """A 0/1 square wave, first rising edge at ``phase_s``.

    Built in integer samples rather than by comparing floating-point times: at
    30 kHz, ``i / fs`` lands just below an exact period boundary often enough to
    shift an edge by one sample, which would make edge tests flaky for reasons
    that have nothing to do with the detector.
    """
    n = int(round(duration_s * fs))
    period = int(round(period_s * fs))
    high = int(round(period * duty))
    phase = int(round(phase_s * fs))
    index = np.arange(n)
    wave = (((index - phase) % period) < high).astype(np.uint8)
    wave[index < phase] = 0
    return wave


def _imec_meta(n_chan: int, n_sites: int) -> str:
    """A meta whose ~snsGeomMap has ``n_sites`` entries, so probes differ visibly."""
    sites = "".join(f"(0:{27 + 5 * i}:{20 * i}:1)" for i in range(n_sites))
    return (
        f"nSavedChans={n_chan}\n"
        "imSampRate=30000\n"
        "typeThis=imec\n"
        "fileSizeBytes=0\n"
        f"snsApLfSy={n_chan - 1},0,1\n"
        "imAiRangeMax=0.6\n"
        "imMaxInt=512\n"
        f"~snsGeomMap=(NP1000,1,0,70){sites}\n"
    )


def spikeglx_run(
    root: Path,
    run_name: str = "run",
    gate: int = 0,
    trigger: int = 0,
    probes: tuple[int, ...] = (0,),
    phases: dict[int, float] | None = None,
    sites: dict[int, int] | None = None,
    duration_s: float = 5.0,
    n_chan: int = 8,
    obx_phase: float | None = None,
) -> dict[int, Path]:
    """A SpikeGLX run folder holding one AP binary + ``.meta`` per probe.

    Each probe gets its own SY-bit-6 phase and its own site count, so a test can
    tell *which* probe's files were read -- which is the whole question once two
    sessions point into the same run.

    Returns ``{probe index: AP binary}``. A session names the binary, so that is
    what a caller needs; the run folder around it is what ``run_layout`` reads
    back to drive CatGT.

    ``obx_phase`` also writes the run's OneBox file -- XA0, XA1, SY -- whose SY
    bit 6 carries the same 1 Hz wave, first edge at that phase.
    """
    fs = 30000.0
    gate_dir = Path(root) / f"{run_name}_g{gate}"
    built: dict[int, Path] = {}
    for probe in probes:
        probe_dir = gate_dir / f"{run_name}_g{gate}_imec{probe}"
        probe_dir.mkdir(parents=True, exist_ok=True)

        data = np.zeros((int(duration_s * fs), n_chan), dtype=np.int16)
        wave = square_wave(duration_s, fs, period_s=1.0, phase_s=(phases or {}).get(probe, 0.25))
        data[: wave.size, -1] = (wave.astype(np.uint16) << 6).astype(np.int16)

        bin_path = probe_dir / f"{run_name}_g{gate}_t{trigger}.imec{probe}.ap.bin"
        bin_path.write_bytes(data.tobytes())
        bin_path.with_suffix(".meta").write_text(
            _imec_meta(n_chan, (sites or {}).get(probe, 4)), encoding="utf-8"
        )
        built[probe] = bin_path

    if obx_phase is not None:
        data = np.zeros((int(duration_s * fs), 3), dtype=np.int16)
        wave = square_wave(duration_s, fs, period_s=1.0, phase_s=obx_phase)
        data[: wave.size, -1] = (wave.astype(np.uint16) << 6).astype(np.int16)
        obx_path = gate_dir / f"{run_name}_g{gate}_t{trigger}.obx0.obx.bin"
        obx_path.write_bytes(data.tobytes())
        obx_path.with_suffix(".meta").write_text(
            "nSavedChans=3\nobSampRate=30000\ntypeThis=obx\nsnsXaDwSy=2,0,1\n"
            "obAiRangeMax=5\nobMaxInt=32768\n",
            encoding="utf-8",
        )
    return built


def record_edge_rate(folder, fs: float = 30_000.0) -> None:
    """What extract_sync writes beside hand-planted Neuropixels edges: their AP rate."""
    import json

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "npx_edges_rate.json").write_text(json.dumps({"ap_fs": float(fs)}))


def coded_burst_times(
    n_bursts: int,
    interval_s: float = 14.0,
    pulses_per_burst: int = 8,
    intra_gap_s: float = 0.02,
    start_s: float = 0.0,
    coded: bool = True,
) -> np.ndarray:
    """Pulse times for the repeating dense burst, like the Blackrock DO1 signal.

    With ``coded=True`` each burst gets its own intra-burst interval pattern,
    which is what makes the real signal unambiguous. ``coded=False`` produces a
    perfectly periodic train -- useful for testing that the ambiguous case is
    handled honestly rather than guessed at.
    """
    rng = np.random.default_rng(12345)
    times: list[float] = []
    for i in range(n_bursts):
        onset = start_s + i * interval_s
        if coded:
            gaps = intra_gap_s * (1.0 + rng.uniform(0.0, 1.0, pulses_per_burst - 1))
        else:
            gaps = np.full(pulses_per_burst - 1, intra_gap_s)
        times.append(onset)
        times.extend(onset + np.cumsum(gaps))
    return np.sort(np.asarray(times, dtype=np.float64))


@pytest.fixture
def burst_times() -> np.ndarray:
    return coded_burst_times(20)


@pytest.fixture
def kilosort_results(tmp_path) -> Path:
    """A minimal, self-consistent Kilosort4 results folder.

    Three units with known spike counts, plus templates whose peak channel is
    known, so the export layer can be checked against exact expected values.
    """
    results_dir = tmp_path / "kilosort4"
    results_dir.mkdir()

    rng = np.random.default_rng(0)
    fs = 30000.0
    counts = {0: 500, 1: 300, 2: 120}

    samples, clusters = [], []
    for unit_id, count in counts.items():
        # Regular firing plus jitter, so ISIs are well defined and non-degenerate.
        times = np.cumsum(rng.uniform(0.02, 0.08, size=count)) + 0.5 * unit_id
        samples.append(np.rint(times * fs).astype(np.int64))
        clusters.append(np.full(count, unit_id, dtype=np.int32))

    spike_samples = np.concatenate(samples)
    spike_clusters = np.concatenate(clusters)
    order = np.argsort(spike_samples)
    spike_samples, spike_clusters = spike_samples[order], spike_clusters[order]

    n_units, n_time, n_chan = 3, 61, 8
    templates = np.zeros((n_units, n_time, n_chan), dtype=np.float32)
    peak_channels = [2, 5, 7]
    trough = np.zeros(n_time, dtype=np.float32)
    trough[25:35] = -np.hanning(10)
    trough[35:45] = 0.4 * np.hanning(10)
    for unit_id, channel in enumerate(peak_channels):
        templates[unit_id, :, channel] = trough * (unit_id + 1)

    np.save(results_dir / "spike_times.npy", spike_samples)
    np.save(results_dir / "spike_clusters.npy", spike_clusters)
    np.save(results_dir / "spike_templates.npy", spike_clusters.astype(np.int32))
    np.save(results_dir / "amplitudes.npy", rng.normal(50, 5, size=spike_samples.size))
    np.save(results_dir / "templates.npy", templates)
    np.save(results_dir / "channel_map.npy", np.arange(n_chan, dtype=np.int32))

    # Sites in one column 20 um apart. Each template spans four channels with its
    # peak first, and its spikes' first PC sits on the peak alone, so every spike
    # is placed exactly on its peak channel.
    np.save(
        results_dir / "channel_positions.npy",
        np.column_stack([np.zeros(n_chan), 20.0 * np.arange(n_chan)]).astype(np.float32),
    )
    feature_ind = np.array(
        [[c, (c + 1) % n_chan, (c + 2) % n_chan, (c + 3) % n_chan] for c in peak_channels],
        dtype=np.int32,
    )
    np.save(results_dir / "pc_feature_ind.npy", feature_ind)
    features = np.zeros((spike_samples.size, 3, 4), dtype=np.float32)
    features[:, 0, 0] = rng.normal(10, 1, size=spike_samples.size)
    np.save(results_dir / "pc_features.npy", features)
    # Kilosort 4's own per-spike positions: each spike on its unit's peak channel.
    sites = np.column_stack([np.zeros(n_chan), 20.0 * np.arange(n_chan)])
    np.save(results_dir / "spike_positions.npy",
            sites[np.asarray(peak_channels)[spike_clusters]].astype(np.float32))

    (results_dir / "params.py").write_text(
        "dat_path = 'recording.bin'\n"
        "n_channels_dat = 8\n"
        "dtype = 'int16'\n"
        "offset = 0\n"
        f"sample_rate = {fs}\n"
        "hp_filtered = False\n",
        encoding="utf-8",
    )
    (results_dir / "cluster_KSLabel.tsv").write_text(
        "cluster_id\tKSLabel\n0\tgood\n1\tmua\n2\tgood\n", encoding="utf-8"
    )
    return results_dir
