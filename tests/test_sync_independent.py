"""Independent synchronization checks: behavioural channels recorded on both systems.

The .ns2 copy is filtered before Blackrock stores it, so it sits a constant few
ms late. That must read as an *offset* and pass; only a residual that changes
across the session -- a rate error -- may read as DRIFT.
"""

from __future__ import annotations

import json

from pathlib import Path

import numpy as np
import pytest

from spikesorting import pipeline
from spikesorting._io import analog, blackrock, matlab, spikeglx
from spikesorting._sync import compare

OBX_FS, BR_FS = 3000.0, 1000.0
DURATION = 300.0
T0 = 1_520_000_000.0                       # NSP clock origin
M, C = 1.0 + 40e-6, T0 + 0.5               # OneBox -> NSP, the truth
BR_PERIOD = 1.0 / 999.99                   # the .ns2's measured rate
FILTER_DELAY = 0.002                       # Blackrock's copy arrives 2 ms late


# ---------------------------------------------------------------------------
# Pure pieces
# ---------------------------------------------------------------------------


def test_a_constant_offset_is_not_drift_and_a_rate_error_is():
    t = np.linspace(0.0, 3600.0, 200)
    still = compare.offset_and_drift(t, np.full(t.size, -0.002))
    assert still["median_offset_ms"] == pytest.approx(-2.0)
    assert still["drift_ms"] == pytest.approx(0.0, abs=1e-9)

    sliding = compare.offset_and_drift(t, -0.002 + 20e-6 * t)   # 20 ppm
    assert sliding["drift_ms"] == pytest.approx(72.0, rel=1e-6)
    assert sliding["drift_ppm"] == pytest.approx(20.0, rel=1e-6)
    with pytest.raises(ValueError):
        compare.offset_and_drift(t[:2], t[:2])


@pytest.mark.parametrize("true_ms", [0.0, 3.4, -7.1, 12.5])
def test_the_xcorr_lag_has_the_event_sign_and_sub_sample_accuracy(true_ms):
    t = np.arange(0.0, 10.0, 1 / BR_FS)
    sig = np.cumsum(np.random.default_rng(1).normal(size=t.size))
    later = np.interp(t - true_ms / 1e3, t, sig)            # "other" is later
    lag, corr = compare.xcorr_lag(sig, later, BR_FS, 0.02)
    assert lag * 1e3 == pytest.approx(true_ms, abs=0.15)
    assert corr > 0.99
    assert compare.xcorr_lag(sig, np.zeros_like(sig), BR_FS, 0.02)[1] == 0.0


# ---------------------------------------------------------------------------
# Position, never id
# ---------------------------------------------------------------------------


def _ext_header(rows):
    """neo's per-channel NSx header, cut to ``(electrode_id, connector, pin)``."""
    return np.array(rows, dtype=[
        ("electrode_id", "u2"), ("physical_connector", "u1"), ("connector_pin", "u1")])


class _Reader:
    """The BlackrockRawIO calls a channel lookup and a chunk read make."""

    def __init__(self, columns: dict[str, np.ndarray], ids: list[str], fs: float, t0: float):
        self.columns, self.fs, self.t0 = columns, fs, t0
        self.header = {
            "signal_channels": np.array(
                [(i, f"ainp{k + 1}", "2") for k, i in enumerate(ids)],
                dtype=[("id", "U8"), ("name", "U16"), ("stream_id", "U4")],
            ),
            "signal_streams": np.array([("nsx2", "2")], dtype=[("name", "U8"), ("id", "U4")]),
        }
        self._nsx_ext_header = {2: _ext_header(
            [(int(i), 9, k + 1) for k, i in enumerate(ids)])}
        self.n = next(iter(columns.values())).size

    def segment_count(self, block_index=0):
        return 1

    def get_signal_sampling_rate(self, stream_index=0):
        return self.fs

    def get_signal_size(self, block_index, seg_index, stream_index):
        return self.n

    def get_signal_t_start(self, block_index, seg_index, stream_index):
        return self.t0

    def get_analogsignal_chunk(self, block_index, seg_index, i_start, i_stop,
                               stream_index, channel_ids):
        return self.columns[channel_ids[0]][i_start:i_stop].reshape(-1, 1)

    def rescale_signal_raw_to_float(self, raw, dtype, stream_index, channel_ids):
        return raw.astype(dtype)


def _nsx(channels):
    """A reader over ``(id, name, connector, pin)`` rows, as an NSx header lists them."""
    ids = [str(row[0]) for row in channels]
    reader = _Reader({i: np.zeros(10) for i in ids}, ids, BR_FS, 0.0)
    reader.header["signal_channels"]["name"] = [row[1] for row in channels]
    reader._nsx_ext_header = {2: _ext_header(
        [(row[0], row[2], row[3]) for row in channels])}
    return reader


@pytest.mark.parametrize("before", [16, 32, 128])
def test_an_analog_input_is_found_by_its_pin_whatever_id_the_nsp_gave_it(before):
    # ainp7 and ainp8 as three of the lab's own setups number them.
    reader = _nsx([(before + 7, "ainp7", 9, 7), (before + 8, "ainp8", 9, 8)])
    assert blackrock.stream_for_analog_input(reader, 7).channel_id == str(before + 7)
    assert blackrock.stream_for_analog_input(reader, 8).channel_name == "ainp8"


def test_a_renamed_input_is_still_found_by_its_pin():
    reader = _nsx([(17, "EyeX", 9, 1), (18, "EyeY", 9, 2), (19, "Pupil", 9, 3)])
    stream = blackrock.stream_for_analog_input(reader, 3)
    assert (stream.channel_id, stream.channel_name) == ("19", "Pupil")


def test_an_input_switched_off_does_not_shift_the_others():
    # The .ns2 saves ainp1, ainp3, ainp4 (ainp2 off): photodiode on ainp4 is the
    # third channel in the file, and a position would have read pupil instead.
    reader = _nsx([(33, "ainp1", 9, 1), (35, "ainp3", 9, 3), (36, "ainp4", 9, 4)])
    stream = blackrock.stream_for_analog_input(reader, 4)
    assert (stream.channel_id, stream.channel_name) == ("36", "ainp4")


def test_an_electrode_on_the_same_pin_is_not_an_analog_input():
    # Every bank numbers its pins from 1, so the connector has to match too.
    reader = _nsx([(4, "chan4", 1, 4), (36, "ainp4", 9, 4)])
    assert blackrock.stream_for_analog_input(reader, 4).channel_id == "36"
    with pytest.raises(KeyError, match="ainp4 is not in this file"):
        blackrock.stream_for_analog_input(_nsx([(4, "chan4", 1, 4)]), 4)


def test_an_input_the_file_did_not_save_stops_and_lists_what_it_has():
    reader = _nsx([(39, "ainp7", 9, 7), (40, "ainp8", 9, 8)])
    with pytest.raises(KeyError, match=r"ainp1 is not in this file.*39 \(ainp7"):
        blackrock.stream_for_analog_input(reader, 1)


def test_a_name_that_contradicts_the_pin_stops():
    reader = _nsx([(39, "ainp8", 9, 7)])
    with pytest.raises(KeyError, match="named ainp8"):
        blackrock.stream_for_analog_input(reader, 7)


def test_a_header_without_pins_is_read_by_exact_name_only():
    # Spec 2.1 lists electrode IDs and nothing about connectors.
    reader = _nsx([(39, "ainp7", 9, 7), (40, "sync", 9, 8)])
    reader._nsx_ext_header = {2: np.array([(39,), (40,)], dtype=[("electrode_id", "u2")])}
    assert blackrock.stream_for_analog_input(reader, 7).channel_id == "39"
    with pytest.raises(KeyError, match="ainp8 is not in this file"):
        blackrock.stream_for_analog_input(reader, 8)


# ---------------------------------------------------------------------------
# End to end against synthetic recordings
# ---------------------------------------------------------------------------


def _world():
    """Photodiode and eye as functions of NSP time, shared by both systems."""
    rng = np.random.default_rng(3)
    onsets = T0 + 2.0 + np.cumsum(rng.uniform(1.0, 2.5, 400))
    onsets = onsets[onsets < T0 + DURATION - 5]
    knots = np.arange(T0 - 1.0, T0 + DURATION + 2.0, 0.005)      # 5 ms random walk
    walk = np.cumsum(rng.normal(size=knots.size))

    def signals(tau):
        j = np.searchsorted(onsets, tau) - 1
        pd = (j >= 0) & (tau - onsets[np.clip(j, 0, None)] < 0.3)
        return {"photodiode": pd.astype(float), "eye_x": np.interp(tau, knots, walk)}
    return signals


def _session(tmp_path, stamped_slope):
    """A OneBox analog export on Blackrock time, and Blackrock's .ns2 copy of it."""
    import spikesorting as ss

    signals = _world()
    npx_dir = tmp_path / "run_g0" / "run_g0_imec0"
    npx_dir.mkdir(parents=True)
    (npx_dir / "run_g0_t0.imec0.ap.bin").write_bytes(b"")
    session_file = tmp_path / "s.yaml"
    session_file.write_text(
        f"blackrock_dir: '{tmp_path / 'br'}'\nneuropixels_dir: '{npx_dir}'\n"
        "blackrock:\n  sync_file: '{blackrock_dir}/NSP_001.ns5'\n"
        "  analog_file: '{blackrock_dir}/NSP_001.ns2'\n"
        "  analog_inputs: {eye_x: 1, photodiode: 4}\n"
        "neuropixels:\n  bin_file: '{neuropixels_dir}/run_g0_t0.imec0.ap.bin'\n"
        "  analog_channels: {eye_x: 1, photodiode: 4}\n",
        encoding="utf-8",
    )
    session = ss.load_session_config(session_file, "mac")

    # OneBox: XA0..XA4, XD, SY on its own clock.
    n = int((T0 + DURATION - C) / M * OBX_FS)
    world = signals(M * np.arange(n) / OBX_FS + C)
    data = np.zeros((n, 7), dtype=np.int16)
    data[:, 1] = np.round(world["eye_x"] * 300).astype(np.int16)
    data[:, 4] = np.round(world["photodiode"] * 20000).astype(np.int16)
    obx = tmp_path / "run_g0" / "run_g0_t0.obx0.obx.bin"
    obx.write_bytes(data.tobytes())
    obx.with_suffix(".meta").write_text(
        f"nSavedChans=7\nobSampRate={OBX_FS}\ntypeThis=obx\nsnsXaDwSy=5,1,1\n"
        "obAiRangeMax=5\nobMaxInt=32768\n", encoding="utf-8",
    )
    path = spikeglx.export_onebox_analog(
        obx, session.paths.export_for("neuropixels"),
        named={"eye_x": 1, "photodiode": 4}, burst_row=0,
    )
    matlab.update_mat(path, {"analog": {
        "timebase": "blackrock", "blackrock_slope": stamped_slope, "blackrock_intercept": C,
    }})
    # The check applies the fitted map itself (the export is stamped only once
    # the map is accepted), so the same map goes into time_map.json.
    session.paths.aligned.mkdir(parents=True, exist_ok=True)
    (session.paths.aligned / "time_map.json").write_text(json.dumps({
        "onebox_to_blackrock": {"slope": stamped_slope, "intercept": C},
    }), encoding="utf-8")

    # Blackrock .ns2: its own rate, and the stored copy FILTER_DELAY late.
    nbr = int(DURATION / BR_PERIOD)
    late = signals(T0 + np.arange(nbr) * BR_PERIOD - FILTER_DELAY)
    columns = {"129": late["eye_x"], "130": 0 * late["eye_x"],
               "131": 0 * late["eye_x"], "132": late["photodiode"]}
    reader = _Reader(columns, ["129", "130", "131", "132"], BR_FS, T0)
    return session, reader


def _open_with(reader):
    def fake_open(path, inputs, gap_tolerance_ms=None, tolerance_s=None):
        streams = {name: blackrock.stream_for_analog_input(reader, n)
                   for name, n in inputs.items()}
        time_map = blackrock.NspTimeMap(
            (blackrock.NspSegment(0, reader.n, BR_PERIOD, T0, 0.0),), BR_FS, "3.0", True
        )
        return analog.BlackrockAnalog(Path(path), reader, streams, time_map)
    return fake_open


def test_a_constant_filter_delay_reads_as_offset_and_passes(tmp_path, monkeypatch):
    from spikesorting import pipeline

    session, reader = _session(tmp_path, stamped_slope=M)
    monkeypatch.setattr(analog, "open_blackrock_analog", _open_with(reader))

    checks = {c["channel"]: c for c in pipeline._independent_checks(session)}

    pd, eye = checks["photodiode"], checks["eye_x"]
    assert pd["status"] == eye["status"] == "consistent"
    assert pd["method"].startswith("event onsets") and eye["method"].startswith("cross-corr")
    # OneBox minus Blackrock: Blackrock is late, so negative. The photodiode adds
    # up to one 1 kHz sample of rounding to Blackrock's edges.
    assert -3.1 < pd["median_offset_ms"] < -1.9
    assert eye["median_offset_ms"] == pytest.approx(-2.0, abs=0.3)
    assert abs(pd["drift_ms"]) < 0.3 and abs(eye["drift_ms"]) < 0.3
    assert "ainp4 (id 132" in pd["blackrock"]         # what the input resolved to


def test_a_rate_error_reads_as_drift(tmp_path, monkeypatch):
    from spikesorting import pipeline
    from spikesorting._sync.report import build_sync_report, render_sync_report

    session, reader = _session(tmp_path, stamped_slope=M * (1 + 20e-6))
    monkeypatch.setattr(analog, "open_blackrock_analog", _open_with(reader))

    checks = pipeline._independent_checks(session)

    for check in checks:
        assert check["status"] == "DRIFT"
        # 20 ppm over the ~290 s the events span, OneBox running late by the end.
        assert check["drift_ms"] == pytest.approx(20e-6 * check["span_min"] * 60e3, rel=0.1)

    time_map = {"slope": 1.0, "intercept": 0.0, "drift_ppm": 0.0, "n_points": 10,
                "fit_max_residual_s": 0.0, "burst_clock": "probe",
                "onebox_to_probe": None}
    report = build_sync_report(time_map, None, [], checks=checks)
    assert "WARNING: eye_x, photodiode drift" in report["verdict_note"]
    assert "DRIFT" in render_sync_report(report)


def test_without_the_ns2_keys_there_is_nothing_to_check(tmp_path):
    from spikesorting import pipeline

    session, _ = _session(tmp_path, stamped_slope=M)
    from dataclasses import replace
    bare = replace(session, blackrock=replace(session.blackrock, analog_file=None,
                                              analog_inputs={}))
    assert pipeline._independent_checks(bare) == []


# ---------------------------------------------------------------------------
# No burst: the same channels pick the 1 Hz cycle
# ---------------------------------------------------------------------------


def _plant_1hz_without_burst(session):
    """The OneBox's 1 Hz on every clock; the probe shares the OneBox's crystal."""
    from spikesorting._sync import catgt

    n_obx = int((T0 + DURATION - C) / M * OBX_FS)
    t = 0.25 + np.arange(int(n_obx / OBX_FS) - 1, dtype=np.float64)
    br = M * t + C
    keep = (br > T0 + 0.5) & (br < T0 + DURATION - 0.5)
    for system, files in (
        ("neuropixels", {"npx_1hz": t, "npx_obx_1hz": t, "npx_burst": np.empty(0)}),
        ("blackrock", {"blackrock_1hz": br[keep], "blackrock_burst": np.empty(0)}),
    ):
        folder = session.paths.sync_for(system)
        folder.mkdir(parents=True, exist_ok=True)
        for name, times in files.items():
            catgt.write_edge_file(folder / f"{name}.txt", times)
    from conftest import record_edge_rate
    record_edge_rate(session.paths.sync_for("neuropixels"))


def _remap_with_a_planted_cycle_error(tmp_path, monkeypatch, drop=(), with_session=False):
    import json
    from dataclasses import replace

    import spikesorting as ss
    from spikesorting._sync import burst

    session, reader = _session(tmp_path, stamped_slope=M)
    if drop:
        kept = {k: v for k, v in session.blackrock.analog_inputs.items() if k not in drop}
        session = replace(session, blackrock=replace(session.blackrock, analog_inputs=kept))
    _plant_1hz_without_burst(session)
    monkeypatch.setattr(analog, "open_blackrock_analog", _open_with(reader))
    # The 1 Hz alone lands three cycles off -- what it does when one recording
    # started a few seconds before the other.
    true_offset = C + (M - 1.0) * DURATION / 2
    monkeypatch.setattr(burst, "estimate_offset", lambda *a, **k: true_offset + 3.0)

    result = ss.time_remapping(session, "neuropixels")
    payload = json.loads((session.paths.aligned / "time_map.json").read_text())
    return (result, payload, session) if with_session else (result, payload)


def test_without_a_burst_the_photodiode_picks_the_cycle(tmp_path, monkeypatch):
    result, payload = _remap_with_a_planted_cycle_error(tmp_path, monkeypatch)
    assert payload["cycles_from"] == "photodiode"
    # The fine map is still the 1 Hz fit: exact, not just within a cycle.
    assert result.mapping.intercept == pytest.approx(C, abs=1e-6)
    assert result.mapping.slope == pytest.approx(M, rel=1e-8)
    # ...and the OneBox analog export is stamped, burst or no burst.
    assert payload["onebox_to_blackrock"]["intercept"] == pytest.approx(C, abs=1e-6)


def test_without_a_burst_or_photodiode_the_eye_picks_the_cycle(tmp_path, monkeypatch):
    result, payload = _remap_with_a_planted_cycle_error(tmp_path, monkeypatch, drop=("photodiode",))
    assert payload["cycles_from"] == "eye_x"
    assert result.mapping.intercept == pytest.approx(C, abs=1e-6)


def test_with_nothing_to_pick_the_cycle_the_map_says_so(tmp_path, monkeypatch):
    from spikesorting._sync.report import build_sync_report

    result, payload = _remap_with_a_planted_cycle_error(
        tmp_path, monkeypatch, drop=("photodiode", "eye_x")
    )
    assert payload["cycles_from"] == "1hz_only"
    assert result.mapping.intercept == pytest.approx(C + 3.0, abs=1e-3)   # wrong, and flagged
    report = build_sync_report(payload, None, [])
    assert report["verdict"] == "NOT VALIDATED"
    assert "off by whole seconds" in report["verdict_note"]


def _remap_after(tmp_path, monkeypatch, tamper):
    """Like ``_remap_with_a_planted_cycle_error``, with ``tamper(obx, export)``
    applied to the OneBox file or its analog export before remapping."""
    import json

    import spikesorting as ss
    from spikesorting._sync import burst

    session, reader = _session(tmp_path, stamped_slope=M)
    _plant_1hz_without_burst(session)
    obx = tmp_path / "run_g0" / "run_g0_t0.obx0.obx.bin"
    export = analog.find_onebox_analog(session.paths.export_for("neuropixels"))
    tamper(obx, export)
    monkeypatch.setattr(analog, "open_blackrock_analog", _open_with(reader))
    true_offset = C + (M - 1.0) * DURATION / 2
    monkeypatch.setattr(burst, "estimate_offset", lambda *a, **k: true_offset + 3.0)
    ss.time_remapping(session, "neuropixels")
    return json.loads((session.paths.aligned / "time_map.json").read_text())


def test_an_analog_export_of_a_changed_onebox_file_does_not_pick_the_cycle(
    tmp_path, monkeypatch, caplog
):
    # The export on disk is from the OneBox file as it was; the file has since
    # been replaced. Whatever export_analog says, a stale export must not vote.
    import os

    def replaced(obx, export):
        stat = obx.stat()
        os.utime(obx, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))

    with caplog.at_level("INFO", logger="spikesorting"):
        payload = _remap_after(tmp_path, monkeypatch, replaced)
    assert payload["cycles_from"] == "1hz_only"
    assert "has changed since" in caplog.text


def test_an_analog_export_that_does_not_name_its_source_is_not_used(
    tmp_path, monkeypatch, caplog
):
    # An export written before the source was recorded cannot be vouched for.
    import h5py

    def legacy(obx, export):
        with h5py.File(export, "r+") as handle:
            del handle["analog/source_size"]
            del handle["analog/source_mtime_ns"]

    with caplog.at_level("INFO", logger="spikesorting"):
        payload = _remap_after(tmp_path, monkeypatch, legacy)
    assert payload["cycles_from"] == "1hz_only"
    assert "does not record which file" in caplog.text


def test_the_onebox_source_check_ignores_the_mount_but_not_the_file(tmp_path):
    from dataclasses import replace

    obx = tmp_path / "run_g0_t0.obx0.obx.bin"
    obx.write_bytes(b"\x00" * 14)
    stat = obx.stat()
    exported = analog.OneBoxAnalog(
        path=tmp_path / "x.analog.mat", names=(), index={}, fs=1.0, n_samples=0,
        v_per_digit=np.empty(0), timebase="onebox", slope=np.nan, intercept=np.nan,
        source="Z:\\Monkey A\\run_g0\\run_g0_t0.obx0.obx.bin",       # the rig's mount
        source_size=stat.st_size, source_mtime_ns=stat.st_mtime_ns,
    )
    assert analog.onebox_source_problem(exported, obx) is None
    other = replace(exported, source="Z:/other_g0/other_g0_t0.obx0.obx.bin")
    assert "was written from other_g0_t0" in analog.onebox_source_problem(other, obx)
    smaller = replace(exported, source_size=stat.st_size - 2)
    assert "has changed since" in analog.onebox_source_problem(smaller, obx)


def test_without_a_burst_agreeing_channels_make_the_map_consistent(tmp_path, monkeypatch):
    # The photodiode picks the offset; the eye, never used for it, agrees.
    import json

    import spikesorting as ss

    _, payload, session = _remap_with_a_planted_cycle_error(
        tmp_path, monkeypatch, with_session=True)
    vote = payload["cycle_vote"]
    assert vote["source"] == "photodiode" and vote["shift_s"] == pytest.approx(-3.0)
    assert vote["counted"] == "flashes" and vote["n_support"] > vote["n_runner_up"]
    assert payload["coarse_match_tried"] == [{"channel": "photodiode", "result": "picked"}]

    outcome = ss.validate_remapping(session, figures=False)
    assert outcome.verdict == "CONSISTENT (no burst)"
    assert outcome.passed                       # independent evidence: accepted
    assert json.loads((session.paths.aligned / "validation.json").read_text())["accepted"]
    sync = json.loads((session.paths.export_for("neuropixels") / "sync_report.json").read_text())
    assert sync["verdict"] == "CONSISTENT (no burst)"
    assert "coarse match by photodiode in place of the burst" in sync["verdict_note"]
    text = (session.paths.export_for("neuropixels") / "sync_report.txt").read_text()
    assert "14 s coded burst                 not recorded" in text
    assert "coarse match (photodiode)" in text and "-3.000 s" in text
    assert "Coarse match:        photodiode, shift -3.000 s" in text
    assert "14 s burst: same OneBox clock" not in text


@pytest.mark.parametrize("method, accepted", [("tprime", False), ("linear_fit", True)])
def test_without_a_burst_a_tprime_map_that_cannot_be_checked_is_not_accepted(
        tmp_path, monkeypatch, method, accepted):
    # Photodiode and eye agree, but the spikes went through TPrime and its pairs
    # are gone: agreement with the line does not vouch for TPrime's map. The
    # same session on the line is still accepted.
    import json

    import spikesorting as ss

    _, _, session = _remap_with_a_planted_cycle_error(tmp_path, monkeypatch, with_session=True)
    aligned = session.paths.aligned
    payload = json.loads((aligned / "time_map.json").read_text())
    payload["method"] = method
    (aligned / "time_map.json").write_text(json.dumps(payload))
    (aligned / "npx_1hz_trimmed.txt").unlink()

    outcome = ss.validate_remapping(session, figures=False)
    validation = json.loads((aligned / "validation.json").read_text())
    sync = json.loads((session.paths.export_for("neuropixels") / "sync_report.json").read_text())

    assert outcome.passed is accepted
    assert validation["accepted"] is accepted
    if accepted:
        assert outcome.verdict == sync["verdict"] == "CONSISTENT (no burst)"
    else:
        assert outcome.verdict == sync["verdict"] == "NOT VALIDATED"
        assert validation["map_checked"] == "tprime (could not be checked)"
        assert "cannot be checked" in outcome.reason
        assert "cannot be checked" in sync["verdict_note"]
        text = (session.paths.export_for("neuropixels") / "sync_report.txt").read_text()
        assert "Verdict: NOT VALIDATED" in text


@pytest.mark.parametrize("corrupt, reason", [
    (lambda n: "nan\n" * n, "npx_1hz_trimmed.txt holds non-finite times"),
    (lambda n: "not a number\n", "npx_1hz_trimmed.txt cannot be read"),
])
def test_without_a_burst_corrupt_tprime_pairs_withdraw_an_earlier_acceptance(
        tmp_path, monkeypatch, corrupt, reason):
    # Accepted first, on a valid TPrime map; then the probe's pair file is NaN
    # (equal length, so it still "pairs") or not numbers at all (which used to
    # raise and leave accepted: true on disk). Either way: refused, the reason
    # written down, the photodiode and eye measurements kept.
    import json

    import spikesorting as ss

    _, _, session = _remap_with_a_planted_cycle_error(tmp_path, monkeypatch, with_session=True)
    aligned = session.paths.aligned
    export = session.paths.export_for("neuropixels")
    payload = json.loads((aligned / "time_map.json").read_text())
    payload["method"] = "tprime"
    (aligned / "time_map.json").write_text(json.dumps(payload))
    assert ss.validate_remapping(session, figures=False).passed
    assert json.loads((aligned / "validation.json").read_text())["accepted"] is True

    pair_file = aligned / "npx_1hz_trimmed.txt"
    pair_file.write_text(corrupt(len(pair_file.read_text().split())))
    outcome = ss.validate_remapping(session, figures=False)

    assert not outcome.passed and outcome.verdict == "NOT VALIDATED"
    assert reason in outcome.reason
    validation = json.loads((aligned / "validation.json").read_text())
    assert validation["accepted"] is False
    assert validation["map_checked"] == "tprime (could not be checked)"
    assert reason in validation["reason"]
    sync = json.loads((export / "sync_report.json").read_text())
    assert sync["verdict"] == "NOT VALIDATED" and reason in sync["verdict_note"]
    assert {c["channel"] for c in sync["independent_checks"]} == {"photodiode", "eye_x"}
    text = (export / "sync_report.txt").read_text()
    assert "Verdict: NOT VALIDATED" in text and reason in text


@pytest.mark.parametrize("wander_s, accepted", [(0.0002, True), (0.003, False)])
def test_without_a_burst_a_tprime_map_far_from_the_line_is_not_accepted(
        tmp_path, monkeypatch, wander_s, accepted):
    # The photodiode and eye agree -- through the line. TPrime's map is the
    # line plus each interval's 1 Hz residual; 3 ms of wander puts it 3 ms from
    # what the channels checked, so the spike times are not accepted. The LFP
    # and OneBox exports carry the line, which the channels did check.
    import json

    import spikesorting as ss
    from spikesorting._sync import catgt

    _, _, session = _remap_with_a_planted_cycle_error(tmp_path, monkeypatch, with_session=True)
    aligned = session.paths.aligned
    payload = json.loads((aligned / "time_map.json").read_text())
    payload["method"] = "tprime"
    (aligned / "time_map.json").write_text(json.dumps(payload))
    pair_file = aligned / "npx_1hz_trimmed.txt"
    t = catgt.read_edge_file(pair_file)
    catgt.write_edge_file(pair_file, t + wander_s * np.sin(2 * np.pi * np.arange(t.size) / 200))

    outcome = ss.validate_remapping(session, figures=False)
    validation = json.loads((aligned / "validation.json").read_text())
    sync = json.loads((session.paths.export_for("neuropixels") / "sync_report.json").read_text())

    assert outcome.passed is accepted
    assert validation["accepted"] is accepted
    assert validation["exports_accepted"] is True
    assert validation["map_checked"] == "tprime (against the line)"
    assert validation["tprime_line_gap_s"] == pytest.approx(wander_s, rel=0.05)
    assert ss.pipeline._exports_accepted(session)
    if accepted:
        assert sync["verdict"] == "CONSISTENT (no burst)"
    else:
        assert outcome.verdict == sync["verdict"] == "NOT VALIDATED"
        assert "from the line the channels were compared through" in outcome.reason
        assert "from the line" in sync["verdict_note"]
        assert {c["channel"] for c in sync["independent_checks"]} == {"photodiode", "eye_x"}


def test_without_a_burst_one_tprime_interval_off_the_line_is_caught(tmp_path, monkeypatch):
    # One 1 Hz pair 3 ms off the line. TPrime switches interval at the
    # Blackrock edges, so evaluating its map at the probe edges skips this
    # interval entirely (it read 0 ms); the gap is the largest pair residual.
    import json

    import spikesorting as ss
    from spikesorting._sync import catgt

    _, _, session = _remap_with_a_planted_cycle_error(tmp_path, monkeypatch, with_session=True)
    aligned = session.paths.aligned
    payload = json.loads((aligned / "time_map.json").read_text())
    payload["method"] = "tprime"
    (aligned / "time_map.json").write_text(json.dumps(payload))
    pair_file = aligned / "blackrock_1hz_trimmed.txt"
    br = catgt.read_edge_file(pair_file)
    j = br.size // 2
    br[j] += 0.003                             # this interval: 3 ms off the line
    br[j + 1] -= 1e-5                          # the next probe edge lands past it
    catgt.write_edge_file(pair_file, br)

    outcome = ss.validate_remapping(session, figures=False)
    validation = json.loads((aligned / "validation.json").read_text())

    assert validation["tprime_line_gap_s"] == pytest.approx(0.003, rel=0.01)
    assert not outcome.passed and validation["accepted"] is False
    assert validation["exports_accepted"] is True


def _two_probe_session(tmp_path):
    """Two probes of one run, one OneBox, exported once -- as the driver does it."""
    import spikesorting as ss

    signals = _world()
    run = tmp_path / "run_g0"
    for probe in (0, 1):
        folder = run / f"run_g0_imec{probe}"
        folder.mkdir(parents=True)
        (folder / f"run_g0_t0.imec{probe}.ap.bin").write_bytes(b"")
    session_file = tmp_path / "s.yaml"
    session_file.write_text(
        f"blackrock_dir: '{tmp_path / 'br'}'\nneuropixels_dir: '{run}'\n"
        "blackrock:\n  sync_file: '{blackrock_dir}/NSP_001.ns5'\n"
        "  analog_file: '{blackrock_dir}/NSP_001.ns2'\n"
        "  analog_inputs: {eye_x: 1, photodiode: 4}\n"
        "neuropixels:\n  bin_files:\n"
        "    - '{neuropixels_dir}/run_g0_imec0/run_g0_t0.imec0.ap.bin'\n"
        "    - '{neuropixels_dir}/run_g0_imec1/run_g0_t0.imec1.ap.bin'\n"
        "  analog_channels: {eye_x: 1, photodiode: 4}\n",
        encoding="utf-8",
    )
    session = ss.load_session_config(session_file, "mac")
    probes = [config for _, config in session.per_probe()]

    n = int((T0 + DURATION - C) / M * OBX_FS)
    world = signals(M * np.arange(n) / OBX_FS + C)
    data = np.zeros((n, 7), dtype=np.int16)
    data[:, 1] = np.round(world["eye_x"] * 300).astype(np.int16)
    data[:, 4] = np.round(world["photodiode"] * 20000).astype(np.int16)
    obx = run / "run_g0_t0.obx0.obx.bin"
    obx.write_bytes(data.tobytes())
    obx.with_suffix(".meta").write_text(
        f"nSavedChans=7\nobSampRate={OBX_FS}\ntypeThis=obx\nsnsXaDwSy=5,1,1\n"
        "obAiRangeMax=5\nobMaxInt=32768\n", encoding="utf-8",
    )
    # Once, into the first probe's export/, on the OneBox clock.
    spikeglx.export_onebox_analog(
        obx, probes[0].paths.export_for("neuropixels"),
        named={"eye_x": 1, "photodiode": 4}, burst_row=0,
    )

    nbr = int(DURATION / BR_PERIOD)
    late = signals(T0 + np.arange(nbr) * BR_PERIOD - FILTER_DELAY)
    columns = {"129": late["eye_x"], "130": 0 * late["eye_x"],
               "131": 0 * late["eye_x"], "132": late["photodiode"]}
    reader = _Reader(columns, ["129", "130", "131", "132"], BR_FS, T0)
    for config in probes:
        _plant_1hz_without_burst(config)
    return probes, reader


def test_without_a_burst_the_second_probe_uses_the_one_onebox_export(tmp_path, monkeypatch):
    # The OneBox analog is exported once, under probe 0. Probe 1 must still pick
    # its 1 Hz cycle from it and confirm its map with it -- through its own map
    # -- rather than finding nothing in its own export/ and staying 1hz_only.
    import json

    import spikesorting as ss
    from spikesorting._sync import burst

    probes, reader = _two_probe_session(tmp_path)
    monkeypatch.setattr(analog, "open_blackrock_analog", _open_with(reader))
    true_offset = C + (M - 1.0) * DURATION / 2
    monkeypatch.setattr(burst, "estimate_offset", lambda *a, **k: true_offset + 3.0)

    for config in probes:
        ss.time_remapping(config, "neuropixels")
        payload = json.loads((config.paths.aligned / "time_map.json").read_text())
        assert payload["cycles_from"] == "photodiode", config.probe_tag
        assert payload["cycle_vote"]["shift_s"] == pytest.approx(-3.0)
        outcome = ss.validate_remapping(config, figures=False)
        assert outcome.verdict == "CONSISTENT (no burst)", config.probe_tag
        assert json.loads((config.paths.aligned / "validation.json").read_text())["accepted"]
        sync = json.loads((config.paths.export_for("neuropixels") / "sync_report.json").read_text())
        assert {c["channel"] for c in sync["independent_checks"]} == {"photodiode", "eye_x"}

    second = probes[1].paths.export_for("neuropixels")
    assert not list(second.glob("*.analog.mat"))          # no duplicate export
    assert probes[0].paths.aligned != probes[1].paths.aligned   # each its own map


# ---------------------------------------------------------------------------
# sync_overview.png: what synchronization did, drawn
# ---------------------------------------------------------------------------


def test_the_sync_figure_window_sits_in_the_middle_of_the_overlap():
    from spikesorting._sync import overlay

    assert overlay.centre_window(0.0, 1000.0, 120.0) == (440.0, 560.0)
    assert overlay.centre_window(10.0, 50.0, 120.0) == (10.0, 50.0)     # shorter: all of it
    with pytest.raises(ValueError):
        overlay.centre_window(5.0, 5.0, 1.0)


def test_the_1hz_train_is_rebuilt_from_its_rising_edges():
    from spikesorting._sync import overlay

    t = np.array([0.0, 0.1, 0.99, 1.0, 1.2, 1.5, 1.6, 2.0])
    y = overlay.square_wave(np.array([1.0, 2.0]), t, high_s=0.5)
    assert y.tolist() == [0, 0, 0, 1, 1, 0, 0, 1]          # nothing before the first edge
    assert not overlay.square_wave(np.empty(0), t, 0.5).any()


def test_the_zoom_edge_the_scaling_and_the_thinning():
    from spikesorting._sync import overlay

    assert overlay.nearest_event(np.array([1.0, 5.0, 9.0]), 2.0, 10.0, 6.0) == 5.0
    assert overlay.nearest_event(np.array([1.0]), 2.0, 10.0, 6.0) is None
    t = np.arange(0.0, 10.0, 0.01)
    y = ((t > 2.0) & (t < 7.0)).astype(float)              # up at 2 s, down at 7 s
    assert overlay.nearest_crossing(t, y, 0.5, 6.0) == pytest.approx(7.0, abs=0.011)
    assert overlay.nearest_crossing(t, y, 0.5, 6.0, margin_s=3.5) is None
    assert overlay.nearest_crossing(t, np.zeros_like(t), 0.5, 6.0) is None
    y = np.linspace(-3.0, 7.0, 1001)
    scaled = overlay.normalise(y)
    assert np.percentile(scaled, 1) == pytest.approx(0.0) and np.percentile(scaled, 99) == pytest.approx(1.0)
    assert not overlay.normalise(np.ones(10)).any()                      # flat: zeros, no NaN
    x, yy = overlay.thin(np.arange(100_000), np.arange(100_000), max_points=1000)
    assert x.size <= 1000 and x[0] == 0 and np.array_equal(x, yy)


def _sync_figure_session(tmp_path, monkeypatch):
    import spikesorting as ss

    _, _, session = _remap_with_a_planted_cycle_error(tmp_path, monkeypatch, with_session=True)
    ss.validate_remapping(session, figures=False)          # the report the figure is titled with
    return session


def _lag_ms(sides, max_lag_s=0.9):
    """How far the OneBox trace sits after Blackrock's: their cross-correlation peak."""
    (xb, yb), (xo, yo) = sides["blackrock"], sides["onebox"]
    grid = np.arange(max(xb[0], xo[0]), min(xb[-1], xo[-1]), 1e-4)
    b, o = np.interp(grid, xb, yb), np.interp(grid, xo, yo)
    lag, _ = compare.xcorr_lag(b - b.mean(), o - o.mean(), 1e4, max_lag_s)
    return lag * 1e3


def test_the_sync_figure_shows_the_clocks_apart_before_and_together_after(tmp_path, monkeypatch):
    from spikesorting import pipeline

    session = _sync_figure_session(tmp_path, monkeypatch)
    data = pipeline._sync_figure_data(session)

    assert [c["name"] for c in data["channels"]] == ["1 Hz", "eye_x", "photodiode"]
    assert data["window_s"][1] - data["window_s"][0] == pytest.approx(20.0)
    assert data["verdict"].startswith("CONSISTENT")
    one_hz, photodiode = data["channels"][0], data["channels"][2]
    # Before: each on its own clock -- the OneBox started 0.5 s after Blackrock.
    assert abs(_lag_ms(one_hz["before"])) > 100
    # After: the planted 1 Hz edges coincide under the map...
    assert _lag_ms(one_hz["after"]) == pytest.approx(0.0, abs=0.2)
    # ...and Blackrock's filtered photodiode copy is FILTER_DELAY late, nothing more
    # (the overview is thinned to a few ms per point, so within that).
    assert _lag_ms(photodiode["after"], 0.05) == pytest.approx(-FILTER_DELAY * 1e3, abs=3.0)
    # Every 1 Hz edge: all paired, residual ~0 (they were planted on the true map).
    edges = data["edges"]
    assert edges["n_paired"] > 250 and edges["max_dev_ms"] < 0.01
    # The zoom is a few ms either side of an edge, the edge at 0.
    xb, yb = one_hz["zoom"]["blackrock"]
    assert xb.min() >= -20.0 and xb.max() <= 20.0 and yb[xb < 0].max() == 0 and yb[xb > 0.5].min() == 1
    # Each channel zooms on its own edge: the photodiode's flash, not the 1 Hz's.
    xo, yo = photodiode["zoom"]["onebox"]
    assert xo.size and np.ptp(yo) > 0.5 and abs(xo[np.argmax(np.abs(np.diff(yo)))]) < 1.0


def test_validation_draws_the_sync_figure_and_withdrawing_it_removes_it(tmp_path, monkeypatch):
    import spikesorting as ss
    from spikesorting import pipeline

    session = _sync_figure_session(tmp_path, monkeypatch)
    figure = session.paths.figures_for("neuropixels") / pipeline.SYNC_FIGURE
    assert not figure.exists()                       # figures=False drew nothing
    ss.validate_remapping(session, figures=True)
    assert figure.exists() and figure.stat().st_size > 10_000
    pipeline._withdraw_acceptance(session)           # what extract_sync does first
    assert not figure.exists()


def test_a_figure_that_cannot_be_drawn_does_not_fail_validation(tmp_path, monkeypatch):
    import spikesorting as ss
    from spikesorting import pipeline

    session = _sync_figure_session(tmp_path, monkeypatch)
    def broken(_):
        raise RuntimeError("no display")
    monkeypatch.setattr(pipeline, "_sync_figure_data", broken)
    result = ss.validate_remapping(session, figures=True)
    assert result.verdict.startswith("CONSISTENT")
    assert not (session.paths.figures_for("neuropixels") / pipeline.SYNC_FIGURE).exists()


# ---------------------------------------------------------------------------
# stamping only a current export
# ---------------------------------------------------------------------------


def test_an_analog_export_of_a_changed_onebox_file_is_not_stamped(tmp_path, caplog):
    # The export/ copy that downstream analysis reads must not be put on
    # Blackrock time when it is not of this recording as it is now.
    import os

    from spikesorting._sync.align import LinearMap

    session, _ = _session(tmp_path, stamped_slope=M)
    obx = tmp_path / "run_g0" / "run_g0_t0.obx0.obx.bin"
    public = spikeglx.export_onebox_analog(
        obx, session.paths.export_for("neuropixels"),
        named={"eye_x": 1, "photodiode": 4}, burst_row=0,
    )
    mapping = LinearMap(slope=1.0, intercept=123.0, n_points=2, residuals_s=np.zeros(1))
    stat = obx.stat()
    os.utime(obx, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))

    assert pipeline.stamp_analog_timebase(session, mapping) is None
    assert analog.load_onebox_analog(public, require_blackrock=False).timebase == "onebox"
    assert "stays on the OneBox clock" in caplog.text

    os.utime(obx, ns=(stat.st_atime_ns, stat.st_mtime_ns))     # current again
    assert pipeline.stamp_analog_timebase(session, mapping) == public
    assert analog.load_onebox_analog(public).timebase == "blackrock"


def test_without_an_analog_export_the_verdict_names_export_analog(tmp_path, monkeypatch):
    # No burst, export_analog false, nothing in export/: the map cannot be
    # checked, and the report says which setting would let it be.
    from spikesorting._sync.report import build_sync_report

    def removed(obx, export):
        export.unlink()

    payload = _remap_after(tmp_path, monkeypatch, removed)
    assert payload["cycles_from"] == "1hz_only"
    assert "set export_analog: true" in payload["cycles_note"]
    report = build_sync_report(payload, None, [])
    assert report["verdict"] == "NOT VALIDATED"
    assert "set export_analog: true" in report["verdict_note"]


def test_check_env_warns_when_export_analog_is_off_for_a_session_that_may_need_it(tmp_path):
    from dataclasses import replace

    import doctor

    session, _ = _session(tmp_path, stamped_slope=M)
    assert not session.export_analog
    [check] = [c for c in doctor.check_session(session) if c.name.endswith(":analog")]
    assert check.status == doctor.WARN and "export_analog" in check.fix
    [check] = [c for c in doctor.check_session(replace(session, export_analog=True))
               if c.name.endswith(":analog")]
    assert check.status == doctor.OK
