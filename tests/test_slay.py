"""Merge suggestions: grouping, what lands in the Phy folder, and when it refuses.

The scores themselves are SpikeInterface's; these tests stand in for them.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import spikesorting as ss
from spikesorting import _config as cfg
from spikesorting import _slay, pipeline

ROOT = Path(__file__).resolve().parents[1]


def _pair(a, b, score):
    return {"clusters": [a, b], "score": score}


def _session(tmp_path, slay="{propose_merges: true}"):
    np_dir = tmp_path / "np"
    np_dir.mkdir(exist_ok=True)
    path = tmp_path / "s.yaml"
    path.write_text(
        f"neuropixels_dir: '{np_dir}'\n"
        f"neuropixels:\n  bin_file: '{np_dir}/r_g0_t0.imec0.ap.bin'\n  slay: {slay}\n",
        encoding="utf-8",
    )
    return ss.load_session_config(path, "mac")


def _sorting(session, clusters=(0, 1, 2, 3, 0, 1), templates=None):
    folder = session.paths.sorted_for("neuropixels")
    folder.mkdir(parents=True, exist_ok=True)
    clusters = np.array(clusters)
    np.save(folder / "spike_times.npy", np.arange(clusters.size))
    np.save(folder / "spike_clusters.npy", clusters)
    np.save(folder / "spike_templates.npy", clusters if templates is None else np.array(templates))
    np.save(folder / "templates.npy", np.zeros((4, 61, 8)))
    return folder


# -- grouping ---------------------------------------------------------------


def test_only_pairs_above_the_threshold_are_grouped_best_first():
    pairs = [_pair(3, 4, 0.6), _pair(1, 2, 0.9), _pair(5, 6, 0.5)]
    assert _slay.group_pairs(pairs, 0.5) == [[1, 2], [3, 4]]


def test_a_cluster_joins_a_group_only_if_it_passes_against_every_member():
    chain = [_pair(1, 2, 0.9), _pair(2, 3, 0.8)]
    assert _slay.group_pairs(chain, 0.5) == [[1, 2]]           # 1-3 never passed
    assert _slay.group_pairs([*chain, _pair(1, 3, 0.6)], 0.5) == [[1, 2, 3]]


def test_two_groups_join_when_all_their_pairs_pass():
    pairs = [_pair(a, b, s) for a, b, s in
             [(1, 2, .9), (3, 4, .8), (1, 3, .7), (1, 4, .7), (2, 3, .7), (2, 4, .7)]]
    assert _slay.group_pairs(pairs, 0.5) == [[1, 2, 3, 4]]


def test_labels_number_the_groups_and_carry_each_clusters_best_score():
    pairs = [_pair(7, 8, 0.9), _pair(1, 2, 0.8), _pair(2, 3, 0.7), _pair(1, 3, 0.6)]
    groups = _slay.group_pairs(pairs, 0.5)
    assert _slay.label_clusters(groups, pairs) == [
        (1, "m02", 0.8), (2, "m02", 0.8), (3, "m02", 0.7), (7, "m01", 0.9), (8, "m01", 0.9)]


def test_the_loader_never_sees_a_label_file(tmp_path):
    # SpikeInterface reads its cluster list from any .tsv: ours names only the
    # suggested clusters, and Phy's cluster_info.tsv may be in another order.
    folder = _sorting(_session(tmp_path))
    for name in ("cluster_slay.tsv", "cluster_info.tsv", "cluster_group.tsv", "metrics.csv"):
        (folder / name).write_text("cluster_id\tx\n3\t1\n")
    target = tmp_path / "copy"
    target.mkdir()
    _slay.copy_kilosort_files(folder, target)
    assert sorted(p.name for p in target.iterdir()) == [
        "spike_clusters.npy", "spike_times.npy", "templates.npy"]


# -- the verb ---------------------------------------------------------------


def test_the_suggestions_are_two_phy_columns_and_a_record(tmp_path, monkeypatch):
    session = _session(tmp_path)
    folder = _sorting(session)
    before = (folder / "spike_clusters.npy").read_bytes()
    monkeypatch.setattr(_slay, "compute_pair_scores",
                        lambda *a, **k: [_pair(1, 3, 0.8), _pair(0, 2, 0.2)])
    result = ss.propose_merges(session, "neuropixels")

    assert result.groups == [[1, 3]] and "1 merges suggested" in result.summary()
    assert (folder / "cluster_slay.tsv").read_text() == "cluster_id\tslay\n1\tm01\n3\tm01\n"
    assert (folder / "cluster_slay_score.tsv").read_text() == (
        "cluster_id\tslay_score\n1\t0.8\n3\t0.8\n")
    record = json.loads((folder / "slay.json").read_text())
    assert len(record["pairs"]) == 2 and record["settings"]["score_threshold"] == 0.5
    assert (folder / "spike_clusters.npy").read_bytes() == before
    assert not (folder / "cluster_group.tsv").exists()

    # A second run that suggests nothing takes the old columns away.
    monkeypatch.setattr(_slay, "compute_pair_scores", lambda *a, **k: [])
    assert "no merges" in ss.propose_merges(session, "neuropixels").summary()
    assert not list(folder.glob("cluster_slay*.tsv"))


def test_a_sorting_merged_in_phy_is_refused_and_left_alone(tmp_path):
    session = _session(tmp_path)
    folder = _sorting(session, clusters=(4, 4, 2, 3), templates=(0, 1, 2, 3))
    (folder / "cluster_slay.tsv").write_text("cluster_id\tslay\n0\tm01\n")
    with pytest.raises(ValueError, match="already merged or split in Phy"):
        ss.propose_merges(session, "neuropixels")
    assert (folder / "cluster_slay.tsv").exists()


def test_labels_alone_do_not_stop_it(tmp_path, monkeypatch):
    session = _session(tmp_path)
    folder = _sorting(session)
    (folder / "cluster_group.tsv").write_text("cluster_id\tgroup\n0\tgood\n")
    monkeypatch.setattr(_slay, "compute_pair_scores", lambda *a, **k: [])
    assert ss.propose_merges(session, "neuropixels") is not None


def test_no_sorting_says_to_sort_first(tmp_path):
    with pytest.raises(FileNotFoundError, match="sort first"):
        ss.propose_merges(_session(tmp_path), "neuropixels")


def test_it_is_off_by_default_and_neuropixels_only(tmp_path):
    session = _session(tmp_path, slay="{}")
    assert ss.propose_merges(session, "neuropixels") is None
    assert "propose_merges is false" in ss.skip_reason(session, ss.propose_merges, "neuropixels")
    assert ss.propose_merges(session, "blackrock") is None


def test_a_resort_clears_the_suggestions(tmp_path):
    folder = _sorting(_session(tmp_path))
    for name in ("cluster_slay.tsv", "cluster_slay_score.tsv", "slay.json"):
        (folder / name).write_text("x")
    pipeline._clear_previous_curation(folder)
    assert not list(folder.glob("*slay*"))


# -- config -----------------------------------------------------------------


@pytest.mark.parametrize("block, message", [
    ("{propose_merge: true}", "did you mean: neuropixels.slay.propose_merges"),
    ("{propose_merges: 1}", "true or false"),
    ("{min_similarity: 40}", "0 to 1"),
    ("{max_distance_um: -5}", "cannot be negative"),
])
def test_a_bad_slay_block_stops_at_load(tmp_path, block, message):
    with pytest.raises(ValueError, match=message):
        _session(tmp_path, slay=block)


def test_the_templates_state_every_setting_at_its_default():
    from dataclasses import fields

    for path in sorted((ROOT / "configs").glob("session_template_*.yaml")):
        block = cfg._read_yaml(path).get("neuropixels")
        if block:
            assert set(block["slay"]) == {f.name for f in fields(cfg.SlaySpec)}, path.name
            assert cfg.SlaySpec.from_dict(block["slay"]) == cfg.SlaySpec(), path.name


# -- the driver -------------------------------------------------------------


def _driver():
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_sorting", ROOT / "run_sorting_pipeline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_flag_runs_only_the_suggestions(tmp_path, monkeypatch, capsys):
    session = _session(tmp_path, slay="{score_threshold: 0.7}")    # off in the file
    _sorting(session)
    monkeypatch.setattr(_slay, "compute_pair_scores", lambda *a, **k: [_pair(1, 3, 0.8)])

    def never(*a, **k):
        raise AssertionError("--slay must not preprocess or sort")
    monkeypatch.setattr(ss, "preprocess", never)
    monkeypatch.setattr(ss, "sort_with_kilosort", never)
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(tmp_path / "s.yaml"),
                                      "--machine", "mac", "--slay"])
    assert _driver().main() == 0                 # the .ap.bin does not exist: not needed
    out = capsys.readouterr().out
    assert "1 merges suggested" in out and "phy template-gui" in out
    record = json.loads((session.paths.sorted_np / "slay.json").read_text())
    assert record["settings"]["score_threshold"] == 0.7


@pytest.mark.parametrize("extra", [["--dry-run"], ["--sync-exam"], ["--system", "blackrock"]])
def test_the_flag_refuses_what_it_cannot_go_with(tmp_path, monkeypatch, extra):
    _session(tmp_path)
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(tmp_path / "s.yaml"), "--slay", *extra])
    with pytest.raises(SystemExit) as stop:
        _driver().main()
    assert stop.value.code == 2


def test_failed_suggestions_do_not_fail_the_sort(tmp_path, monkeypatch, capsys):
    session = _session(tmp_path)
    done = SimpleNamespace(summary=lambda: "sorted")

    def preprocess(config, system):
        return done

    def sort_with_kilosort(config, system, dry_run=False):
        return done

    def propose_merges(config, system):
        raise RuntimeError("slay broke")
    for verb in (preprocess, sort_with_kilosort, propose_merges):
        monkeypatch.setattr(ss, verb.__name__, verb)
    monkeypatch.setattr(ss, "timing_table", lambda config, system: None)
    assert _driver()._sort(SimpleNamespace(dry_run=False, config="s"), session) == 0
    out = capsys.readouterr().out
    assert "WARNING RuntimeError: slay broke" in out and "phy template-gui" in out
