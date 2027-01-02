"""Find clusters that are one split unit (SLAy), and merge them when asked to.

SLAy (Koukuntla et al. 2025) scores a pair of clusters as::

    similarity + ccg_weight * ccg - refractory_weight * refractory

where the similarity compares the two waveforms, ``ccg`` is how much structure
their cross-correlogram has, and ``refractory`` how strongly it violates a
refractory period. This is SpikeInterface's port, which compares templates
where the original trains an autoencoder on the waveforms.

It reads Kilosort's results folder and nothing else -- no recording, no GPU --
so it can run on any sorting that is still as Kilosort left it. SpikeInterface
is imported inside :func:`compute_pair_scores`; the grouping is plain Python.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "untouched_problem", "compute_pair_scores", "group_pairs", "label_clusters",
    "merge_clusters", "collapse_pairs", "count_coincident",
]

#: The cross-correlogram the scores are read from, as SLAy recommends (0.5-2 ms
#: bins). Recorded in slay.json.
CCG_WINDOW_MS = 100.0
CCG_BIN_MS = 1.0
#: Spikes of two merged clusters closer than this are one spike found twice --
#: Kilosort's own ``duplicate_spike_ms``. Counted, never removed.
COINCIDENT_MS = 0.25


def untouched_problem(results_dir: str | Path) -> str | None:
    """Why this folder's clusters are not Kilosort's own any more, or None.

    Cluster ``n`` has to be template ``n``: a Phy merge or split makes new ids
    that have no template. Kilosort writes ``spike_clusters.npy`` and
    ``spike_templates.npy`` identical and Phy changes only the first, so
    comparing them tells. Good/mua/noise labels touch neither file.
    """
    results_dir = Path(results_dir)
    clusters = np.load(results_dir / "spike_clusters.npy").reshape(-1)
    templates = np.load(results_dir / "spike_templates.npy").reshape(-1)
    if not np.array_equal(clusters, templates):
        return (
            "clusters were already merged or split in Phy, or by slay.auto_merge, so they "
            "no longer match Kilosort's templates"
        )
    n_templates = np.load(results_dir / "templates.npy", mmap_mode="r").shape[0]
    if not np.array_equal(np.unique(clusters), np.arange(n_templates)):
        return f"its cluster ids are not 0..{n_templates - 1}, one per template"
    return None


#: What SpikeInterface needs of a results folder, all of it Kilosort's own.
_KILOSORT_FILES = (
    "params.py", "ops.npy", "spike_times.npy", "spike_clusters.npy", "templates.npy",
    "whitening_mat_inv.npy", "channel_positions.npy",
)


def copy_kilosort_files(results_dir: str | Path, target: str | Path) -> None:
    """Copy Kilosort's arrays, and no label file, for SpikeInterface to read.

    Its loader takes the list of clusters, and their order, from the ``.tsv``
    files: one naming a few clusters (``cluster_slay.tsv``) drops all the
    others, and Phy's ``cluster_info.tsv`` can put them in another order than
    the templates, which it then pairs up by position. With no label file it
    takes them from the spikes, in order.
    """
    for name in _KILOSORT_FILES:
        source = Path(results_dir) / name
        if source.exists():  # ops.npy is optional
            shutil.copyfile(source, Path(target) / name)


def compute_pair_scores(
    results_dir: str | Path,
    min_similarity: float,
    max_distance_um: float,
    ccg_weight: float,
    refractory_weight: float,
) -> list[dict[str, Any]]:
    """Every pair similar and close enough to be one unit, best score first."""
    from spikeinterface.curation.auto_merge import compute_xcorr_and_rp
    from spikeinterface.extractors.phykilosortextractors import read_kilosort_as_analyzer
    from spikeinterface.postprocessing import compute_template_similarity

    # The gain scales every template alike, so it cannot change a similarity.
    with tempfile.TemporaryDirectory(prefix="slay_") as folder:
        copy_kilosort_files(results_dir, folder)
        analyzer = read_kilosort_as_analyzer(folder, gain_to_uV=1.0, offset_to_uV=0.0)
    similarity = np.asarray(compute_template_similarity(analyzer, method="l2", save=False))

    templates = analyzer.get_extension("templates").get_data(operator="average")
    peaks = analyzer.get_channel_locations()[np.ptp(templates, axis=1).argmax(axis=1)]
    distance = np.linalg.norm(peaks[:, None, :] - peaks[None, :, :], axis=2)

    n = len(analyzer.unit_ids)
    candidates = (
        np.triu(np.ones((n, n), dtype=bool), 1)
        & (similarity > min_similarity)
        & (distance <= max_distance_um)
    )
    if not candidates.any():
        return []
    analyzer.compute("correlograms", window_ms=CCG_WINDOW_MS, bin_ms=CCG_BIN_MS)
    ccg, refractory = compute_xcorr_and_rp(analyzer, candidates)
    score = similarity + ccg_weight * ccg - refractory_weight * refractory

    ids = [int(u) for u in analyzer.unit_ids]
    pairs = [
        {
            "clusters": [ids[i], ids[j]],
            "score": float(score[i, j]),
            "similarity": float(similarity[i, j]),
            "ccg": float(ccg[i, j]),
            "refractory": float(refractory[i, j]),
            "distance_um": float(distance[i, j]),
        }
        for i, j in np.argwhere(candidates)
    ]
    return sorted(pairs, key=lambda p: (-p["score"], p["clusters"]))


def group_pairs(pairs: list[dict[str, Any]], score_threshold: float) -> list[list[int]]:
    """Clusters to merge together, best pair first.

    A cluster joins a group only when it passes against *every* member, as in
    the original SLAy: A-B and B-C are not A-B-C when A and C violate each
    other's refractory period.
    """
    passing = {
        frozenset(p["clusters"]): p["score"] for p in pairs if p["score"] > score_threshold
    }
    group_of: dict[int, list[int]] = {}
    for pair in sorted(passing, key=lambda k: (-passing[k], sorted(k))):
        a, b = sorted(pair)
        first, second = group_of.get(a, [a]), group_of.get(b, [b])
        if first is second:
            continue
        if all(frozenset((x, y)) in passing for x in first for y in second):
            merged = first + second
            group_of.update({cluster: merged for cluster in merged})
    groups = {id(g): sorted(g) for g in group_of.values()}.values()

    def best(group: list[int]) -> float:
        return max(s for pair, s in passing.items() if pair <= set(group))

    return sorted(groups, key=lambda g: (-best(g), g))


def label_clusters(
    groups: list[list[int]], pairs: list[dict[str, Any]]
) -> list[tuple[int, str, float]]:
    """``(cluster, "m01", score)`` per suggested cluster, in cluster order.

    The score is the cluster's best one within its group. ``m01`` is the group
    with the best pair, so sorting by the label in Phy puts it first.
    """
    width = max(2, len(str(len(groups))))
    rows = []
    for number, group in enumerate(groups, start=1):
        for cluster in group:
            score = max(
                p["score"] for p in pairs
                if cluster in p["clusters"] and set(p["clusters"]) <= set(group)
            )
            rows.append((cluster, f"m{number:0{width}d}", round(score, 3)))
    return sorted(rows)


def merge_clusters(
    spike_clusters: np.ndarray, groups: list[list[int]]
) -> tuple[np.ndarray, dict[int, list[int]]]:
    """``(new spike_clusters, {new id: the clusters it replaces})``.

    What a Phy merge does: the merged unit gets the next unused id, so an id
    never means two things. The input is not changed.
    """
    merged = np.array(spike_clusters)
    first = int(merged.max()) + 1 if merged.size else 0
    replaced = {first + n: list(group) for n, group in enumerate(groups)}
    for cluster, members in replaced.items():
        merged[np.isin(spike_clusters, members)] = cluster
    return merged, replaced


def collapse_pairs(
    pairs: list[dict[str, Any]], replaced: dict[int, list[int]]
) -> list[dict[str, Any]]:
    """The pairs as they stand after a merge, best first.

    A merged cluster is as good a match for another as its *worst* member, and
    no match when some member was never scored against it -- the every-member
    rule of :func:`group_pairs`. Pairs inside one merged cluster are gone.
    """
    new_id = {old: new for new, members in replaced.items() for old in members}
    scores: dict[tuple[int, int], list[float]] = {}
    for pair in pairs:
        a, b = sorted(new_id.get(c, c) for c in pair["clusters"])
        if a != b:
            scores.setdefault((a, b), []).append(pair["score"])
    kept = [
        {"clusters": [a, b], "score": min(found)}
        for (a, b), found in scores.items()
        if len(found) == len(replaced.get(a, [a])) * len(replaced.get(b, [b]))
    ]
    return sorted(kept, key=lambda p: (-p["score"], p["clusters"]))


def count_coincident(
    spike_samples: np.ndarray, spike_clusters: np.ndarray, members: list[int], fs: float
) -> int:
    """Consecutive spikes of ``members``, from two different ones, that fall
    within ``COINCIDENT_MS``: spikes the merged unit would count twice."""
    mine = np.isin(spike_clusters, members)
    samples, clusters = np.asarray(spike_samples)[mine], np.asarray(spike_clusters)[mine]
    order = np.argsort(samples, kind="stable")
    gaps = np.diff(samples[order].astype(np.int64))
    return int(((gaps <= COINCIDENT_MS * fs / 1000) & (np.diff(clusters[order]) != 0)).sum())
