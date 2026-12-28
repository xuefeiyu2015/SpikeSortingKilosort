#!/usr/bin/env python
"""Pipeline part 1 of 2: preprocessing and sorting, and nothing else.

    conda activate kilosort4
    python run_sorting_pipeline.py --config Athos_2026_08_13

``--config`` takes the session's name, looked up in ``configs/`` (a path works
too), and ``--machine`` defaults to the platform, so on the rig that is all.

Two stages per stream. ``preprocess`` writes the binary Kilosort reads -- the
recording band-passed and re-referenced by CatGT or SpikeInterface, as the
session's ``<system>.preprocess:`` block says -- beside the recording, and reuses
it while it still matches. ``sort_with_kilosort`` then resolves the channel map
and hands both to Kilosort4's own ``run_kilosort``, which only whitens. Nothing here reads a sync pulse or
writes an LFP -- those belong with the stages that consume them, in
``run_exporting_pipeline.py``. Then it **stops**, because what comes next is
manual: curation in Phy is not scriptable.

Which systems run is the session's business, not this script's. A system runs
when its block declares paths; remove the block and nothing for it runs at all.
The one thing paths cannot say is whether to sort:

    kilosort_on_<system>    false -> keep the recording, do not sort it

This is the half that needs a GPU, and the only half that does -- which is what
lets it go to a cluster while the rest stays on the rig. ``method: catgt`` needs
CatGT, so on the cluster either preprocess on the rig first and copy
``<system>_dir/preprocessed/`` across, or use ``method: spikeinterface``; it does
not switch by itself.

Prints how long each stage and each Kilosort phase took, and saves everything
it printed to ``<system>_dir/<export_folder_name>/logs/sorting_<start>_<machine>.log``,
one file per run, so runs on different machines or data paths sit side by side.

Stops at the first stage that fails and exits non-zero. Stages that are
skipped are reported and do not fail the run.

``--sync-exam`` does none of the above: it only extracts the sync pulses --
CatGT on the SpikeGLX run (probe 1 Hz, OneBox 1 Hz, 14 s burst), the NumPy
detector on Blackrock's ``.ns5`` -- counts each train against the recording's
length, and exits non-zero if any is missing or short. It writes only to
``<neuropixels_dir>/<export_folder_name>/sync_exam/``, so it is safe at any point:

    python run_sorting_pipeline.py --config <session> --sync-exam

``--slay`` sorts nothing either: it runs SLAy on the sorting already there and
labels the clusters that look like one split unit, as the columns ``slay`` and
``slay_score`` in Phy. It merges nothing unless the session says
``neuropixels.slay.auto_merge: true``, needs no GPU and no recording, and has
to run before clusters are merged or split in Phy. Close Phy first, it reads the
columns when it opens. ``neuropixels.slay.propose_merges: true``, the default,
does the same after every sort:

    python run_sorting_pipeline.py --config <session> --slay
"""

from __future__ import annotations

import sys
from pathlib import Path

# The shared CLI helpers live in tools/; _cli adds src/ itself.
sys.path.insert(0, str(Path(__file__).resolve().parent / "tools"))

from _cli import (  # noqa: E402
    RunLog,
    Runner,
    build_parser,
    load,
    log_directories,
    log_pipeline_messages,
    shell_arg,
)

import spikesorting as ss  # noqa: E402


def main() -> int:
    parser = build_parser(__doc__)
    parser.add_argument(
        "--probe",
        nargs="+",
        type=int,
        default=None,
        metavar="N",
        help="run only these probes of the run the session names (default: all "
        "of neuropixels.probes). Selects a subset; it cannot add a probe the "
        "session does not cover",
    )
    parser.add_argument(
        "--system",
        choices=list(ss.SYSTEMS),
        default=None,
        help="sort one system this run, whatever kilosort_on_* says in the session",
    )
    parser.add_argument(
        "--sync-exam",
        action="store_true",
        help="only extract the sync pulses (CatGT for SpikeGLX, NumPy for the .ns5) "
        "and report whether the 1 Hz and the 14 s burst are there; preprocesses "
        "and sorts nothing, and changes nothing the pipeline reads",
    )
    parser.add_argument(
        "--slay",
        action="store_true",
        help="only suggest merges (SLAy) on the Neuropixels sorting already there, as "
        "a 'slay' column in Phy; preprocesses and sorts nothing, and merges only if "
        "neuropixels.slay.auto_merge is true. Settings: "
        "neuropixels.slay in the session",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="report the map, the preprocessing, the binary and the settings for "
        "each stream; write and sort nothing",
    )
    args = parser.parse_args()
    if args.slay:
        if args.dry_run or args.sync_exam:
            parser.error("--slay runs on its own: not with --dry-run or --sync-exam")
        if args.system == "blackrock":
            parser.error("--slay is for Neuropixels only")
    log_pipeline_messages()

    # Everything printed from here on is also kept, and saved as
    # <system>_dir/<export_folder_name>/logs/sorting_<start>_<machine>.log. A dry run
    # changes nothing, so it leaves no log either.
    kind = "sync_exam" if args.sync_exam else "slay" if args.slay else "sorting"
    run_log = None if args.dry_run else RunLog(kind)
    config = None
    try:
        # SLAy reads the sorting, so the recording may be away.
        config = load(args, require_inputs=not args.slay)
        if args.slay:
            return _suggest_merges(config)
        return _exam(config) if args.sync_exam else _sort(args, config)
    finally:
        _save_log(run_log, config)


def _save_log(run_log, config) -> None:
    if run_log is None:
        return
    run_log.close()
    if config is not None:
        for path in run_log.save(log_directories(config), config.machine.name):
            print(f"log: {path}")


def _exam(config) -> int:
    """Each probe's pulses, then Blackrock's once; non-zero if any train is short."""
    run = Runner(config)
    print()
    exams = []
    for tag, probe_config in config.per_probe():
        label = "neuropixels" if tag is None else f"neuropixels {tag}"
        exams.append(run(ss.exam_sync, probe_config, "neuropixels",
                         system="neuropixels", label=label, config=probe_config))
    exams.append(run(ss.exam_sync, config, "blackrock", system="blackrock"))

    code = run.finish("sync exam")
    short = [e for e in exams if e is not None and not e.ok]
    if short:
        print("\nsync exam: pulses missing or short on "
              + ", ".join(sorted({e.system for e in short}))
              + " -- see the WARNING lines above; synchronization cannot use them")
        return max(code, 1)
    return code


def _suggest_merges(config) -> int:
    """SLAy on each probe's existing sorting; nothing is sorted."""
    run = Runner(config)
    print()
    suggested = []
    for tag, probe_config in config.per_probe():
        label = "neuropixels" if tag is None else f"neuropixels {tag}"
        if run(ss.propose_merges, probe_config, "neuropixels",
               system="neuropixels", label=label, config=probe_config) is not None:
            suggested.append(probe_config)
    code = run.finish("merge suggestions")
    if suggested:
        print("\nTo review them, sort Phy's cluster view by 'slay':")
        print("    conda activate phy")
        for probe_config in suggested:
            print(f"    phy template-gui {shell_arg(probe_config.paths.sorted_np / 'params.py')}")
    return code


def _sort(args, config) -> int:
    run = Runner(config)
    print()

    # The whole pipeline: one sort per stream the session declares. A stream is a
    # system, except on Neuropixels, where a session may name several probes of
    # one run -- each its own binary, its own clock and its own sort. per_probe()
    # hands back an ordinary one-probe config for each, so nothing below (and
    # nothing in the pipeline) has a probe argument.
    for tag, probe_config in config.per_probe():
        label = "neuropixels" if tag is None else f"neuropixels {tag}"
        if not args.dry_run:
            run(
                ss.preprocess,
                probe_config,
                "neuropixels",
                system="neuropixels",
                label=label,
                config=probe_config,
            )
        result = run(
            ss.sort_with_kilosort,
            probe_config,
            "neuropixels",
            dry_run=args.dry_run,
            system="neuropixels",
            label=label,
            config=probe_config,
        )
        # Labels for Phy, on the sort just made. An extra: a finished sort is
        # not a failed run because the suggestions could not be made.
        if result is not None and not args.dry_run:
            run(
                ss.propose_merges,
                probe_config,
                "neuropixels",
                system="neuropixels",
                label=label,
                config=probe_config,
                optional=True,
            )

    # Once, whatever the probes: there is one Utah array, on one recording.
    if not args.dry_run:
        run(ss.preprocess, config, "blackrock", system="blackrock")
    run(
        ss.sort_with_kilosort,
        config,
        "blackrock",
        dry_run=args.dry_run,
        system="blackrock",
    )

    # How long each phase of each sort took, from the run_info.json it wrote:
    # loading, preprocessing, Kilosort's own stages, the copy out of the cache.
    # Only streams sorted by this run -- an older run_info.json is not this run.
    if not args.dry_run:
        streams = [("neuropixels" if tag is None else f"neuropixels {tag}", "neuropixels", c)
                   for tag, c in config.per_probe()] + [("blackrock", "blackrock", config)]
        for label, system, stream_config in streams:
            sorted_now = any(s["stage"] == "sort_with_kilosort" and s["status"] == "ok"
                             for s in run.stages_for(label))
            table = ss.timing_table(stream_config, system) if sorted_now else None
            if table:
                print()
                print(table, end="")

    code = run.finish("sorting pipeline")
    if code == 0 and not args.dry_run:
        print("\nNext, by hand:")
        print("    conda activate phy")
        for tag, probe_config in config.per_probe():
            if not probe_config.sorts_neuropixels:
                continue
            print(f"    phy template-gui {shell_arg(probe_config.paths.sorted_np / 'params.py')}")
        if config.sorts_blackrock:
            print(f"    phy template-gui {shell_arg(config.paths.sorted_br / 'params.py')}")
        print("then, back in the sorting env (the waveform export needs Kilosort):")
        print("    conda activate kilosort4")
        print(f"    python run_exporting_pipeline.py --config {shell_arg(args.config)}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
