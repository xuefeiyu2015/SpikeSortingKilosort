# Spike Sorting Pipeline — Kilosort4 + Phy

This is the spike sorting pipeline for Neuropixel and Blackrock data in JLab.
The general procedural is as below:

```
run_sorting_pipeline.py             →           phy template-gui  →  run_exporting_pipeline.py
(main sorting procedural,needs a GPU)          (manuel curation)     (time alignment and remap)
```

## Start here

| If you are… | go to |
|---|---|
| sorting a new recording | **[Step 1](#step-1--preparation-look-at-the-recording)** (look at it), then **[2](#step-2--sort)**, **[3](#step-3--curate-in-phy)** and **[4](#step-4--time-alignment-and-export)** |
| re-sorting a recording you have already looked at | **[Step 2](#step-2--sort)**, then **[3](#step-3--curate-in-phy)** and **[4](#step-4--time-alignment-and-export)** |
| installing this on a new computer | **[Installation](#installation--install-on-a-new-computer)** |
| missing a channel map (`probe_file`) | **[Extra 1](#extra-1--probe-files-channel-maps)** |
| staring at a `[--]` skipped or `[!!]` failed line | **[Extra 2](#extra-2--when-a-stage-skips-or-fails)** |

Seven notebooks sit alongside the steps below, in `notebooks/`:

- **`step1_run_sorting_stepbystep.ipynb`** and **`step2_run_export_stepbystep.ipynb`**
  — if you want to understand what each step of the pipeline actually does,
  follow these, one per runner script. Every cell calls a single verb, in the
  same order the script calls them, and shows what it returns; step 2 also takes
  synchronization apart one step at a time (with or without the 14 s burst: when it
  is missing, section 4b′ shows the photodiode or eye vote that picked the whole second) and recomputes a unit's quality
  metrics by hand. They are for reading and learning; for a real session use the
  scripts.
- **`setup_demo_data.ipynb`** — downloads the official Kilosort4 demo recording
  and its channel map, so you can run the whole pipeline start to finish without
  any rig data. Used in [Installation 6](#6-prove-it-works).
- **`step3_compare_sync_analog.ipynb`** — overlays the OneBox and Blackrock copies of
  the sync and behaviour signals, before and after synchronization, and measures
  how far apart they are.
- **`step4_check_export.ipynb`** — reads the exported `.mat` files back with plain
  h5py: how many units were sorted, how many are single units (`good`) and
  multi-units (`mua`), which channels they sit on, their firing rates, a few random
  examples, and (when the LFP was exported) LFP traces and their spectrogram over
  a window you set.
- **`step5_rf_map.ipynb`** — the visual receptive field of every exported unit, with
  visual and memory saccade PSTHs around it, and where on the screen the RFs of all
  units overlap most. The trials come from the comments in the raw `.nev`, read with
  [JLab_Python](https://github.com/xuefeiyu2015/JLab_Python) cloned beside this repo
  (or from a trials table you name). Saves to `export/figures/RF/`.
- **`build_probe_config.ipynb`** — builds or inspects a channel map by hand.
  **Not needed in most cases**: a Neuropixels map comes from the run's own
  `.meta`, and a Utah array's comes from its `.cmp`. See
  [Extra 1](#extra-1--probe-files-channel-maps).

---

## Step 1 — preparation: look at the recording

**Do this for every new recording, before writing its session file.** It costs only
your time, and it is the cheapest place to catch a dead bank of channels, a sync
pulse that is not there, or a drift assumption that does not hold -- and what you
find here (bad channels, the reference, the drift correction) is what the session
YAML records.

**Recommended: SpikeGLX's File Viewer.** For Neuropixels, look at the raw
signal in SpikeGLX itself — **File → Open File Viewer**, then pick the
`.ap.bin`. It reads the `.meta` beside it, so the channel map, gains and SY
channel are the ones the recording actually used, and it needs no probe file,
no GPU and no conda env.

Look at:

- **bad channels** — flat, saturated or noisy rows to list in `bad_channels`.
  Turn on the 300 Hz high-pass and the CAR option in the viewer's filter
  controls, so a noisy channel stands out against its neighbours.
- **the CAR effect** — compare the traces with and without CAR to choose
  `car_mode` in the `preprocess:` block.
- **the sync channel** — the SY row should show the 1 Hz square wave; the
  OneBox (`.obx.bin`) the same, plus the 14 s burst on XA0.
- **the LF band** — open the `.lf.bin` the same way.

Viewer help: SpikeGLX → Help, or <https://billkarsh.github.io/SpikeGLX/>.

**Optional: the Kilosort4 GUI**, for what SpikeGLX cannot show — Kilosort's own
whitened traces and its drift map, i.e. how much drift there is for `nblocks: 5`
(Neuropixels) or a `preprocess.motion` preset to correct, or none at all (`nblocks: 0`, the Utah array — see the note in
Step 2). It is also the way to look at a Blackrock `.ns6`, which SpikeGLX does
not open.

```bash
conda activate kilosort4
python -m kilosort              # the Kilosort4 GUI
```

GUI guide: <https://kilosort.readthedocs.io/en/latest/gui_guide.html>

You *can* sort from the Kilosort GUI too. Don't — the scripts below batch, log,
and record what they did in a session file you can read back six months later.

**Write what you learned into the session YAML.** Each system's block has two parts,
in this order in the templates: **`preprocess:`** -- what is done to the signal before
Kilosort -- and **`kilosort:`** -- what Kilosort itself does.

**`preprocess:`** (`neuropixels:` → `preprocess:`, `blackrock:` → `preprocess:`):

| key | what it decides |
|---|---|
| `method` | `catgt` (Neuropixels: band-pass, reference, `gfix`, tshift and the sync edges in one CatGT pass) or `spikeinterface`. CatGT that cannot run stops; it never switches by itself |
| `highpass_hz` / `lowpass_hz` | the band-pass, in Hz (300 / 10000) |
| `car_mode` | the common reference: `gblcar` (median across channels), `gbldmx` (demuxed mean, CatGT only) or `null`. This *is* the CAR -- Kilosort's own `do_CAR` is always off, and writing `do_CAR` under `kilosort:` is refused with a pointer here |
| `gfix` | CatGT's artifact removal: `null` off, or `[0.40, 0.10, 0.02]` (amplitude mV, slope mV/sample, recovery mV) for chewing, licking or cable artifacts |
| `phase_shift` | the ADC multiplexing correction (CatGT tshift) |
| `motion` | drift correction *before* Kilosort: `dredge` (the templates), `medicine`, `dredge_fast`, …, or `null` to leave it to Kilosort's `nblocks` |

**`kilosort:`** (`neuropixels:` → `kilosort:`, per probe under `by_probe:` in the
two-probe template; `blackrock:` → `kilosort:`) -- not the top-level `kilosort:`,
which the templates leave `{}`:

| key | what it decides |
|---|---|
| `bad_channels` | recording channel numbers to drop (rows of the binary, not array positions) |
| `highpass_cutoff` | Kilosort's own highpass, in Hz (default 300) |
| `nblocks` | Kilosort's drift correction: `0` off (the templates: DREDge corrects drift instead), `1` rigid, `5` five depth blocks (use this with `motion: null`). Ignored -- Kilosort sorts with `0` -- whenever `preprocess.motion` is set |
| `artifact_threshold` | zero out batches above this amplitude |
| `tmin` / `tmax` | sort only this window of the binary, in seconds |

---

## Step 2 — sort

### 2a. Write the session config

I have listed 4 templates for the session cases, you can **COPY, PASTE, RENAME** according to your own sessions.

| template | Utah array | Neuropixels | aligns systems |
|---|---|---|---|
| `session_template_1probe.yaml` | — (sync only) | spikes | yes |
| `session_template_2probes.yaml` | — (sync only) | spikes, **2 probes** | yes |
| `session_template_utah_only.yaml` | spikes | — (not recorded) | **no** |
| `session_template_utah_probe.yaml` | spikes | spikes | yes |

for example, if I record only with 1 neuropixel, I will copy the `session_template_1probe.yaml` and rename it into `session_Porthos_1probe.yaml` . Then update the dir and file name to your folder that stored the .bin file from your recording. And the blackrock synchronize pulse dir and file names: *.ns5

Next, from the repo folder, copy the template -- the command depends on the shell:

```powershell
# PowerShell (the rig's terminal: the prompt starts with PS). cp is its alias for Copy-Item
cp configs/session_template_1probe.yaml configs/session_Porthos_1probe.yaml
```

```bat
:: Command Prompt (cmd.exe) has no cp: use copy, with backslashes
copy configs\session_template_1probe.yaml configs\session_Porthos_1probe.yaml
```

On macOS/Linux the `cp` line works as written. Or copy the file in Explorer/Finder.

Here is one example for setting up the yaml file:

```yaml
blackrock_dir:   "Z:/Monkey Porthos/2026-08-13"     #dir pointing to the blackrock files, *ns6 or *ns5
neuropixels_dir: "Z:/Monkey Porthos/2026-08-13/Porthos_2026_08_13_g0/Porthos_2026_08_13_g0_imec0"  #dir pointing to the neuropixel files
```

Three rules worth knowing before you edit:

- **The two systems must not share a directory.** Everything derived from a
  recording lands in `<system>_dir/kilosort4/`, so a shared folder means shared
  outputs. Loading raises if they collide. `neuropixels_dir` is the SpikeGLX
  *probe* folder (`…_g0_imec0`), not the session folder.
- **Whether a system recorded is derived from its block.** To say a system did
  not record, delete its block — do not set a flag. A missing share must stay
  "recorded, files missing", which is reported loudly, rather than "never
  recorded", which would skip in silence.
- **Above a `# ---------- defaults` fence is what you edit; below it is what you
  leave alone unless you have clear reason to change the default .** 

Two probes of one run are two `bin_files:` entries, with an optional `by_probe:`
block for per-probe `kilosort:` settings. Each probe gets its own sort, its own
clock fit and its own output folder; `run_sorting_pipeline.py --probe 1` sorts one of them.

Drift correction is off for the Utah array (`blackrock.kilosort.nblocks: 0`):
Kilosort corrects drift by interpolating between neighbouring contacts, and at
400 µm pitch there is no neighbour — a nonzero shift estimate *attenuates* the
signal instead of moving it.

**Neuropixels drift is corrected one of two ways — switched by one line.** The templates use
**DREDge** (`motion: dredge`, `nblocks: 0`): on this lab's sessions it did better than
MEDiCINe and Kilosort's own correction.

| `preprocess.motion` | who corrects drift | figures beside the sorting |
|---|---|---|
| `null` | Kilosort, at `kilosort.nblocks` (set it to 5) | Kilosort's `drift_amount.png`, `drift_scatter.png` |
| `dredge` (the templates), `dredge_fast`, `medicine`, … | SpikeInterface, before Kilosort; Kilosort runs with `nblocks: 0` automatically, whatever the YAML says | `motion_drift_scatter.png` (before vs after), `motion_drift_amount.png` |

To go back to Kilosort's correction, set `motion: null` **and** `nblocks: 5` —
with `nblocks: 0` nothing would correct drift. While `motion` is set, `nblocks` is
overridden to 0 whatever it says, and the log says so. With CatGT, changing only
`motion` re-runs only the motion step — CatGT's output in
`preprocessed/catgt/` is reused.

Each preset writes into its own folder, so trying one after another never
overwrites the last:

```
<neuropixels_dir>/preprocessed/
    preprocess.json          which binary Kilosort reads now
    catgt/                   CatGT's output (motion: null sorts this one)
    motion_dredge/           <run>.motion.bin (+ .json record), drift.npz, the two figures
    motion_medicine/         the same, for MEDiCINe
```

Switching back to a preset whose folder is still there reuses it instantly.
Each `.motion.bin` is the size of the recording, though, so the log lists the
folders kept beside the one in use — delete one to free its space. The
*sorting* folder is one per probe and `export_folder_name`: re-sorting with
another preset into the same folder replaces the previous sorting, so name a
second folder (e.g. `kilosort4_medicine`) to keep both. `medicine` needs one extra package (see
Installation, step 1).

### 2b. Check it before sorting (no GPU)

Once the session file is written (2a), three checks, none of which needs a GPU:

```bash
python tools/check_env.py --config <session>               # env + inputs present
python run_sorting_pipeline.py --config <session> --dry-run
python run_sorting_pipeline.py --config <session> --sync-exam   # are the sync pulses there?
```

`--dry-run` resolves the channel map, names the binary and prints the exact
settings Kilosort would get — without sorting. It is the way to check a session
file before booking rig time.

`--sync-exam` extracts only the sync pulses — CatGT on the SpikeGLX run (the
probe's 1 Hz, the OneBox's 1 Hz, the 14 s burst on XA0), the NumPy detector on
Blackrock's `.ns5` (its 1 Hz and burst inputs) — counts each against the
recording's length, and prints `OK` / `MISSING` / `TOO FEW` per train. It
exits non-zero if any is missing or short, so it can gate a job. It writes only
to `<neuropixels_dir>/kilosort4/sync_exam/` and changes nothing the pipeline
reads, so it is safe right after a recording, before sorting. Needs CatGT on the
machine. A sort whose CatGT pass already found a pulse missing says so too: a
`WARNING sync pulses:` line under its `[ok]`, and `sync_edges` in `run_info.json`
(copied into the export's `sorting_summary_info.json` as `sync_edges_at_sorting`).

To watch the same thing happen one verb at a time, open
`notebooks/step1_run_sorting_stepbystep.ipynb`, then
`notebooks/step2_run_export_stepbystep.ipynb` after curation.

### 2c. In your terminal, cd to the SpikeSortingKilosort folder and run it

```bash
conda activate kilosort4
python run_sorting_pipeline.py --config session_Porthos_1probe
```

`--config` takes the session's name: a name that is not a file in the current
directory is looked up in `configs/`, and `.yaml` is optional — so the file stays
in `configs/` and you never type the folder. `--machine` is not needed on the
rig: it defaults to the platform (win32 → `windows_rig`).

| flag | what it does |
|---|---|
| `--config` | the session: a name looked up in `configs/` (`session_x`), or a path |
| `--machine` | profile in `configs/machines/`; defaults to the platform, so omit it on the rig |
| `--dry-run` | report the map, binary and settings; sort nothing |
| `--sync-exam` | extract only the sync pulses and report whether the 1 Hz and 14 s burst are there, per system; sort nothing, change nothing |
Don't use dry-run if you want to start real sorting.


This script **sorts and does nothing else** — no sync extraction, no LFP. That is
what lets it go to a cluster (`submit_pipeline.sh` for SLURM) while the rest stays
on the rig. It writes `<system>_dir/kilosort4/`, then stops and prints the exact
`phy` command for each stream it sorted.

---

## Step 3 — curate in Phy

Curation is manual. Run the command Step 2 printed:

On the terminal, cd to the output folder -- `kilosort4` unless the session's
`export_folder_name` names another (e.g. `kilosort4_medicine`):
```bash
conda activate phy
cd  <neuropixels_dir>/<export_folder_name>/
phy template-gui params.py
```

or directly

```bash
conda activate phy
phy template-gui <neuropixels_dir>/<export_folder_name>/params.py
```

For example, in the above case (`export_folder_name: kilosort4`), it's 
```bash
conda activate phy
phy template-gui "Z:/Monkey Porthos/2026-08-13/Porthos_2026_08_13_g0/Porthos_2026_08_13_g0_imec0/kilosort4/params.py"
```

Keep the double quotes whenever the path has a space (`Monkey Porthos`) —
without them the shell splits it into two arguments. The command Step 2 prints
is already quoted, so you can paste it as it is.


Phy writes `cluster_group.tsv`, whose labels override Kilosort's own
`cluster_KSLabel.tsv`. Everything below reads the human labels where they exist.

### If Phy fails with `FileNotFoundError` inside `kilosort4\.phy\` (Windows)

```
FileNotFoundError: [Errno 2] No such file or directory: '\\jeurissenlab.cns.nyu.edu\server\Shared\
NPix data\...\kilosort4\.phy\phy\apps\base\TemplateMixin\get_spike_template_amplitudes\func_code.py.d4682f...'
```

This is Windows' **260-character path limit**, not a broken sorting. Phy keeps a
cache in `.phy\` inside the sorting folder, nested several levels deep with long
hashed filenames (~130 characters). A sorting folder on the share is already long
— the SpikeGLX run name appears twice, once for the gate folder and once for the
probe folder — so the cache files go past 260 characters and Windows refuses to
create them. The error may show the server path (`\\jeurissenlab...`) even though
you opened `Z:\...`. In the case above the full path was 291 characters, so even
`Z:\` would only have shortened it to about 261.

Fix it in one of these ways, best first:

1. **Enable long paths on the machine (once, needs admin).** Python supports long
   paths as soon as Windows allows them. In an **admin** PowerShell:

   ```powershell
   New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
   ```

   Sign out and back in (or reboot). This fixes every session, including future
   ones with long run names.

2. **No admin rights: curate from a short path.** Copy the `kilosort4` folder to
   somewhere short and open Phy there:

   ```bash
   conda activate phy
   phy template-gui C:/phy/Tank0819/params.py
   ```

   Raw traces still load, because `dat_path` in `params.py` is an absolute path to
   the preprocessed binary. **When you are done, copy `cluster_group.tsv` and the
   other `cluster_*.tsv` files back** into the original `kilosort4` folder before
   running Step 4, or the export will not see your labels.

3. **Shorter folder names** for future recordings, e.g. a shorter top-level folder
   than `Practice spike sorting`. This only helps a little: the run name, which
   appears twice, is most of the length.

Whichever you choose, **delete `kilosort4\.phy\` before reopening Phy.** It is only
Phy's cache and is rebuilt automatically, but the failed attempt may have left it
half-written.

## Step 4 — Time alignment and export

Back in the **sorting** env — the waveform export reads the recording through
Kilosort's own preprocessing, so it needs Kilosort, which the `phy` env does not
have:

```bash
conda activate kilosort4
python run_exporting_pipeline.py --config session_Porthos_1probe
```

| stage | what it does |
|---|---|
| `extract_sync` | the 1 Hz train and the 14 s coded burst from each stream. CatGT where the machine has it, always the NumPy detector, and the two compared |
| `lfp` | the LF band, when `export_lfp: true` (on in the templates): ~7 GB per hour at 385 channels |
| `time_remapping` | coarse offset from the bursts, fine fit on the 1 Hz train, onto Blackrock time |
| `validate_remapping` | the same map checked against the **held-out** burst onsets; exits non-zero past `alignment_tolerance_s` (1 ms), so it can gate a batch job. Draws `export/figures/sync_overview.png`: the channels both systems recorded (1 Hz, eye, pupil, photodiode), 20 s on each system's own clock and then on Blackrock time, ±20 ms around an edge, and every 1 Hz edge's residual across the session |
| `export_results` | aligned spike times, metrics, figures |
| `waveforms` | a mean waveform per unit, in µV and centred on the spike, cut through Kilosort's own preprocessing from the binary it sorted (needs the `kilosort4` env) |



### What you get

```
<neuropixels_dir>/kilosort4/            the sorting (Kilosort's own layout)
                                        every sync edge file, Blackrock's included
                                        time_map.json (its map onto Blackrock time)
<blackrock_dir>/kilosort4/              only when the Utah array is sorted
                                        (nothing is written beside a sync-only .ns5)
                       export/
                           figures/                     units.pdf (a row per unit), overview.pdf
                                                        (page 1 = every unit's spikes on the probe; pages 2-3 = each unit's
                                                        mean waveform on the probe: one colour
                                                        per unit, then single red / multi light blue),
                                                        sync_overview.png (Neuropixels: what synchronization did)
                           sorting_summary_info.json    what ran, on what, from where
                           <recording>.sorted_spikes.mat  times, channel, unit, mean waveform
                           <recording>.waveforms.mat      per-spike snippets (when kept)
                           <lf recording>.lfp.mat         the LF band, on Blackrock time
                           units.csv                      one row per unit: label, rate, ISI, ...; x_um, y_um = where it sits on the probe
                           channel_positions.csv          every electrode: channel (as units.csv), x_um, y_um
```

`kilosort4` is the default name of that folder. Set **`export_folder_name`** in the
session to name it yourself — e.g. `kilosort4_medicine` — and a second sort of the
same recording (other drift correction, other settings) lands beside the first
instead of on top of it, with its own sync files, `export/` and `logs/`. `null`
keeps `kilosort4`. It is one folder name, not a path, and cannot be
`preprocessed`, which sits beside it and is shared by every sort; each sort's
waveform export checks the record beside the binary *it* read, so sorting one
variant does not invalidate another's waveforms.

Each `.mat` is named after the recording it came from — `<run>_t0.imec0.ap` for a
Neuropixels AP binary, the `.ns6` stem for Blackrock — so a file copied off the rig
still says which recording it is. `export/` holds only what you copy away;
Kilosort's own `.npy` arrays stay in `kilosort4/`.

One folder per system, and that is the whole tree — handing an analysis a sorting
means handing it a directory. The `.mat` products are MATLAB v7.3, readable by
`load()` in MATLAB and by h5py or `jlab_loader.load_product` in Python;
`sorted_spikes` carries the same fields the online `.nev` container does, so the
same downstream code segments both.

---

##  Installation — install on a new computer

Two conda environments, then this repo. They are separate on purpose: Phy pins an
old Qt stack that fights with Kilosort's, so putting both in one env breaks one of
them. The names below (`kilosort4`, `phy`) are the ones this repo expects — if you
call them something else, say so in the machine profile's `conda_envs:` block.

### 1. The sorting environment — `kilosort4`

```bash
conda create -n kilosort4 python=3.10
conda activate kilosort4
python -m pip install kilosort[gui]
```

Python **3.10 or newer**, because this repo requires it (Kilosort's own docs say
3.9, which is fine for Kilosort alone but too old here). The `[gui]` extra is what
makes `python -m kilosort` — the Kilosort GUI in Step 1 — work; drop it if you will never
open it.

**Then check the GPU, before anything else.** `torch` arrives as a Kilosort
dependency, and on Windows PyPI serves a **CPU-only** build: it imports fine,
sorts, and silently never touches the GPU.

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

If that prints `False`, replace torch with a CUDA build — pick the command from
<https://pytorch.org/get-started/locally/> for your CUDA version (the lab rig runs
cu128):

```bash
pip uninstall torch
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

This repo pins no torch build and installs none — which one you want is a
property of the box, and a pin here would go stale. It only *reports* which one
you ended up with, in 4e.

Kilosort4 install docs: <https://kilosort.readthedocs.io/en/latest/installation.html>

**Optional: MEDiCINe**, only for a session that sets `preprocess.motion: medicine` (the templates use DREDge, which needs nothing beyond this env). SpikeInterface
ships the preset but not the method, which is its own package:

```bash
conda activate kilosort4
pip install --dry-run medicine-neuro    # first: must not list torch
pip install medicine-neuro
python -c "import medicine; print('medicine ok')"
```

It needs `torch>=2.5`. If the dry run lists torch, your torch is older, and pip
would replace the CUDA build with a CPU-only one — upgrade torch from the CUDA
index first (the command above, with the cu128 URL), then install MEDiCINe, then
re-run the GPU check. `dredge` and `dredge_fast` need nothing extra.
`check_env.py --config <session>` reports a missing MEDiCINe as blocking for a
session that asks for it.

MEDiCINe docs: <https://jazlab.github.io/medicine/>

### 2. The curation environment — `phy`

Phy wants its Qt stack from conda rather than pip, so the dependencies go on the
`conda create` line:

```bash
conda create -n phy -y python=3.11 cython dask h5py joblib matplotlib numpy pillow \
    pip pyopengl pyqt pyqtwebengine pytest qtconsole requests responses \
    scikit-learn scipy traitlets
conda activate phy
pip install git+https://github.com/cortex-lab/phy.git
phy --version
```

This environment never runs the pipeline — it only opens `template-gui` on a
finished sorting in Step 3 — so this repo is not installed into it.

Phy install docs: <https://phy.readthedocs.io/en/latest/installation/>

### 3. This repo

```bash
git clone <this repo> && cd SpikeSortingKilosort
conda activate kilosort4
pip install --no-build-isolation -e ".[sorting,dev]"
```

`[sorting]` only declares `kilosort>=4.0`, which 4a already satisfied — installing
Kilosort **first** is what lets you choose the torch build instead of letting a
dependency resolver choose it for you. `[dev]` adds pytest.

Off the rig — laptop, HPC, anything without a GPU — leave both extras off:

```bash
pip install --no-build-isolation -e .
```

That covers config, sync extraction, alignment and the tests, with no conda env
and no Kilosort. Sorting and the waveform export need Kilosort — the export reads
the recording through Kilosort's own preprocessing — so run both drivers from the
`kilosort4` env.

`--no-build-isolation` keeps pip from building in a throwaway env that would
re-resolve numpy and torch behind your back.

### 3b. CatGT and TPrime (the Windows rig)

Two command-line tools from the SpikeGLX project, run by the pipeline where the
machine has them:

- **CatGT** preprocesses Neuropixels for `preprocess.method: catgt` (band-pass,
  `gblcar`, `gfix`, tshift) and extracts the sync edges in the same pass; it is also
  what `run_sorting_pipeline.py --sync-exam` runs.
- **TPrime** maps the spike times onto Blackrock time, interval by interval
  (`time_remapping`).

Neither is required everywhere. Without CatGT, preprocess with
`method: spikeinterface` (CatGT that cannot run stops and says so; it never switches
by itself) and the sync edges come from the NumPy detector. Without TPrime, the spike
times go through the least-squares line instead.

**Install** (Windows): download CatGT and TPrime from the SpikeGLX site,
<https://billkarsh.github.io/SpikeGLX/> (its command-line tools), and unzip both
under `C:\SpikeGLX\CommandLineTools\`, giving

```
C:\SpikeGLX\CommandLineTools\CatGTWinApp\CatGT-win\CatGT.exe
C:\SpikeGLX\CommandLineTools\TPrimeWinApp\TPrime-win\TPrime.exe
```

**Point the machine profile at the folders holding the executables** -- not at the
`.exe` itself. `configs/machines/windows_rig.yaml` already has exactly these:

```yaml
catgt_dir: "C:/SpikeGLX/CommandLineTools/CatGTWinApp/CatGT-win"     # holds CatGT.exe
tprime_dir: "C:/SpikeGLX/CommandLineTools/TPrimeWinApp/TPrime-win"  # holds TPrime.exe
```

(`catgt_dir` may also hold CatGT's `runit.bat`/`runit.sh`, as on Linux.) Then
`python tools/check_env.py` (step 5) reports both as found, or names what is lost
without each. Their manuals:
[CatGT](https://billkarsh.github.io/SpikeGLX/More_help/CatGT_ReadMe.html),
[TPrime](https://billkarsh.github.io/SpikeGLX/help/syncEdges/Sync_edges/).

### 4. Add a machine profile


`configs/machines/<name>.yaml` holds **only facts about the box** — never data
paths, which belong in the session file. `windows_rig.yaml` and `hpc.yaml` are
tracked; a new laptop needs its own:

```yaml
# configs/machines/mac.yaml
cache_dir: "~/ephys/cache"   # Kilosort's temp.dat -- a LOCAL SSD, never the share
catgt_dir: null
tprime_dir: null
device: "cpu"
```

If you named the two environments something other than `kilosort4` and `phy`, this
is where that is written down:

```yaml
conda_envs:
  sorting: ks5              # shorthand for {name: ks5}
  curation:
    name: phy2
    path: "D:/envs"         # the directory HOLDING the env -> D:/envs/phy2
```

`--machine` defaults to the platform (darwin→`mac`, win32→`windows_rig`, else
`hpc`), overridable with `SPIKESORTING_MACHINE`. Both drivers add `src/` to
`sys.path` themselves, so a checkout runs with no install at all if you prefer.

### 5. Check what you ended up with

```bash
python tools/check_env.py                             # this machine
python tools/check_env.py --machine windows_rig       # another machine's profile
python tools/check_env.py --config <s>               # also checks the inputs
```

It reports every gap with the stages that gap disables and the exact command that
fixes it — including the CPU-only torch wheel from 4a, which is invisible until
you ask. Read-only, installs nothing, never runs `conda activate` (so it works on
a fresh Windows box whose execution policy still blocks that), and exits non-zero
on anything required, so it can gate a batch job.

### 6. Prove it works

The demo runs the whole pipeline on the official Kilosort4 example recording —
no rig data needed. Run `notebooks/setup_demo_data.ipynb` once (~1 GB recording
plus a channel map), then:

```bash
conda activate kilosort4
python run_sorting_pipeline.py   --config session_demo_1probe
python run_exporting_pipeline.py --config session_demo_1probe
```

`configs/session_demo_1probe.yaml` is an ordinary session config. Nothing in the
code branches on it being "the demo".

Tests — the pure-compute layer, which needs no GPU, no Kilosort, no
SpikeInterface and no real data:

```bash
python -m pytest tests/ -q
python -m pytest tests/test_align.py -q
python -m pytest tests/ -k "offset or drift" -q
```

### Where things run

| | Windows rig | HPC (Linux) | macOS laptop |
|---|---|---|---|
| Sorting (CUDA) | yes | yes | no |
| CatGT / TPrime | yes | not assumed | no |
| Sync extraction | CatGT + NumPy | NumPy fallback | NumPy fallback |
| Tests, alignment | yes | yes | yes |
| Export (needs Kilosort, for the waveforms) | yes | yes | in a `kilosort4` env |

The stages are independent — sorting reads no edge files, extraction needs no
sorter — which is what lets the GPU half go to a cluster while the CatGT/TPrime
half stays on the rig. The exporting driver always runs every stage; one that
has nothing to do yet says so and is skipped, so running it before sorting
extracts the pulses and leaves the export for later:

```bash
# rig: CatGT and TPrime both live here; export_results finds no sorting yet
python run_exporting_pipeline.py --config <s>
# cluster: the GPU work (Linux defaults to --machine hpc)
python run_sorting_pipeline.py   --config <s>
# rig, kilosort4 env: reads the .txt edge files plus spike_times.npy
python run_exporting_pipeline.py --config <s>
```

---

## Extra 1 — probe files (channel maps)

**One rule: the recording's own map wins.** For Neuropixels, `setup_probe` reads
`~snsGeomMap` from the `.meta` beside the binary being sorted, and only falls back
to `neuropixels.probe_file` when the meta predates it. For Blackrock there is no
such file, so `blackrock.probe_file` is **required** — nothing here guesses a Utah
wiring, because real arrays are rarely wired in channel order and a wrong map puts
units on the wrong electrodes with nothing downstream able to tell.

One key per system, whatever the format: `probe_file` is read by extension —
`.cmp` (the array's own wiring map), `.json` (built here) or `.mat` (an older
Kilosort channel map).

```bash
python tools/make_probe.py neuropixels --meta <run>_t0.imec0.ap.meta --out configs/probes/np_<session>.json --plot
python tools/make_probe.py utah --cmp array.cmp --out configs/probes/utah_<array>.json --plot
python tools/make_probe.py from-mat --mat configs/probes/NeuroPix1_default.mat --out configs/probes/np1.json
python tools/make_probe.py show --probe configs/probes/utah_<array>.json --plot
```

**Always pass `--plot` the first time.** Validation catches structural mistakes
(duplicate channels, overlapping contacts, wrong `n_chan`); whether the map matches
how the array is actually wired is something only the picture can tell you.

A relative `probe_file` resolves against the repo, so `configs/probes/x.json`
works from any working directory. `notebooks/build_probe_config.ipynb` builds and
inspects one interactively.

---

## Extra 2 — when a stage skips or fails

Both drivers print one line per stage:

```
[ok] sort_with_kilosort(neuropixels)
       247 units, 1.2 M spikes
[--] extract_lfp(neuropixels)
       export_lfp is false
[!!] validate_remapping(neuropixels)
       ValueError: burst residual 3.1 ms exceeds tolerance
```

`[--]` is not an error — a verb returns `None` when the session says not to run,
and the indented line under it is the reason. Common ones:

| the reason line | what it means |
|---|---|
| `export_lfp is false` | turn it on in the session, or `--export-lfp` for one run |
| `no blackrock paths declared in the session` | that system has no block, so it did not record |
| `kilosort_on_blackrock is false` | the session says keep the recording, do not sort it |
| `blackrock is the reference timebase; nothing to map it onto` | expected — Blackrock is what everything else is mapped onto |
| `only one system declared, so there is nothing to align against` | no second clock, so alignment and its validation both skip |
| `unknown setting 'export_figure'` | a typo; the error names the closest real key. Every removed key raises rather than being ignored |
| unresolved `{placeholder}` | a `{name}` no longer defined. Only `{blackrock_dir}` and `{neuropixels_dir}` exist |
| neo raises on a timestamp jump | set `blackrock.gap_tolerance_ms`; most real PTP files need it. Above the tolerance the recording splits into segments, and `allow_segments` decides whether that is acceptable |
| both systems share a directory | point `neuropixels_dir` at the `…_imec<n>` folder holding the `.ap.bin` |
| `MatLockedError: cannot write …\x.lfp.mat: another program has it open` | a notebook kernel (or HDFView) still holds that export open. Restart or shut down the kernel, then run again. The step-3/4 notebooks read each file and close it, so they no longer hold it |

A few traps that do *not* announce themselves:

- **`cache_dir` must be a local SSD**, never the network share. Kilosort's
  `temp.dat` is the size of the recording.
- **An env you cannot write to can hang on Windows** while importing
  SpikeInterface, as numba tries to cache inside it. The pipeline sends numba to
  `<cache_dir>/numba` instead; set `NUMBA_CACHE_DIR` to choose another folder, or
  when you import SpikeInterface outside the pipeline.
- **Two sessions pointed at one directory share every output**, and publishing
  merges rather than clobbers — leaving a blend of two sortings. Point each
  recording at its own folder.
- **Spike times from Kilosort are sample indices**, not seconds, and the real
  sample rate is not the nominal one (29,999.86 Hz measured here — 51 ms of error
  across a 3 h session). `nsp_time_map.json` carries the measured fit; anything
  that divides by 30000 is wrong.

---

## Layout

```
run_sorting_pipeline.py      part 1: sort, and nothing else
run_exporting_pipeline.py    part 2: sync, LFP, alignment, export
submit_pipeline.sh           the same two, under SLURM

configs/                     session_*.yaml (what recorded, and where)
  machines/                  <name>.yaml (facts about the box)
  probes/                    channel maps

src/spikesorting/
  pipeline.py                the verbs, in workflow order -- start here
  _config.py                 SessionConfig, MachineProfile, load_session_config
  _io/  _sync/  _probes/  _export/  _plots/

tools/                       check_env.py, make_probe.py, doctor.py (not stages)
notebooks/                   one verb per cell, same order as the runners
tests/                       pure-compute; no GPU, no sorter, no real data
```

`src/spikesorting/pipeline.py` is the one file to read. Everything underscore-
prefixed below it is machinery.

```python
config = load_session_config(session, machine)   # reads YAML; loads no data

sort_with_kilosort(config, system)               # pipeline 1, and all of it

extract_sync(config, system)      extract_lfp(config, system)
time_remapping(config, system)    validate_remapping(config)
export_results(config, system)    export_waveforms(config, system)
```

Every verb takes `system` (`"neuropixels"` or `"blackrock"`), returns a real value
rather than a status wrapper, and returns `None` when the session says not to run
— which is why both runner scripts are flat lists with no branching.
