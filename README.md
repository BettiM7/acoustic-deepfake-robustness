# Acoustic deepfake robustness

This CPU-oriented study asks whether physical acoustic augmentation helps classify the **origin** of speech after re-recording. Human speech is real and synthetic speech is fake, including after playback; fake is the positive class. Playback itself is not the label. The narrative results are in `reports/results.md`; all reports live in `reports/` (see the table below), and the slides are in `presentation/`.

A small CNN on log-mel features is trained on 4,000 clean FoR-2sec clips under six conditions (no augmentation, room, noise, device, Opus codec, full chain), each with three matched seeds, and scored once on the clean FoR-2sec test set and the re-recorded FoR-rerec test set after a tagged protocol freeze. Post-hoc controls, designed after that scoring, are reported separately and labelled as such.

## Start here

The method fits across six files in `src/acoustic_deepfake_robustness/`, all
settings in `configs/experiment.yaml`:

| File | What it does |
|---|---|
| `data.py` | Loads a clip as mono 16 kHz, cuts or repeat-pads it to 2 s, applies the peak ceiling |
| `augmentations.py` | Room, noise, device filters and Opus, the chain that orders them, and the seeded 50% gate per clip and epoch |
| `features.py` | Log-mel front end (25 ms Hann, 10 ms hop, 80 bands, 0–8 kHz) and global normalization |
| `model.py` | The CNN: three Conv–BN–ReLU–pool blocks and one logit |
| `train.py` | One condition and seed: training loop, clean-validation scoring, checkpoint on lowest validation loss |
| `evaluate.py` | EER, ROC-AUC and the clean-validation cutoff |

Everything else supports these: `scripts/` holds the audits, run and scoring drivers, verification
and analysis; `exploratory.py` adds the post-hoc conditions; the freeze tags and verification
reports below only show that the runs used the code and data they claim.

## What a clone contains

| Tracked | Not tracked (stays local) |
|---|---|
| Code, config, manifests, `uv.lock`, tests | FoR and augmentation audio (`data/`) |
| Per-run records: config and manifest hashes, `environment.json`, `history.json`, validation and held-out per-clip scores and metrics | Checkpoints (`*.pt`), per-epoch augmentation logs, codec cache |
| All reports, figures with their plotted data, the deck | |

Without the audio and checkpoints, a clone can check the saved records and rebuild the tables
and figures from the saved scores:

```sh
uv run --locked python scripts/verify_audit.py
uv run --locked python scripts/analyze.py results
uv run --locked pytest -q
```

`scripts/verify_runs.py` and `scripts/verify_scores.py` need the local checkpoints and
augmentation logs. Without them they list what is missing and exit with status 2, leaving the
saved verification reports unchanged.

## Which tag reproduces what

Training and held-out scoring refuse to run unless the named freeze tag is at HEAD and the
protocol paths (`src/`, `configs/`, `manifests/`, `pyproject.toml`, `uv.lock`) match it, so
rerun each study from its own tag:

| Study | Runs | Freeze tag | Freeze record |
|---|---|---|---|
| Main experiment | 6 conditions × seeds 0, 42, 1234 in `runs/` | `protocol-freeze-20261202-r2` | `reports/pipeline/protocol_freeze.json` |
| Post-hoc exploratory controls | 3 conditions × 3 seeds in `runs/exploratory/` | `exploratory-freeze-20261203` | `reports/exploratory/protocol_freeze.json` |
| Post-hoc follow-up controls | 4 conditions × 3 seeds in `runs/followup/` | `followup-freeze-20261203-r2` | `reports/followup/protocol_freeze.json` |

For example, `git checkout protocol-freeze-20261202-r2`, then follow the steps below. The
earlier tags without `-r2` are superseded freezes, kept because the freeze records list them in
their history. Later commits extend `src/` with the post-hoc conditions and front ends;
`reports/exploratory/main_condition_check.json` records that the newer code reproduces the
main runs' logged augmentation draws on the clips checked (its scope is stated in the file).
Rerunning the main experiment should still start from its own tag.

## Environment

Python 3.12 and FFmpeg with `libopus` are required. The locked environment can be installed with `uv sync --locked`; alternatively, use `python -m pip install -r requirements.txt` in a Python 3.12 virtual environment. `requirements.txt` is exported from `uv.lock` and includes development test dependencies. FFmpeg is a system dependency and is not installed by pip. Regenerate the export with `uv export --locked --no-emit-project --group dev --no-hashes -o requirements.txt` after changing dependencies.

All audio, augmentation, feature, model, training and evaluation settings are in
`configs/experiment.yaml`. Changing codec-related settings changes the cache
identity and requires rebuilding affected entries before use.

## Initial inventory

Local dataset paths default to `data/` and can be changed with `--data-root`. The scan reads every clip and can take a while:

```sh
uv run --locked python scripts/inventory_dataset.py --data-root data
```

This writes the decoded-audio inventory, exact duplicate groups and summary to `reports/inventory/`. It does not establish dataset provenance, clean/replay correspondence or leak-free splits. Manifest generation and the shortcut audit are separate steps below. Raw data, caches and checkpoints are excluded from Git.

## Dataset and shortcut audit

The local inventory and its provenance limitations are described in `reports/inventory/provenance.md`. Manifests are selected with `uv run --locked python scripts/make_manifests.py`; regenerate them only deliberately, before the protocol freeze. Replay clips frequently require padding, so the current preprocessing repeats short clips and records the unpadded length. The feature-choice and shortcut audit reads the selected clips and can take a while:

```sh
MPLCONFIGDIR=/tmp/aurigin-matplotlib uv run --locked python scripts/audit_dataset.py --data-root data
```

It writes the shortcut audit (per-clip measures, AUCs, distributions, preprocessing counts) to `reports/audit/` and the feature-choice EDA to `reports/eda/`.

Verify the saved inventory, manifest membership, preprocessing counts and shortcut AUCs without rereading raw audio with `uv run --locked python scripts/verify_audit.py`. This does not independently rerun the DSP or verify the raw audio.

## Codec-only cache

To precompute one decoded Opus result at each bitrate for every training clip,
run (about 1.54 GB of samples, plus file overhead):

```sh
uv run --locked python scripts/build_codec_cache.py --data-root data --cache-dir data/codec_cache
```

Entries are keyed by prepared waveform, source path, bitrate, transform settings
and FFmpeg build; existing entries are checked and reused, so an interrupted run
can be restarted. The script verifies each original waveform against the training
manifest and fails on a codec or cache error. This cache is only for codec-only
augmentation. The full chain must encode after its freshly sampled acoustic
effects; applying these cached clean-clip outputs there would change the chain.
Training passes a per-clip cache loader for the codec-only condition; full-chain
codec processing is online.

For a full read-only coverage and integrity check, run:

```sh
uv run --locked python scripts/verify_codec_cache.py
```

It checks source hashes, cache keys, array checksums and unexpected entries, and
writes a report on success. It does not independently regenerate codec outputs.

## Training and evaluation

Fit the scalar log-mel normalization **once**, on the clean training manifest only, and pass the same file
to every condition and seed:

```sh
uv run --locked python -m acoustic_deepfake_robustness.train fit-normalization \
  --data-root data --output runs/normalization_v3.json
```

Train one condition and seed (`--cache data/codec_cache` is required for `codec`).
Experiment runs must name the freeze tag; training refuses to start unless that tag
points at HEAD and nothing under `src/`, `configs/`, `manifests/`, `pyproject.toml`
or `uv.lock` differs from it (tracked or untracked). Other uncommitted files, such as
reports, notes or earlier run folders, are counted in `environment.json` but do not
block or dirty a run. `--allow-unfrozen` exists for smoke and debugging runs only and
records `freeze_tag: null`.

```sh
uv run --locked python -m acoustic_deepfake_robustness.train train \
  --data-root data --normalization runs/normalization_v3.json \
  --condition baseline --seed 0 --output runs/baseline_seed0 --freeze-tag TAG
```

To run every condition and seed, use the runner. It checks the freeze tag first,
skips runs already complete at that tag, and stops (without deleting anything) if a
run folder is incomplete or from another tag; move such a folder aside and rerun.
Each run is a separate training process, so its tqdm progress bar shows as usual.
It finishes by running `scripts/verify_runs.py`. Preview with `--dry-run`:

```sh
uv run --locked python scripts/run_experiments.py
```

After training, score the held-out sets (requires `reports/analysis_plan.md`, a passed run
verification and the freeze tag at HEAD), verify the saved scores, then build tables and figures.
`analyze.py signals` needs no scores (spectral shift and shortcut check):

```sh
uv run --locked python scripts/score_runs.py
uv run --locked python scripts/verify_scores.py
uv run --locked python scripts/analyze.py results
uv run --locked python scripts/analyze.py signals
```

`scripts/verify_runs.py` can also be run on its own at any time; it checks each run
against the freeze record and that all conditions of a seed saw the same clips,
labels and gates, and writes `reports/pipeline/run_verification.json`.

A run directory holds copies and hashes of the config (YAML and resolved values) and
all manifests, the normalization file, `environment.json` (software versions, CPU,
git commit, tags at HEAD, freeze tag, a protocol dirty flag with the changed paths, and a count of other changes), per-epoch augmentation logs with every clip's gate and
sampled parameters, `history.json`, clean-validation scores and metrics,
`checkpoint.pt` (lowest clean-validation loss, the only one used for results) and
`last_checkpoint.pt` (final epoch, kept only for the optional descriptive last-epoch
note in the results analysis). Every audio read is checked against its manifest hash. Existing run
directories are never overwritten.

W&B logging is opt-in: add `--wandb-project NAME` (and optionally `--wandb-entity`).
It sends per-epoch training and validation losses only; local run files remain the
record. Without the flag nothing is sent.

Score a selected checkpoint on a held-out set only after the tagged protocol freeze:

```sh
uv run --locked python -m acoustic_deepfake_robustness.evaluate \
  --checkpoint runs/baseline_seed0/checkpoint.pt --manifest manifests/replay_test.csv \
  --data-root data --output runs/baseline_seed0/replay --freeze-tag TAG
```

For `clean_test.csv` and `replay_test.csv`, scoring requires the same tag at HEAD and
refuses a checkpoint whose `environment.json` does not show it was trained at that
tag and commit with `git_dirty: false`.

Scoring checks the configuration and manifest identities against the checkpoint,
known train/validation/test overlap and explicit exclusions; it does not check the
git tag or prove the absence of unknown source overlap. EER is computed from each
set's own scores and is not a decision rule. Balanced accuracy and both error types
use the clean-validation cutoff: the observed score where false-positive and
false-negative rates are closest, taking the higher cutoff on ties. Fake is positive.

Model size and timing: `uv run --locked python scripts/measure_model.py`.

## Reports

| Folder | Contents |
|---|---|
| `reports/inventory/` | Decoded-audio inventory, duplicate groups, provenance notes |
| `reports/eda/` | Feature-choice EDA (`feature_choices.md`) with figures and data |
| `reports/audit/` | Shortcut audit and preprocessing counts |
| `reports/dsp/` | Augmentation assets, signal effects, timing (`README.md`) |
| `reports/pipeline/` | Normalization, model measurement, smoke run, freeze record, run verification |
| `reports/heldout/` | Held-out scoring record and score verification |
| `reports/results/` | Main results tables, per-seed paired differences and figures (`analyze.py results`) |
| `reports/signals/` | Spectral shift and shortcut check after augmentation (`analyze.py signals`) |
| `reports/exploratory/` | Post-hoc controls: freeze record, results, input sensitivity, split shift, noise diagnostics and listening check |
| `reports/followup/` | Post-hoc follow-up controls: freeze record and results (`README.md`) |
| `reports/results.md` | Narrative results for all of the above |
| `reports/analysis_plan.md`, `reports/exploratory_analysis_plan.md` | Analysis plans written before the corresponding scoring |

## Presentation

`presentation/` holds the interview deck (`acoustic_augmentation_robustness.pptx`, with a
PDF copy). Every number and figure in it comes from the saved results above.
`presentation/technical_notes.pdf` follows the deck section by section with the full numbers
per seed and the data file behind each table.
