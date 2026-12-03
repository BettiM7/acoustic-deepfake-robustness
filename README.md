# Acoustic deepfake robustness

This CPU-oriented study asks whether physical acoustic augmentation helps classify the **origin** of speech after re-recording. Human speech is real and synthetic speech is fake, including after playback; fake is the positive class. Playback itself is not the label. The narrative results are in `reports/results.md`; all reports live in `reports/` (see the table below).

## Environment

Python 3.12 and FFmpeg with `libopus` are required. The locked environment can be installed with `uv sync --locked`; alternatively, use `python -m pip install -r requirements.txt` in a Python 3.12 virtual environment. `requirements.txt` is exported from `uv.lock` and includes development test dependencies. FFmpeg is a system dependency and is not installed by pip. Regenerate the export with `uv export --locked --no-emit-project --group dev --no-hashes -o requirements.txt` after changing dependencies.

All audio, augmentation, feature, model, training and evaluation settings are in
`configs/experiment.yaml`. Changing codec-related settings changes the cache
identity and requires rebuilding affected entries before use.

## Initial inventory

Local dataset paths default to `data/` and can be changed with `--data-root`. Run the potentially long scan yourself:

```sh
uv run --locked python scripts/inventory_dataset.py --data-root data
```

This writes the decoded-audio inventory, exact duplicate groups and summary to `reports/inventory/`. It does not establish dataset provenance, clean/replay correspondence or leak-free splits. Manifest generation and the shortcut audit are separate steps below. Raw data, caches and checkpoints are excluded from Git.

## Dataset and shortcut audit

The local inventory and its provenance limitations are described in `reports/inventory/provenance.md`. Manifests are selected with `uv run --locked python scripts/make_manifests.py`; regenerate them only deliberately, before the protocol freeze. Replay clips frequently require padding, so the current preprocessing repeats short clips and records the unpadded length. Run the longer feature-choice and shortcut audit yourself:

```sh
MPLCONFIGDIR=/tmp/aurigin-matplotlib uv run --locked python scripts/audit_dataset.py --data-root data
```

It writes the shortcut audit (per-clip measures, AUCs, distributions, preprocessing counts) to `reports/audit/` and the feature-choice EDA to `reports/eda/`.

Verify the saved inventory, manifest membership, preprocessing counts and shortcut AUCs without rereading raw audio with `uv run --locked python scripts/verify_audit.py`. This does not independently rerun the DSP or verify the raw audio.

## Codec-only cache

To precompute one decoded Opus result at each bitrate for every training clip,
run the following yourself (about 1.54 GB of samples, plus file overhead):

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
.venv/bin/python scripts/verify_codec_cache.py
```

It checks source hashes, cache keys, array checksums and unexpected entries, and
writes a report on success. It does not independently regenerate codec outputs.

## Training and evaluation

Long runs are handed to the user (see `AGENTS.md`). Fit the scalar log-mel
normalization **once**, on the clean training manifest only, and pass the same file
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
| `reports/pipeline/` | Normalization, model measurement, smoke run, freeze record, run verifications |

## Presentation

`presentation/` holds the interview deck (`acoustic_augmentation_robustness.pptx`, with a
PDF copy), built only from the saved results above. `presentation/README.md` has the rebuild
commands, the evidence ledger and what was and was not checked.
