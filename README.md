# Acoustic deepfake robustness

This CPU-oriented study asks whether physical acoustic augmentation helps classify the **origin** of speech after re-recording. Human speech is real and synthetic speech is fake, including after playback; fake is the positive class. Playback itself is not the label. The experiment has not yet been run.

## Environment

Python 3.12 and FFmpeg with `libopus` are required. The locked environment can be installed with `uv sync --locked`; alternatively, use `python -m pip install -r requirements.txt` in a Python 3.12 virtual environment. `requirements.txt` is exported from `uv.lock` and includes development test dependencies. FFmpeg is a system dependency and is not installed by pip. Regenerate the export with `uv export --locked --no-emit-project --group dev --no-hashes -o requirements.txt` after changing dependencies.

## Initial inventory

Local dataset paths default to `data/` and can be changed with `--data-root`. Run the potentially long scan yourself:

```sh
uv run --locked python scripts/inventory_dataset.py --data-root data
```

This writes the decoded-audio inventory, exact duplicate groups and summary to `reports/inventory/`. It does not establish dataset provenance, clean/replay correspondence or leak-free splits. Manifest generation and the shortcut audit are separate steps below. Continue section 1 of `TODO.md` after inspecting its output. Raw data, caches and checkpoints are excluded from Git.

## Section 1 audit

The local inventory and its provenance limitations are described in `reports/inventory/provenance.md`. Manifests are selected with `uv run --locked python scripts/make_manifests.py`; regenerate them only deliberately, before the protocol freeze. Replay clips frequently require padding, so the current preprocessing repeats short clips and records the unpadded length. Run the longer feature-choice and shortcut audit yourself:

```sh
MPLCONFIGDIR=/tmp/aurigin-matplotlib uv run --locked python scripts/audit_dataset.py --data-root data
```

It writes per-clip measurements, AUCs, plots and supporting EDA data under `reports/`. The section remains incomplete until the outputs and limitations are reviewed.

Verify the saved inventory, manifest membership, preprocessing counts and shortcut AUCs without rereading raw audio with `uv run --locked python scripts/verify_audit.py`. This does not independently rerun the DSP or verify the raw audio.
