# Section 3 implementation notes

The model detects speech origin: fake is positive, including after playback. No experiment results or test scores have been produced by this implementation.

Fit the scalar normalization **once**, using only the official training manifest. Its output must be passed unchanged to every condition and seed. Run this only when prepared to follow the repository's handoff rule for executions exceeding one minute:

```bash
.venv/bin/python -m acoustic_deepfake_robustness.train fit-normalization \
  --data-root "$DATA_ROOT" --output runs/normalization_v3.json
```

After section 4 verification and authorization for training, an example training command is:

```bash
.venv/bin/python -m acoustic_deepfake_robustness.train train \
  --data-root "$DATA_ROOT" --normalization runs/normalization_v3.json \
  --condition baseline --seed 0 --output runs/baseline_seed0
```

The codec-only condition additionally requires `--cache` pointing to the verified codec cache. For every condition, the checkpoint with lowest clean-validation loss is selected. Per-clip gate and transform metadata are written for each epoch. The run directory contains copies and hashes of the manifests and config, plus the normalization artifact, environment, history, validation scores and checkpoint.

Only after the section 4 tagged freeze, an example scoring command is:

```bash
.venv/bin/python -m acoustic_deepfake_robustness.evaluate \
  --checkpoint runs/baseline_seed0/checkpoint.pt --manifest manifests/replay_test.csv \
  --data-root "$DATA_ROOT" --output runs/baseline_seed0/replay
```

Scoring checks the current configuration, the evaluation manifest against its training-time identity, snapshots of all manifests, known train/validation/test overlap, and explicit exclusions. It does not itself verify the git tag or prove absence of unknown source overlap. EER is computed from each scored distribution and is not a deployed threshold. Balanced accuracy and both class-specific errors use the clean-validation cutoff, selected by the closest false-positive and false-negative rates with the higher cutoff on ties.

Synthetic fixture tests cover these mechanics; they do not substitute for the section 4 smoke run, a protocol freeze or the full six-condition comparison. The model-only timing in `model_measurement.json` excludes features and input loading.

A short loader integration check is available as `.venv/bin/python scripts/check_section3_loader.py`; it uses four balanced training clips, one reviewed RIR and one reviewed noise file, and checks the real codec cache and online full-chain codec. It writes a new report and refuses to overwrite one. The saved run is `section3_loader_check.json`; its scope is narrower than the later six-condition smoke and full experiments.

The clean-training normalization has now been fitted locally as `runs/normalization_v3.json`. Its configuration and manifest hashes, moments and independent recomputation are recorded in `section3_normalization.json` (current artifact plus the history of versions 1–3). The artifact is ignored by Git; regenerate it if absent and verify its hashes before training.

Normalization version 3 includes the effective audio/feature configuration hash and verifies each decoded training file against its manifest identity during the fit. Earlier normalization artifacts are retained as predecessors but lack one or both checks; current training requires version 3. Runs save both the original YAML and the resolved settings actually used, and scoring checks both identities.

Each training, validation and scoring audio read checks the decoded waveform against its manifest hash. This detects changed files but cannot establish speaker or source independence.

Runs also save `last_checkpoint.pt` (role `last_epoch_descriptive_only`, with that epoch's own clean-validation cutoff). It is never used for selection; it exists only for the optional descriptive last-epoch replay note in section 6. `checkpoint.pt` remains the selected lowest-clean-validation-loss model. `environment.json` records the CPU model, git commit and a dirty flag (true if tracked changes or untracked non-ignored files exist), so a run can be checked against the frozen tag. Model size and timing are reproduced with `scripts/measure_model.py`.
