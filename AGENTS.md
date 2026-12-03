# AGENTS.md

## Mission and sources of truth

Build a small, defensible CPU-friendly experiment for Aurigin.ai's master's thesis interview: **can physically motivated acoustic augmentation improve real-vs-synthetic speech classification after unseen physical re-recording?** Replayed human speech is real; replayed synthetic speech is fake. This is origin detection, not replay detection.
 
- Follow the interview requirements ([original email](literature/original_email.txt)) and the user's latest explicit decisions first.
- Read [TODO.md](TODO.md) for execution order and completion criteria. The study is re-implemented and rerun, and the presentation is built from scratch.
- When coding, prefer straightforward implementations that are easy to read.
- All intermediate reports on results go in the single `reports/` folder.

## Scope and fixed starting protocol

| Component | Default |
|---|---|
| Data | Official FoR-2sec train/validation; official FoR-rerec test; clean FoR-2sec test reference |
| Sampling | Seed `20261127`; 4,000 train and 1,000 validation, each 50/50 real/fake, fixed manifest |
| Audio | Mono, 16 kHz, exactly 32,000 samples; first 2 s, right-padded (padding type decided by the padding audit); peak ceiling 0.99, attenuation only |
| Room | 16 measured BUT ReverbDB RIRs across several rooms, causal FFT convolution, trimmed at 1% of peak, energy-normalized |
| Noise | 37 speech-free MUSAN noise recordings, SNR uniform 10–30 dB, measured at mix before mic over the non-padded part of the speech |
| Device | Separate causal 2nd-order Butterworth SOS: speaker HP 100–300 Hz / LP 3.5–7 kHz; mic HP 50–150 Hz / LP 5–7.8 kHz |
| Codec | FFmpeg/libopus via Ogg, mono, 12/24/48 kbps, VBR, audio application, 20 ms frames, compression 10, no packet loss; pre-computed variants per training clip |
| Augmentation | One label-independent 50% gate per clip/epoch from its own RNG stream; baseline never augmented; full chain shares one gate |
| Features | Log-mel power, Hann 400 samples, hop 160, FFT 512, 80 HTK bins, 0–8 kHz, center=False, log floor 1e-10, global mean/std fitted on clean train only, excluding padded frames |
| Model | 3 Conv–BN–ReLU–2×2 pool blocks, 16/32/64 channels, global average pooling, one logit; ~23.5k params, inference model <1 MB |
| Training | Adam 0.001, BCEWithLogitsLoss, batch 64, 20 epochs, lowest clean validation loss checkpoint |
| Runs | Baseline / room / noise / device / codec / full; one matched seed first, seeds `0`, `42`, `1234` if feasible |
| Metrics | EER primary; ROC-AUC, balanced accuracy, fake-as-real and real-as-fake errors at the clean-validation cutoff |

These are proposed design choices, not tuned optima. Audit actual data and dependencies before committing to settings. Use one simple config rather than hardcoding values in multiple places. Keep feature normalization fixed across runs; do not add per-frequency CMVN. A mild peaking EQ or alternative scalar gain treatment is a possible pre-freeze refinement only, not part of the PDF defaults. Record the rationale if adopted.

## Non-negotiable scientific rules

- Never fabricate results, timings, dataset properties, source citations or completed work. Label illustrative plots and hypotheses; report negative and inconclusive findings.
- Prevent leakage: inventory the official splits, find exact duplicates by content hash within and across splits, and check clean/replay correspondence only where filenames or metadata give a reliable identifier. Do not attempt speaker or synthesis-system attribution. Exclude verified overlap from the primary held-out evaluation and log every exclusion with its reason. If identity cannot be established, state it as a limitation and do not claim leakage-free splits or paired test clips. Do not use test data, target-derived RIRs or test metrics for parameter selection, checkpoint selection or normalization.
- Guard against shortcuts: audit padding by split and label before training, and run the shortcut audit (level, silence, padding, bandwidth, DC, clipping) described in TODO.md. Report cues that separate the classes; do not remove them.
- Keep the six conditions comparable: same clean examples, architecture, optimizer, steps, initialization and sample order within each matched seed. Separate RNG streams for sampling, model initialization, training order, the augmentation gate and augmentation parameters, so every condition augments exactly the same clips in each epoch. Use a shared gate for the complete chain; do not independently gate its stages in the main experiment.
- Maintain physical order: `speaker → room → noise → microphone → codec`. In device-only mode, apply both device filters without the other stages. Measured RIRs already contain their measurement loudspeaker and microphone responses: room-only is not "room without device", and the full chain may double-count device coloration. Do not attribute a full-chain vs room-only difference purely to device effects. A linear response is a proxy, not a calibrated physical device.
- Define fake = positive. EER is computed from evaluation score distributions; never use its test-derived threshold as a deployed decision rule. Predeclare the clean-validation threshold rule (ROC point where false-positive and false-negative rates are closest, higher cutoff on ties) for balanced accuracy and class-specific errors; report the rule. Use paired per-seed EER differences in percentage points; with few seeds do not claim statistical significance.
- Report clean and replay results separately; use verified matched utterances for claims about replay-only degradation, otherwise describe the sets as unpaired. The Welch PSD ratio is descriptive spectral change, not a measured transfer function. Mechanism explanations must distinguish evidence from speculation. State that selecting checkpoints on clean validation loss favours clean performance.
- Freeze the main protocol before held-out evaluation as one config file, the manifest CSVs, the pinned environment (`uv.lock`) and a tagged git commit. If a post-freeze bug requires a correction, log the change and rerun every affected condition rather than selecting the best test outcome.
- For code executions lasting more than one minute, pass control to the user; executions of at most one minute do not require a handoff. When passing control, pause the active goal and wait until the user explicitly restarts it before continuing goal work.

## Engineering conventions

Prefer straightforward Python, PyTorch, SciPy, SoundFile and FFmpeg. Avoid heavyweight training frameworks, unnecessary abstractions and additional dependencies. Use CPU-compatible code; GPU support is optional. Prefer readable functions, explicit shapes/units and type hints where useful. Comment non-obvious DSP choices, alignment, normalization and randomness rather than restating expressions. Log locally to JSON/CSV by default; external logging (e.g. W&B) is opt-in.

Never refer to TODO.md section numbers in code, file names, folder names, CLI options, report keys or report contents written by code (e.g. no `smoke_section4.py`, `section3_*.json` or "section 1 audit" docstrings). Sections are a planning aid that will change; name things by what they do (`smoke_test.py`, `normalization.json`, "shortcut audit"). Section numbers are fine in TODO.md itself and in prose about progress.

Suggested repository layout (adapt existing files rather than reorganizing unnecessarily):

```text
AGENTS.md
TODO.md
README.md
pyproject.toml
uv.lock
literature/
  original_email.txt
configs/experiment.yaml
manifests/
src/
  data.py
  augmentations.py
  features.py
  model.py
  train.py
  evaluate.py
scripts/
  audit_dataset.py
  benchmark.py
  analyze.py
tests/
runs/
reports/
presentation/
```

Raw datasets, private paths, large audio caches and checkpoints stay out of Git by default. Use configurable data roots and relative paths. Log asset sources/licenses and software versions. Do not commit secrets. Do not download huge datasets or start expensive full experiments without the user's approval or an existing explicit request to do so.

## Implementation and verification

- Inspect the current repo before editing; preserve unrelated user work. Implement one coherent TODO block at a time. Prefer small changes with focused tests.
- Augmentations accept waveform, sample rate and explicit parameters/RNG; return a finite waveform of the agreed length and log sampled parameters as needed. Keep class labels unchanged. Use causal convolution/filtering and explicit delay/cropping conventions. Verify SNR and guard near-zero power, clipping, invalid cutoff values and decode failures. The peak ceiling only attenuates; count attenuated clips. No silent fallback to clean audio when codec processing fails.
- Codec: pipe through the Ogg container so FFmpeg handles pre-skip, force `-ar 16000 -ac 1` on decode, assert decoded length equals input length and check alignment by cross-correlation. Keep the codec cache deterministic and keyed on source clip, variant/seed, settings and transform version; state in the slides that the codec stage is cached while the other stages run online.
- Verify features are `1 × 80 × 197` for the specified PyTorch framing and that every mel filterbank row has a positive sum. Training-only normalization; validation/test augmentation off; use `model.eval()` for inference. Report actual model size and timing rather than assuming the approximation.
- Test identity RIR, causal alignment, known-SNR mixing, filter behavior, codec round-trip length/alignment, seed reproducibility, identical gate decisions across conditions, label handling, metric direction, manifest overlap and model forward/checkpoint reload. Run relevant tests and a small CPU smoke run before full experiments. Use synthetic fixtures when real data is unavailable and label them as fixtures.
- Time each augmentation stage and the full chain with `perf_counter` on preloaded clips, augmentation forced on, after a short warmup. Report median ms per 2 s clip and the CPU model; note that FFmpeg startup is included and file loading and features are excluded. Save timings under `reports/`.
- Persist config, seed, manifest, checkpoint, validation threshold, histories, metrics and per-clip scores for each run, with environment info. Save plotting data alongside figures.
- Update TODO checkboxes only after verification. If blocked, record the blocker, what was checked, and the next action. At the end of each task summarize changes, tests actually run, known limitations and any protocol deviations.

## Presentation and research integrity

Build a new presentation from scratch from this reconstruction's own saved results. Leave the existing PowerPoint, PDF and notes files untouched: never overwrite, regenerate or rebuild them, and do not reuse their numbers or figures. Write the new deck to a new file path; inspect old files read-only only if needed.

Every figure and number in the deck must come from saved data in `runs/` or `reports/`. Include a feature-choices slide backed by the feature-choice EDA in TODO.md (sample rate, mel range, window/hop, input length, mel bands), the shortcut audit, and the spectral-shift analysis comparing replay with each augmentation.

Use the PDF's literature references as starting points; verify original papers before adding new factual claims or numeric results. Cite primary sources and distinguish their datasets/tasks from FoR. Explain every augmentation's spectral, temporal and phase effects and measured runtime, and why the feature settings and tiny model are appropriate. Prefer clear plots with identical axes/scales and measured results to architectural novelty. Run the optional RIR-diversity study only after the main experiment is secure. The presentation and code should be understandable and reproducible by the candidate, not optimized for leaderboard performance.
