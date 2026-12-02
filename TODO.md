# Reconstruction TODO: acoustic deepfake robustness

It records the useful decisions and checks from this project. Check an item only after doing and verifying it; the boxes below describe work a new reconstruction would need to perform. Follow the user's current instructions throughout.

Each section below is one commit block: finish and verify its items, then commit what its **Commit** line lists (only when the user asks). Raw audio, private paths, large caches and checkpoints never go into Git.

## 0. Scope and environment

**Commit:** `pyproject.toml`, `uv.lock`, `configs/experiment.yaml` skeleton, README scope section.

- [ ] Read [the original email](literature/original_email.txt). The assignment asks whether a simple, realistic acoustic augmentation chain helps a small CPU model generalize to unseen physical audio conditions. Explain decisions, signal effects, timings, results and limitations; do not tune for a better score. Negative results are valid.
- [ ] Define the task as speech **origin** detection: human speech is real and synthetic speech is fake, including after playback and re-recording. Fake is the positive class. Playback itself is not the target label.
- [ ] Deliver understandable code and a short, self-contained presentation covering the chain, feature choices, experimental comparison, results and limitations. The optional diversity study comes only after the main experiment and only if time permits. Build a new presentation from scratch from this reconstruction's own results; leave the existing PowerPoint, PDF and notes files untouched and do not reuse their numbers or figures.
- [ ] Record assumptions, resource limits and deviations before the affected experiment. Keep the implementation small and explainable; cite original sources for literature claims and never present literature results as project measurements.
- [ ] Set up Python, PyTorch, SciPy, SoundFile and FFmpeg with libopus; record versions, CPU and thread settings. Use a configurable data root, relative manifest paths and the locked environment. Keep raw audio, private paths and checkpoints out of Git. Obtain large datasets only with the user's authorization.

## 1. Data: provenance, sample, EDA and shortcut audit

**Commit:** `src/data.py`, `scripts/audit_dataset.py`, the FoR inventory and frozen train/validation/test manifests in `manifests/`, exclusion log, `reports/eda/` and the shortcut-audit report in `reports/` (figures with their data).

- [x] Acquire official FoR-2sec train, validation and test splits and the official FoR-rerec test split; use the latter as the physical re-recording evaluation. Record source, release, license and available checksums. Audit extracted files and metadata rather than assuming archive contents.
- [x] Inventory split and class counts, file readability, sample rates, channels, durations and exact audio duplicates (content hash within and across splits). Check clean/replay correspondence only where filenames or metadata give a reliable identifier; do not attempt speaker or synthesis-system attribution. Log every verified evaluation exclusion and its reason. If identity cannot be established, state it as one limitation and do not claim leakage-free splits or paired test clips.
- [x] With sampling seed `20261127`, select 4,000 train and 1,000 validation clips from the official FoR-2sec splits, each balanced 50/50 by origin. Freeze the selected paths, labels, source split, selection procedure and manifest hash. Keep official clean and replay test sets separately identified. Do not select examples using test metrics.
- [x] Convert consistently to mono, 16 kHz and exactly 32,000 samples: take the first two seconds and right-pad shorter clips. Before training, count padded samples by split and label; if padding is more than rare or differs by label, pad with very low-level noise (about −90 dBFS) or by repeating the clip instead of exact zeros, and record the choice. The peak-safety rule is attenuation only: if the peak exceeds 0.99, scale the clip down to 0.99; never scale up. Count and report attenuated clips.
- [x] Feature-choice EDA on the training sample only (never test), saved under `reports/eda/`. Each analysis justifies one feature setting; this is a sanity check, not a parameter sweep:
  - **Sample rate (16 kHz):** from the inventory, report each split's native sample rate. If the audio is natively 16 kHz, there is no content above 8 kHz to keep, so 16 kHz loses nothing.
  - **Mel range (0–8 kHz):** plot the median and interquartile range of the long-term average spectrum (Welch, linear frequency axis) for real vs fake. If the classes differ above 4 kHz, keeping the full band, rather than a narrowband telephone range, is justified.
  - **Window 25 ms / hop 10 ms:** use a simple energy-based voice detector to plot the distribution of voiced-segment durations, and show one clip's spectrogram at 25 ms vs 64 ms windows. Segments of tens of ms change faster than a 64 ms window can follow. A 31 Hz bin spacing still separates pitch harmonics at typical speaking pitch, and a 10 ms hop samples each segment several times.
  - **Input length (2 s):** a duration histogram by split and label shows how many clips are cropped or padded.
  - **80 mel bands:** overlay the real-vs-fake average spectrum before and after projection onto 80 mel bands, to show the class differences survive the mel compression, especially at high frequencies.
- [x] Shortcut audit (`scripts/audit_dataset.py`) on train, validation, clean test and replay test, by label. Compute per clip:
  - RMS and peak level (dBFS);
  - leading and trailing silence (ms before the first and after the last frame within 40 dB of the clip's maximum frame energy);
  - padded fraction;
  - effective bandwidth (frequency below which 99% of energy lies) and energy fraction above 4 kHz;
  - DC offset and clipped-sample count.

  Plot real vs fake distributions per split. For each measure, compute the ROC-AUC of that single measure as a real/fake score, on train and on replay. Report any measure with AUC far from 0.5 (e.g. above 0.7 or below 0.3) as a possible shortcut. Report the cues; do not remove them.

- [ ] After training, check whether the relevant augmentation reduces shortcut separation (for example, bandwidth AUC after device filtering).

## 2. Augmentation: assets and acoustic chain code

**Commit:** asset manifest CSV in `manifests/`, `src/augmentations.py`, augmentation tests in `tests/`, DSP plots and their data in `reports/dsp/`. The codec cache stays out of Git.

- [ ] Audit source, IDs, licenses, quality and independence from test recordings for measured RIRs and environmental noise. List the selected asset paths in one manifest CSV. Select 16 BUT ReverbDB RIRs across several rooms and 37 MUSAN noise recordings, subject to the asset audit. Listen to every noise file and drop any with audible speech (speech added to fake clips would confound the label); record "speech-free" in the asset manifest. Do not use target-derived RIRs to choose parameters.
- [ ] Implement explicit, reproducible transforms accepting a waveform, sample rate and parameters/RNG, with unchanged labels and a finite fixed-length output. Log sampled parameters where needed. Use one label-independent 50% gate per clip and epoch for each active condition; the baseline is never augmented and the full chain has one shared gate. Draw the gate from its own random stream (seeded by seed and epoch), separate from the parameter stream, so every condition augments exactly the same clips in each epoch; assert this in a test.
- [ ] Apply the full chain in physical order: **speaker → room → noise → microphone → codec**. Device-only applies both filters in that order. For every stage explain spectral, temporal and phase effects, and distinguish measurements from hypotheses.
- [ ] Implement causal RIR convolution with FFT convolution and a documented crop to input length. Trim at the first sample at or above 1% of the peak, retaining relative reflection timing, and normalize RIR energy. Check identity and delayed impulses. Measured RIRs include room and measurement-chain coloration; added device filters are approximate extra coloration, not calibrated hardware.
- [ ] Mix environmental noise at a uniformly sampled 10–30 dB SNR measured at the mix point before the microphone. Compute speech power only over the non-padded part of the clip, so padding does not lower the effective SNR. Handle short noise and near-zero power explicitly; verify a known SNR and guard clipping. Document any scalar peak attenuation.
- [ ] Implement causal second-order Butterworth SOS high/low-pass stages: speaker HP 100–300 Hz and LP 3.5–7 kHz; microphone HP 50–150 Hz and LP 5–7.8 kHz. Validate cutoffs and inspect magnitude, phase and group delay. The filters are device-response proxies.
- [ ] Document the room/device overlap: measured RIRs already contain the measurement loudspeaker and microphone responses, so the full chain applies device coloration twice (once inside the RIR, once from the added filters), while room-only already carries some device coloration. Plot the average magnitude response of the selected RIRs next to the device-filter ranges, state in the slides that the full chain may overstate coloration and that room-only is not "room without device", and do not attribute a full-chain vs room-only difference purely to device effects.
- [ ] Implement an FFmpeg/libopus mono round trip at 12, 24 or 48 kbps, VBR, audio application, 20 ms frames and compression level 10, without packet loss. Pipe through the Ogg container so FFmpeg handles the encoder start-up delay (pre-skip), and force `-ar 16000 -ac 1` on decode. Assert decoded length equals input length and check alignment by cross-correlation on a test signal; report errors instead of silently returning clean audio. To limit FFmpeg launches, pre-compute a few codec variants per training clip at each bitrate and sample from them during training; state in the slides that the codec stage is cached while the other stages run online. Account for process startup and pipe I/O in timing. Note in advance that 48 kbps may be near-transparent for 16 kHz speech.
- [ ] Run focused synthetic-fixture checks for causal alignment, SNR, filter response, codec round trip, fixed length, finite output, labels and seeded reproducibility. Inspect representative real training clips and log their sampled transformations. Label fixture evidence clearly.

## 3. Model: features, training and evaluation code

**Commit:** `src/features.py`, `src/model.py`, `src/train.py`, `src/evaluate.py`, the resolved `configs/experiment.yaml`, and their tests in `tests/`.

- [ ] Compute log-mel power from a 400-sample Hann window, 160-sample hop, 512-point FFT, 80 HTK mel bands spanning 0–8 kHz, `center=False` and natural-log floor `1e-10`. Verify the input shape `1 × 80 × 197` and assert every mel filterbank row has a positive sum (no empty low-frequency filters; if one is empty, start the mel range at 20 Hz). Fit one global mean and standard deviation on clean training clips only, excluding padded frames, and reuse them across every condition and split; do not fit per-frequency normalization.
- [ ] Build a small CPU CNN: three Conv–BatchNorm–ReLU–2×2 max-pool blocks with 16/32/64 channels, global average pooling and one fake-positive logit. Measure and report actual parameter count, serialized model size and inference timing.
- [ ] Compare baseline, room, noise, device, codec and full chain using the same frozen clips, initialization, sample order, optimizer and steps within each matched seed. Separate randomness for sampling, initialization, training order and augmentation. Use Adam `0.001`, BCEWithLogitsLoss, batch 64 and 20 epochs; keep the checkpoint with lowest **clean validation loss**. Use seeds `0`, `42`, `1234` if feasible; begin with one matched seed. Disable augmentation for validation and test and use `model.eval()` for inference.
- [ ] Before viewing held-out scores, specify EER as the primary ranking metric and ROC-AUC as secondary. Choose the decision cutoff on clean validation at the ROC point where false-positive and false-negative rates are closest, preferring the higher cutoff on ties. Apply that cutoff to balanced accuracy and fake-as-real / real-as-fake errors on both test sets. Calculate EER separately from each split's score distribution; its test-derived threshold is not a deployment rule.
- [ ] Persist configuration, manifest and asset identities, seed, environment, training history, checkpoint, validation cutoff, metrics and per-clip scores. Use local JSON/CSV logging by default; external logging is opt-in. Test metric direction, tied scores, manifest overlap, model forward pass, checkpoint reload and clean-only normalization.

## 4. Verify and freeze

**Commit:** smoke-run fixes and the frozen config, then tag that commit as the freeze before any held-out evaluation.

- [ ] Run the relevant tests and a small CPU smoke run with clearly identified fixtures or a small training subset. Verify output artifacts, sampling, gates, metrics and checkpoint reload before committing to full runs. For training or other longer executions, hand control to the user and wait for an explicit restart before continuing; do not start full training without authorization.
- [ ] Before held-out evaluation, freeze the protocol as one config file, the manifest CSVs, a pinned environment and a tagged git commit. A post-freeze bug fix must be documented and all affected conditions rerun, rather than choosing a favorable test result.

## 5. Experiments: runs and timing

**Commit:** per-run configs, histories, metrics and per-clip score CSVs from `runs/` (no checkpoints), `scripts/benchmark.py` and the timing results in `reports/`.

- [ ] Train all six conditions for each approved matched seed, then score each frozen checkpoint on clean and replay tests separately. Do not use either test set to select hyperparameters, checkpoint, normalization or threshold. Record failures and incomplete runs instead of substituting results.
- [ ] Time each augmentation stage and the full chain with `perf_counter` on preloaded clips, augmentation forced on, after a short warmup. Report median ms per 2 s clip and the CPU model; note that FFmpeg startup is included and file loading and features are excluded. Save the timings under `reports/`.
- [ ] Recalculate metrics from saved per-clip scores and verify manifest membership, thresholds and tables. State the scope: saved-score verification does not rerun inference or reconstruct training. Handle verified exclusions explicitly and check that the score verification applies them.

## 6. Analysis and interpretation

**Commit:** `scripts/analyze.py`, results tables, figures and their data in `reports/`, and the single narrative results document.

- [ ] Report every seed, clean and replay results separately, per-seed EER changes from the matched baseline in percentage points, ROC-AUC, balanced accuracy and both class-specific errors at the validation cutoff. Show variation and negative results; do not claim statistical significance from three seeds. Compare clean versus replay degradation only on verified matched utterances; otherwise describe the sets as unpaired.
- [ ] Explain ranking versus operating-point performance. State as a limitation that selecting checkpoints by clean validation loss favours clean performance and may hide robustness gains; optionally report the last-epoch checkpoint's replay result as a descriptive side note, clearly labelled as not used for any selection. Compare clean-validation performance with both held-out test sets and explain any gap without assuming its cause.
- [ ] Spectral-shift analysis: compute Welch power spectra and the per-frequency ratio `10·log10((P_replay+ε)/(P_clean+ε))`, separately for real and fake, as median and interquartile range. Use verified clean/replay pairs if available; otherwise compare group-average spectra and label the result unpaired. Overlay the same ratio for each augmentation applied to clean training clips. An augmentation whose curve does not resemble the replay curve is a candidate explanation for a null effect; treat it as descriptive, not causal.
- [ ] Discuss signal mechanisms as hypotheses unless measured. A Welch PSD ratio describes spectral change, not a measured transfer function. If investigating bandwidth cues, measure them on training data and distinguish observed differences from proposed mechanisms. Disclose replay padding, unverified source overlap, unpaired tests, device coloration in RIRs and the limits of the selected environments.
- [ ] Save figures with their underlying data, consistent scales and provenance. Put intermediate reports in `reports/`; maintain one clear narrative results source and link supporting data. Verify numbers against saved scores.

## 7. Presentation and documentation

**Commit:** the new deck and its notes in `presentation/` under a new file name (old deck files untouched), and the README reproduction section.

- [ ] Explain each augmentation's spectrum, timing and phase, its measured runtime, feature choices and limitations in the presentation, with primary-source citations where relevant. Build the new deck so every figure and number comes from this reconstruction's saved data, and review it and its notes manually; leave the old presentation files untouched.
- [ ] Document how to reproduce the analysis, which assets are unavailable, and what was actually verified. Preserve the frozen code revision and record any later changes so the scope of reproducibility is clear.

## 8. Optional exploratory room-diversity follow-up

**Commit:** the follow-up protocol and pool manifest first (before training), then its results in `reports/rir_diversity/`.

- [ ] Only after the main study, predefine a focused question and fixed controls. Compare three RIRs from each of two single rooms with three RIRs from three rooms, using the same clean data, training settings, matched seeds and gate decisions. Choose pool members by a recorded random rule, not scores; save IDs, hashes, room IDs, selection seed and descriptive RIR measures.
- [ ] Freeze the separate follow-up protocol and check pool hashes, clip order, gate and RIR draws before user-controlled training. Compare each multi-room run with each single-room run at the same seed. Report all seeds, clean and replay metrics and validation-threshold errors; treat the original 16-RIR condition as a reference that also changes RIR count.
- [ ] Label the result exploratory because the replay test was already examined, pools are small and measurement equipment and placement vary. Report mixed or negative findings alongside any improvements. Do not generalize beyond these pools or claim significance. Save supporting tables and plots in `reports/rir_diversity/`.

### Section 1 progress note

- Completed and verified: inventory of 18,686 clips, exact decoded-audio duplicate check, fixed 16 kHz/32,000-sample preprocessing, padding/attenuation counts, and training feature-choice EDA. Reports and plotting data are in `reports/inventory/` and `reports/eda/`.
- Selected 4,000 training and 1,000 validation examples with the specified seed and balance; separate clean/replay test manifests and hashes are in `manifests/`. Regenerating the manifests and metadata from the inventory reproduced all six files byte-for-byte. The user confirmed the datasets came from the original online sources; the publisher does not specify a release version on the source page, and archive checksums remain unavailable. A protocol freeze with a tagged commit remains section 4 work.
- The corrected shortcut audit was rerun after fixing positive PCM-rail detection. Replay RMS (AUC 0.742) and source clipped-sample count (AUC 0.812) remain possible cues; see `reports/shortcut_audit.md`. The separate post-training augmentation comparison remains open. Training has not run.
- The original archive files and checksums are unavailable, and clean/replay correspondence cannot be reliably inferred from their filenames. No exact decoded-audio duplicates were found; this does not prove absence of source overlap. Re-recorded files are commonly short and use repeat padding; this padding may itself introduce cues.
- Verification: the saved per-clip audit covers exactly the 6,904 manifest entries; 6 fixture/manifest tests pass, including a test for both integer PCM rails. After the PCM-rail correction, the user reran the audit and `scripts/verify_audit.py` checked the new saved summary counts, AUCs and inventory/manifest membership; it does not rerun DSP. Native clips may contain pre-existing padding not detectable by their file durations.
- Audit measures revised after review and rerun by the user on all 6,904 manifest clips; `scripts/verify_audit.py` passed (22 AUCs) and 9 fixture tests pass. Changes: peak/RMS on the non-padded source before the 0.99 ceiling; silence on non-padded samples without the 5 ms partial-frame floor; `rail_samples` (all PCM-rail samples) vs `clipped_samples` (only in clips with at least 3; a consecutive-run rule was rejected because replay clipping alternates samples); new `energy_above_7500hz_db`; full AUC table with near-threshold and constant labels.
- Results (fake-positive AUC). Possible shortcuts: train energy above 7.5 kHz 0.238 (median -38.9 dB real vs -83.9 dB fake); replay RMS 0.747; replay rail and clipped samples 0.812. Near threshold on train: RMS 0.694, DC offset 0.646, peak 0.609, rail samples 0.604, bandwidth 0.345, energy above 4 kHz 0.331. The 7.5 kHz cue does not carry over to replay (0.588; medians -63.3 vs -62.5 dB). True clipping (>=3 rail samples) affects 399/408 real and 408/408 fake replay clips but only 34 and 138 of 2,000 training clips per class; every replay clip peaks at 0 dBFS. Leading silence is 0 for every clip and padding is absent in train (constant); trailing silence is non-zero in 159 real / 130 fake training clips and essentially absent in replay. Attenuation is at most 0.087 dB in every group.
