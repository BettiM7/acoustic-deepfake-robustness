# Shortcut audit

Fake is positive. Values are single-feature ROC-AUCs, not model performance.
AUC above 0.7 or below 0.3 is flagged as a possible shortcut; 0.6–0.7 and 0.3–0.4 are listed as near threshold.
These cues have not been removed.

## Measurement conventions

- All signal measures use the source signal: the non-padded samples of the first two seconds, before the 0.99 peak ceiling. Measuring after the ceiling would set every attenuated clip to the same peak; measuring after repeat padding would hide trailing silence.
- Silence: 25 ms frames, 10 ms hop, frames within 40 dB of the maximum frame energy; the end is zero-padded so trailing silence has no partial-frame floor. FoR clips were silence-trimmed by the dataset creators (`_silence` in the filenames), so near-zero silence is expected.
- `rail_samples` counts every decoded sample at an integer PCM rail (or at/beyond full scale for other encodings). One or two rail samples are what peak normalization produces, so `clipped_samples` counts rail samples only in clips with at least 3 of them. A consecutive-run rule was rejected: replay clips hit the rail on alternate samples, so their clipping is rarely contiguous. Both are counted over the first two seconds of the source file.
- `energy_above_7500hz_db` is the fraction of Welch power at or above 7.5 kHz, in dB; `bandwidth99_hz` is too coarse to see the top band because 99% of speech energy lies far below it.
- Padding counts are newly added samples only; any padding already present in source files is unknown.

## All measures

| Split | Measure | Fake-positive AUC | Status |
|---|---|---:|---|
| train | rms_dbfs | 0.694 | near threshold |
| train | peak_dbfs | 0.609 | near threshold |
| train | leading_silence_ms | 0.500 | constant: no information in this split |
| train | trailing_silence_ms | 0.492 |  |
| train | padded_fraction | 0.500 | constant: no information in this split |
| train | bandwidth99_hz | 0.345 | near threshold |
| train | energy_above_4khz | 0.331 | near threshold |
| train | energy_above_7500hz_db | 0.238 | **possible shortcut** |
| train | dc_offset | 0.646 | near threshold |
| train | rail_samples | 0.604 | near threshold |
| train | clipped_samples | 0.526 |  |
| replay_test | rms_dbfs | 0.747 | **possible shortcut** |
| replay_test | peak_dbfs | 0.500 | constant: no information in this split |
| replay_test | leading_silence_ms | 0.500 | constant: no information in this split |
| replay_test | trailing_silence_ms | 0.504 |  |
| replay_test | padded_fraction | 0.424 |  |
| replay_test | bandwidth99_hz | 0.363 | near threshold |
| replay_test | energy_above_4khz | 0.355 | near threshold |
| replay_test | energy_above_7500hz_db | 0.588 |  |
| replay_test | dc_offset | 0.486 |  |
| replay_test | rail_samples | 0.812 | **possible shortcut** |
| replay_test | clipped_samples | 0.812 | **possible shortcut** |

See shortcut_auc.csv and shortcut_per_clip.csv for all values, shortcut_distributions.png for all splits, and preprocessing_summary.json for padding, attenuation (largest gain reduction) and clipping counts.
A post-training augmentation comparison is required to assess whether any cue separation changes.
