# Augmentation chain: assets, signal effects and checks

Reference notes for the augmentation chain. Statements below are either measurements on
saved data (file named) or explicit hypotheses.

## Assets

`manifests/augmentation_assets.csv` lists 16 measured RIRs from seven BUT ReverbDB
rooms and 37 MUSAN FreeSound noise recordings, with hashes. Selection is reproducible
with `scripts/audit_augmentation_assets.py`: sorted rooms, S-tagged speaker positions,
microphone 01, version 00, excluding the two rooms the supplied readme flags
(hotel conference room, stairway L227). The 37 noises are exactly the IDs listed
under "Background noises" in the MUSAN FreeSound `ANNOTATIONS` file.

- **Speech-free review.** The user listened to all 37 complete recordings and heard
  no speech. `noise_listening_candidates.md` is that record and an input:
  `scripts/finalize_augmentation_assets.py` builds the manifest only if every
  entry is ticked and every asset hash still matches `asset_candidates.csv`
  (the same 53 rows marked `provisional`). This is a listening attestation, not
  automated speech detection.
  - *Correction, 2026-12-04 (post hoc):* a targeted re-listen of five files flagged by
    automated tonal and periodicity measures found **distant babble in
    noise-free-sound-0494**, and 0671 and 0840 are near-identical copies. The manifest is
    frozen and unchanged. Usage, effect and reading are in
    `reports/exploratory/noise_listening/README.md`.
- **File checks.** All 53 assets are readable, finite, non-silent mono 16 kHz PCM16.
  Ten noise files have one PCM-rail sample each, which alone is not evidence of
  audible clipping.
- **Licences (as stated by the supplied metadata).** BUT ReverbDB v0.3: CC BY 4.0
  ([dataset page](https://speech.fit.vut.cz/software)). MUSAN: CC BY 4.0
  ([OpenSLR](https://www.openslr.org/17/)); the local FreeSound licence file says
  these selections were marked public domain. These statements do not authenticate
  the local files.
- **Independence from the replay test is unverified.** The
  [FoR paper](https://bil.eecs.yorku.ca/wp-content/uploads/2020/01/FoR-Dataset_RR_VT_final.pdf)
  (p. 7) describes replay through a computer speaker and a non-professional
  microphone but does not name the room or devices. No RIR was estimated from FoR,
  and no test score was used to choose any asset.

## What each stage does to the signal

The full chain runs **speaker → room → noise → microphone → codec** under one shared
50% gate per clip and epoch; device-only runs both filters. A peak ceiling of 0.99
(attenuation only, logged as `pre_codec_gain` / `output_gain`) precedes and follows the codec.

| Stage | Spectrum | Timing | Phase |
|---|---|---|---|
| Room (RIR convolution) | Comb-like colouration from reflections; the RIR also contains the measurement loudspeaker and microphone responses | Spreads energy over time (reverberant tail); causal, cropped at the clip end | Frequency-dependent, from the reflections |
| Noise (additive) | Adds the recording's own spectrum at 10–30 dB SNR | Adds the recording's own temporal pattern | Random relative to speech; not a transfer function |
| Speaker / microphone (2nd-order Butterworth HP + LP) | Rolls off below the high-pass and above the low-pass cutoff | Small frequency-dependent group delay | Causal minimum-phase shift near the cutoffs |
| Codec (Opus via Ogg) | Lossy quantisation; can remove or smear detail | Pre-skip handled by Ogg; decoded length is asserted and alignment checked by cross-correlation in fixtures | Not preserved sample-by-sample |

Hypothesis, not a result: 48 kbps may be near-transparent for 16 kHz speech.

### Room conventions and RIR measurements

Each RIR is trimmed at the first sample reaching 1% of its peak (this removes the
propagation delay but keeps relative reflection timing), normalised to unit energy,
and convolved causally; output is cropped at the original clip end, so the tail past
the clip is discarded. The database states its RIRs are already compensated for
speaker-to-microphone delay. From `rir_quality_candidates.csv`: the trim removes
0–24 samples, 99% of retained energy falls within about 112–326 ms, and the final
50 ms holds at most 0.0016% of each RIR's energy. These are file-level checks, not a
subjective quality assessment.

### Room/device overlap

Measured RIRs already include their measurement loudspeaker and microphone, so
room-only is not "room without device", and adding the device filters in the full
chain may overstate device colouration. A full-chain vs room-only difference cannot
be attributed to device effects alone. `responses.png` / `responses.csv` show the
mean magnitude of the 16 trimmed, energy-normalised RIRs next to the speaker and
microphone cutoff ranges; the phase and group-delay panels use one representative
filter pair. The RIR curve is not a measurement of the FoR replay environment.

### Noise conventions

SNR is set at the mix point before the microphone, using speech power over the
non-padded samples only; later microphone filtering can change the effective SNR.
Long recordings supply a contiguous random crop; recordings shorter than the clip
wrap. Crops whose mean power is below −60 dBFS (`noise_min_power_dbfs`) are re-drawn
up to 32 times and the count logged as `noise_redraws`; otherwise an error is raised.
Reason: three files (`noise-free-sound-0232`, `-0234`, `-0494`) contain stretches at
about −96 dBFS (PCM16 quantisation level), and scaling such a crop to the target SNR
would add amplified quantisation noise instead of the recorded environment. In
11,100 test draws (300 per file), only those three files triggered a re-draw
(21, 9 and 4 times).

### Codec cache

The codec-only condition reads one precomputed decoded variant per training clip and
bitrate (12, 24, 48 kbps; 12,000 entries, about 1.5 GiB). Opus is deterministic, so
further variants per bitrate would be identical. `codec_cache_verification.json`
records the full read-only check of all 4,000 sources and 12,000 entries (source
hashes, keys, array checksums); it does not regenerate Opus. Twelve sampled entries
matched fresh codec output exactly. The full chain cannot use this cache, because
its codec input has been freshly transformed by the earlier stages, so it encodes
online. The slides must say that the codec-only stage is cached and everything else
runs online.

## Runtime

See `augmentation_timing.md` (medians per 2 s clip on an Apple M4 Pro, FFmpeg
start-up included; raw data in `augmentation_timing_samples.csv` and `.json`).
Noise-mix timing predates the noise power floor and was not re-measured.

## Files

| File | Content |
|---|---|
| `asset_candidates.csv` | Provisional 53-asset selection; input to finalisation |
| `noise_listening_candidates.md` | Listening-review record; input to finalisation |
| `rir_quality_candidates.csv` | Per-RIR trim, energy-concentration and tail measures |
| `responses.png` / `.csv` | RIR mean magnitude and device-filter magnitude, phase, group delay |
| `real_clip_examples.json` | All six conditions on one real and one fake training clip (implementation example, not an evaluation) |
| `codec_cache_verification.json` | Full codec-cache integrity check |
| `augmentation_timing.*` | Stage and chain timing |
| `asset_sources/` | Post-hoc check of the selected RIRs and noise files against the BUT ReverbDB and MUSAN papers and metadata |

## Limits

Fixture tests do not prove asset quality or reproducibility across FFmpeg builds.
Gate matching, label retention and order in the real training loader are checked
by the smoke run (`reports/pipeline/smoke_test_96d5ee6.json`).
