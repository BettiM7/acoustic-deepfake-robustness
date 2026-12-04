# Review follow-ups (mock-interviewer critique, 2026-12-03)

These are changes suggested by a critical read of the project against the original email.
Everything below is post-hoc: anything that trains or scores goes under the exploratory
protocol, labelled as designed after the held-out scoring, and never replaces the main results.
Runs longer than one minute are handed to the user.

## Quick fixes (deck)
- [x] Slide 1: replace `[Author name]`.
- [x] Slide 14: retitle, e.g. "A clean-validation threshold calls almost every test fake real".
- [x] Slide 8 (Opus): state outright why no effect is expected (Opus at 24–48 kbps is near-transparent below 7 kHz; FoR-rerec has no known codec stage).
- [x] Slide 7 (device): state that 2nd-order HP/LP filters cannot produce replay's 0.5–7 kHz dip or the 7–7.7 kHz notch, so "mixed" is the expected outcome.

## Restructure the story
- [x] Lead with what the data shows: the in-domain validation → clean test shift dominates; room augmentation works as a generic regularizer (the synthetic-RIR control shows this); replay has its own level and clipping cues; noise is an unexplained negative.
- [x] Give one slide to the replay set's own shortcuts (RMS AUC 0.75, clipping AUC 0.81, the level-matching rescoring result).
- [x] Present synthetic vs measured RIR as a "realism vs generic smearing" result (close to the optional diversity study).
- [x] Cut to about 12–14 main slides: merge the ΔEER dot-plot slides (13, 16, 17) and move integrity and controls into a short appendix. Check that figure text is readable when projected. (Figures drawn at slide size, ≥ 12 pt; PDF export and render still to do.)

## Cheap diagnostics (post-hoc, one seed is enough)
- [ ] Noise collapse: listen to augmented clips from both classes, break ΔEER down by SNR bin and noise file, and check for tonal or speech-like MUSAN files. Rule out a pipeline bug before proposing a mechanism.
  - Done except listening: no pipeline bug found (`reports/exploratory/noise_diagnostics/`); ΔEER by SNR bin and noise file measured on validation clips; files 0184 and 0248 look strongly periodic. Examples to listen to: `data/listening/noise/`.
  - Listening (2026-12-04): flagged files checked. 0494 contains distant babble (2.7% of noise draws, label-balanced, not an outlier; recorded as a limitation). 0671 and 0840 are effectively duplicates. The six clean/noisy pairs are still to be heard (`reports/exploratory/noise_listening/`). Slide 6 wording fixed in `build_deck.py`, `notes.md` and AGENTS.md ("37 MUSAN noises (36 distinct)", "no foreground speech"); also applied to the saved `.pptx` (fit check clean); PDF re-exported.
- [x] Full chain vs room: train room+device and room+codec to find which stage removes the room benefit.
  - Three seeds: the device stage is implicated (replay +9.2 pp vs room, 3/3); Opus alone is mixed (+2.5 pp). `reports/followup/README.md`.
- [x] Shortcut baselines: retrain the baseline with fmax = 7 kHz, and separately with per-clip level normalization.
  - Three seeds: 0–7 kHz gives clean test −13.2 pp (3/3) and replay −5.4 pp (3/3); level normalization gives replay +6.9 pp (3/3). `reports/followup/README.md`.
- [x] Validation-to-test shift: check the FoR paper or metadata for whether the test set uses unseen synthesis systems or speakers; if it is not cheap to find out, record that as a limitation.
  - Metadata: test fakes lack the MP3 stage and the 7.5 kHz cue reverses (`reports/exploratory/split_shift/`); systems/speakers not verified from the paper, recorded as a limitation (slide 14).

## Interview prep
- [x] Prepare answers: a better model-selection set (augmented or held-out systems); why room helps clean more than replay; Butterworth phase and group delay; the one experiment you would run next. (`presentation/interview_prep.md`)
