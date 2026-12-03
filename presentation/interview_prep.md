# Interview prep: answers to likely hard questions

Numbers are from saved results (`reports/`, `presentation/evidence/ledger.md`). Anything marked
*post hoc* was designed after the held-out scoring. Keep evidence and speculation apart when
answering.

## 1. "What model-selection set would you use instead?"

Clean validation cannot fail: baseline validation EER is 0.0% in every seed, so any cutoff in the
gap between the two clusters gives zero error (the rule picked 0.36 for baseline seed 0), and
validation loss keeps falling for reasons unrelated to the test sets. Better options, in the
order I would try them:

- **Augmented validation.** Pass the validation clips through the full chain (fixed seed, so it
  is identical across conditions). It can fail, and it rewards robustness rather than in-domain
  fit. Risk: it favours whichever augmentation matches the validation chain, so use the full
  chain for every condition.
- **Held-out synthesis systems or speakers.** Leave-system-out validation tests what the clean
  test actually asks: unseen generators. It needs system labels, which FoR-2sec file names do
  not give (only an MP3 marker, see below).
- **A separate re-recorded development set** for calibration only. FoR-rerec ships its own
  training and validation folders (overlap with its test folder not checked). Using them for the threshold
  (not for training) fixes the operating point without touching the held-out test. It does
  change the question from "unseen condition" to "condition seen at calibration time", so I
  would report both.
- Select on validation AUC or EER rather than loss once validation can fail; loss also rewards
  confidence on easy clips.

## 2. "Why does room augmentation help the clean test more than replay?"

Evidence:
- Room: clean-test EER −28.1 pp, replay −11.0 pp (all seeds). A synthetic decaying-noise tail with
  the same decay and DRR does the same (−29.2 / −10.0 pp, *post hoc*), so it is generic temporal
  smearing, not room realism.
- The clean-test shift is largely a top-band shift: the 7.5 kHz cue has AUC 0.24 in training and
  0.98 on the clean test (*post hoc*, descriptive). No clean-test fake carries the MP3 stage that
  1,829 of 2,000 training fakes have.
- Room models depend on the clean-test top band: low-passing the clean test at 7 kHz raised room
  EER by +18.8 pp (3/3), more than any other condition. On replay the same filter changed room EER
  by −0.2 pp (mixed): on replay that band carries nothing useful (notch at 7–7.7 kHz).
- Replay is heavily band-limited (median 99% bandwidth about 1.2–1.4 kHz vs about 5.1 kHz for real
  training clips), louder, and partly clipped.

Reading (hypothesis): smearing stops the model from memorising fine, frame-level artefacts of the
training fakes' processing chain, so it falls back on broader spectro-temporal cues, including
top-band structure that happens to transfer to the clean test. On replay most of that band and
much of the fine structure are gone anyway, so there is less for the regularised model to
recover. The two test sets are unpaired, so "less gain on replay" is not a measured
replay-specific loss.

## 3. "What do the Butterworth filters do to phase and group delay?"

- 2nd-order Butterworth sections (Q = 0.707): maximally flat passband, no resonance peak,
  −3 dB at the cut-off, −12 dB/octave beyond it. High-pass and low-pass are cascaded per device.
- They are causal IIR filters, so phase is non-linear and the response is **minimum phase**, like
  a real transducer in its passband. Group delay τ_g(ω) = −dφ/dω peaks near the corners, most
  strongly just above the high-pass corner.
- Measured: at most 0.22 ms between 1 and 6 kHz across the narrowest, midpoint and widest
  sampled bands. That is about 1% of the 25 ms analysis window, so within a frame the STFT relation
  Y ≈ H·X holds and the device becomes a time-constant additive offset per log-mel band. Log-mel
  also drops phase. So the phase response is irrelevant to the features; only the magnitude
  (band limits and tilt) reaches the model.
- `sosfilt` (causal) rather than `filtfilt`: zero-phase filtering is non-causal and would square
  the magnitude response, which no physical device does.
- Consequence for the result: smooth 2nd-order slopes cannot produce replay's 0.5–7 kHz dip or
  the 7–7.7 kHz notch, so a mixed device result was the expected outcome.

## 4. "What is the one experiment you would run next?"

A 2 × 2 over **mel range (0–8 kHz vs 0–7 kHz)** × **room augmentation (off vs on)**, three seeds,
same protocol. `baseline_fmax7k` is already implemented and tested (`reports/followup/`); the
room arm would be one more condition with the same front end.

Why this one: the largest effect in the study is the validation → clean-test drop, and the best
candidate explanation is the reversed 7.5 kHz cue. If the 0–7 kHz baseline transfers much better
to the clean test, the "shift" is mostly a dataset-processing shortcut rather than unseen
synthesis systems. The room arm then shows whether room's large clean-test gain survives once
that band is gone, which separates "room is a useful regulariser" from "room helps the model use
the top band in a way that happens to work on this test set". It is cheap (four conditions, no
new assets) and every outcome is interpretable.

Second choice: room + device and room + Opus (also prepared) to find which stage removes room's
benefit inside the full chain.

## Quick facts for follow-up questions

- Noise result: no pipeline bug found (*post hoc*). SNR and noise-file draws are label-balanced
  in every seed, re-mixing logged clips reproduces the logged SNR to about 4e-15 dB, and on noisy
  validation clips the noise model beats the baseline by 5–16 pp. The harm appears only on the
  test sets and is unexplained. Low-passing the noise did not remove it. Two MUSAN files
  (0184, 0248) are strongly periodic: listen to them (`data/listening/noise/` has examples).
- Replay level: replay fakes are louder (median −7.9 vs −9.5 dBFS). Matching replay to the
  training level raised baseline replay EER by +8.2 pp (3/3). The models use absolute level.
- Opus: below 7 kHz the long-term spectrum moves by 0.6 dB, and FoR-rerec has no known codec
  stage, so no replay effect was expected.
- FoR test composition: whether the test split uses unseen systems or speakers was **not**
  verified from the FoR paper. One secondary source describes the splits as speaker-disjoint;
  treat that as unverified.
