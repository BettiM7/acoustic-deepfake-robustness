# Predeclared held-out analysis plan

Written on 2026-12-03, after all 18 training runs passed `scripts/verify_runs.py` and
**before any checkpoint was scored on the clean or replay test set**. `scripts/score_runs.py`
records this file's SHA-256 in `reports/heldout/scoring.json` and refuses to score without
it. The SHA-256 therefore records which plan was in place when scoring ran. Nothing in
this plan may be changed in response to held-out scores. Later additions must be dated and
marked as post hoc.

## What is evaluated

- **Runs:** six conditions (baseline, room, noise, device, codec, full) × seeds 0, 42 and
  1234, trained at freeze tag `protocol-freeze-20261202-r2` (commit `a3a7366`).
- **Checkpoint:** the checkpoint with the lowest clean-validation loss (`checkpoint.pt`) is the
  only one used for results. `last_checkpoint.pt` (epoch 20) is also scored, but only for a
  clearly labelled descriptive side note. It is never used to rank, select or summarise
  conditions.
- **Test sets:** `manifests/clean_test.csv` (FoR-2sec test, 1,088 clips) and
  `manifests/replay_test.csv` (FoR-rerec test, 816 clips), scored and reported separately.
  `manifests/exclusions.csv` is empty: no verified overlap was found, so no clip is excluded.
  The scorer still checks exclusions and train/validation overlap. The two test sets are
  **unpaired**: clean/replay correspondence could not be established. Clean-vs-replay
  differences are therefore differences between sets, not measured degradation of the same
  utterances.

## Metrics (fake = positive class, score = model logit)

1. **Primary: EER on the replay test set.** It is computed from that set's own score
   distribution, with linear interpolation at the FPR/FNR crossing. Its implied threshold is
   descriptive and is not a decision rule.
2. **Secondary: ROC-AUC.**
3. **Operating point:** each run's clean-validation cutoff, chosen as the observed score where
   FPR and FNR are closest, with the higher cutoff on ties. It gives balanced accuracy,
   fake-as-real rate (FNR) and real-as-fake rate (FPR) on both test sets.
   *Known limitation, noted before scoring:* clean validation is perfectly or almost
   perfectly separated in every run (validation EER 0–0.6%). The cutoff therefore sits at
   the edge of the validation score distributions, and operating-point errors on shifted data
   may be dominated by where that edge falls. Ranking (EER/AUC) and operating point are
   reported side by side and discussed separately.

## Comparisons

- **Effect of an augmentation:** paired per-seed differences from the matched baseline,
  `Δ = metric(condition, seed) − metric(baseline, seed)`, in percentage points, separately
  for replay and clean test. Negative ΔEER means the augmentation helped.
- **Summary across seeds:** the mean Δ, the per-seed values and their minimum/maximum, and the
  number of seeds (out of 3) with ΔEER < 0. Every seed is shown. No significance test is run
  and no claim of statistical significance is made. A direction is called *consistent* only
  if all three seeds agree in sign; otherwise it is *mixed*.
- **Ranking:** conditions are ordered by mean replay ΔEER for presentation only. No condition
  is declared "best" from a single metric difference smaller than the across-seed spread of
  the baseline.
- **Validation vs test:** clean-validation metrics are reported next to both test sets, and
  any gap is described without assuming its cause.

## Descriptive analyses (no influence on any setting)

- **Spectral shift:** per-label Welch PSD ratios, replay test vs clean test (unpaired
  group medians) overlaid with each augmentation applied to clean training clips (paired,
  per clip).
- **Post-training shortcut check:** single-measure AUCs (as in the shortcut audit) on
  augmented training clips, compared with clean training and replay test values.
- Both describe signal changes; neither is causal evidence for why a condition did or did not
  help.

## Known biases stated in advance

- Choosing the checkpoint by clean-validation loss favours clean performance and may hide
  robustness gains that appear later in training. The last-epoch side note is there to make
  this visible, not to correct it.
- Three seeds is too few for inferential claims.
- Measured RIRs already contain measurement loudspeaker and microphone coloration. A
  full-chain vs room-only difference is therefore not attributed purely to the device filters.
