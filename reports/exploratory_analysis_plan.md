# Exploratory analysis plan (post hoc)

Status: **in force** from tag `exploratory-freeze-20261203` (freeze record:
`reports/exploratory/protocol_freeze.json`). Written and committed on 2026-12-03, before any
exploratory training run or held-out rescoring. `scripts/input_sensitivity.py` and
`scripts/score_runs.py` record this file's SHA-256 in their outputs. Nothing here may change
in response to exploratory results; later additions must be dated and marked as such.

## Status of these analyses

The clean and replay test sets were already scored for the main study
(`reports/analysis_plan.md`, `reports/heldout/scoring.json`). Everything in this plan was
designed **after** seeing those results, so it is post hoc and exploratory. It is reported
beside the main results and never replaces, re-ranks or re-selects them. The main study's
checkpoints, cutoffs and metrics stay as they are.

## A. Input-sensitivity rescoring of the 18 main runs (no training)

Selected checkpoints only. Each variant changes the test inputs; models, normalization and
validation cutoffs stay fixed.

| Variant | Change | Sets |
|---|---|---|
| level | each clip scaled to the median training RMS over its non-padded part, then the 0.99 peak ceiling | clean, replay |
| zero_padding | repeat-padded samples replaced by zeros | replay (all clips and the padded subset) |
| lowpass_7k | causal 8th-order elliptic SOS low-pass at 7 kHz (0.1 dB ripple, 80 dB stopband; about −84 dB at 7.5 kHz) | clean, replay |

Before any variant is reported, the unchanged inputs must reproduce each run's saved
held-out scores (max |Δscore| ≤ 1e-4); otherwise the script stops. The level target is the
median non-padded RMS of the prepared training clips.

Reported per run: EER, AUC, balanced accuracy at the original cutoff, and Δ vs the
unmodified score of the same run, in pp. Summaries follow the main plan: mean, per-seed
values, and "consistent" only if all three seeds agree in sign.

How results are read (fixed in advance):
- A variant that changes EER by much less than the across-seed spread of the same
  condition is described as having no detectable effect, not as proving the cue is unused.
- These are sensitivity measurements on fixed models. They describe what the models
  respond to. They are not corrected results and are never presented as the model's
  performance.
- For `lowpass_7k`, the noise-band hypothesis predicts that baseline and room models
  change more than noise models (which were trained with the band filled). A pattern in
  that direction is "consistent with" the hypothesis, never "confirms" it.

## B. Replay noise-floor estimate (no model)

Per-clip ratio of the 90th to the 10th percentile of 25 ms frame energy (10 ms hop) over
the non-padded part, for clean test and replay test, as median and IQR per label. The
training clips are shown as a reference for what clean FoR audio gives on this measure. It is
compared descriptively with the 10–30 dB training SNR range. FoR clips are silence-trimmed,
so this is a rough lower bound, not a measured SNR.

## C. Exploratory training conditions

Seeds 0, 42 and 1234; identical data, normalization, model, optimizer, epochs, clip order
and gate decisions as the main runs of the same seed; same checkpoint and cutoff rules.

| Condition | Compared with | Question |
|---|---|---|
| `synthetic_room` | `room`, baseline | Does a non-physical RIR with matched decay time and DRR give the same gain? |
| `full_without_noise` | `full`, `room`, baseline | Is the full chain mixed because of the noise stage? |
| `noise_lowpass` (conditional, see below) | `noise`, baseline | Does keeping 7.5–8 kHz empty in fakes remove noise's harm? |

`noise_lowpass` is trained only if the `lowpass_7k` rescoring is at least suggestive. The
decision and its reason are recorded before training starts.

Metrics and comparisons: replay EER (primary), clean-test EER, AUC, balanced accuracy and
class-specific errors at the clean-validation cutoff. Paired per-seed Δ in pp for each pair
in the table, with every seed shown, "consistent" only at 3/3 seeds and no significance
claims.

How results are read (fixed in advance):
- `synthetic_room` consistently as good as `room` (|mean Δ| within the per-seed spread, on
  both test sets): realism of the RIR is not shown to matter here; the gain is consistent
  with generic temporal smearing.
- `synthetic_room` consistently worse than `room` but better than baseline: some benefit is
  specific to measured RIRs. Their measurement-chain coloration is a confound, so it is
  not attributed to "room realism" alone.
- `synthetic_room` no better than baseline: the measured RIRs' benefit is not reproduced by
  decay time and DRR alone.
- `full_without_noise` consistently better than `full` on replay: the noise stage is
  implicated in the full chain's mixed result. Comparison with `room` is descriptive only,
  because device filters and Opus also differ.
- Any outcome, including mixed or null, is reported in full.

Construction details fixed in advance (`configs/exploratory.yaml`):
- `synthetic_room`: one synthetic RIR per measured RIR in asset-manifest order, so each clip
  draws the same RIR index as in `room` (same parameter RNG). T60 is extrapolated from a
  −5 to −35 dB Schroeder fit and DRR uses a 2.5 ms direct window, both measured on the
  trimmed, energy-normalized training-side RIRs. Generator seed 20261203. Pool table:
  `reports/exploratory/synthetic_rirs.csv`.
- `noise_lowpass`: each whole noise recording passes the same elliptic low-pass before
  cropping, power-floor check and SNR scaling, so the SNR refers to the added noise.
- `full_without_noise`: speaker → room → microphone → online Opus, one shared gate.

## Limits stated in advance

Three seeds, unpaired 816-clip replay set, a single replay setup, a small RIR pool, and a
test set already examined. Conclusions apply to this setup only.

## Addendum, 2026-12-03: follow-up conditions (written after the exploratory results)

Added after the results of sections A-C had been seen, in response to an external critique.
Everything here is post hoc twice over: it never replaces or re-ranks the main or section C
results. Written before any of these runs was trained. Runs go to `runs/followup/`, under
their own freeze record (`reports/followup/protocol_freeze.json`) and tag; seeds 0, 42 and
1234 if time allows, seed 0 alone otherwise (then no direction is called "consistent").
Same data, model, optimizer, epochs, clip order, gates and checkpoint/cutoff rules as the
main runs; scored on the clean and replay test sets like section C.

| Condition | Compared with | Question |
|---|---|---|
| `room_device` | `room`, `full_without_noise` | Does adding the speaker/microphone filters to room remove room's benefit? |
| `room_codec` | `room`, `full_without_noise` | Does adding online Opus to room remove room's benefit? |
| `baseline_fmax7k` | baseline | Does a baseline that never sees 7-8 kHz transfer better to the clean test? |
| `baseline_level_norm` | baseline | Does a baseline that cannot use absolute level transfer differently? |

Construction (`configs/exploratory.yaml`, `followup`):
- `room_device`: speaker → room → microphone, one shared gate. `room_codec`: room → online
  Opus. Both use the measured RIRs and the main parameter ranges.
- `baseline_fmax7k`: no augmentation; the 80 HTK mel bins span 0-7 kHz instead of 0-8 kHz,
  for training, validation and test. Its own scalar normalization, fitted on clean training
  clips with that front end.
- `baseline_level_norm`: no augmentation; every clip (training, validation, test) is scaled
  to the median training RMS over its non-padded part (-15.96 dBFS), then the 0.99 peak
  ceiling. Its own scalar normalization, fitted on level-normalized clean training clips.

How results are read (fixed in advance):
- `room_device` or `room_codec` worse than `room` on replay in every seed, while the other is
  not: that stage is implicated in removing room's benefit. Both worse: no single stage is
  identified. Measured RIRs already contain device coloration, so a `room_device` result is
  not read as "device effects hurt".
- `baseline_fmax7k` better than baseline on the clean test in every seed: consistent with the
  reversed 7.5 kHz cue (`reports/exploratory/split_shift/`) driving part of the validation →
  test drop. No change: the top band is not shown to be the cause.
- `baseline_level_norm` worse than baseline on replay in every seed: consistent with the
  input-sensitivity finding that replay's higher level helps the models. Better or mixed is
  reported as is.
- These two baselines change the input representation, so their comparison with the
  augmentation conditions is descriptive only.
