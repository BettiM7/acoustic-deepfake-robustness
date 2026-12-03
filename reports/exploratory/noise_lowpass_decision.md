# Decision: train `noise_lowpass`

Recorded 2026-12-03T19:49Z, before any `noise_lowpass` training run started. HEAD at
`exploratory-freeze-20261203`; the exploratory plan (`reports/exploratory_analysis_plan.md`)
makes this condition conditional on the `lowpass_7k` rescoring being at least suggestive.

**Decision: train it** (3 seeds, 0/42/1234), with the user's approval.

**Reason** (from `reports/exploratory/input_sensitivity/summary.md`, selected checkpoints):

- On the replay test, low-passing the inputs at 7 kHz lowered EER for the noise models in
  all three seeds (−9.3, −13.0, −9.1 pp; mean −10.5). Only the full chain, which also
  contains noise, changed as much (−10.9).
- On the clean test, the noise models were among the least affected (mixed, +2.1 pp mean),
  whereas the room models lost the most (+18.8).

Together these suggest that the 7–8 kHz band interacts with the noise stage, which is what
`noise_lowpass` tests directly. The pattern only partly matches the plan's stated prediction
(it holds on the clean test, not on replay), so this is "suggestive", not confirmation.

**Nothing else changes.** The condition, filter, comparisons (`noise_lowpass` vs `noise` and
vs baseline) and reading rules are as fixed in the plan and `configs/exploratory.yaml`.
Expected cost: about 4 min per run, judging from the main noise runs' logs.
