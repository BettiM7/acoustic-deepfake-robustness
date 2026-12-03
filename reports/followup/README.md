# Follow-up training runs (post hoc; to be run by the user)

Plan: the dated addendum at the end of `reports/exploratory_analysis_plan.md`. Conditions:
`room_device`, `room_codec`, `baseline_fmax7k`, `baseline_level_norm`. Code and tests are in
place (`uv run --locked pytest` passes); nothing has been trained or scored.

Each run takes as long as a main run; codec conditions are the slowest (online Opus).

## Steps

1. Commit the protocol change (code, `configs/exploratory.yaml`, the plan addendum). Do not tag
   yet: as for the exploratory freeze, the tag goes on the later commit that adds the freeze
   record and changes no protocol path.
2. Fit the two front-end normalizations on clean training clips:

   ```bash
   uv run --locked python -m acoustic_deepfake_robustness.train fit-normalization --data-root data --condition baseline_fmax7k --output runs/followup/normalization_baseline_fmax7k.json
   ```

   ```bash
   uv run --locked python -m acoustic_deepfake_robustness.train fit-normalization --data-root data --condition baseline_level_norm --output runs/followup/normalization_baseline_level_norm.json
   ```

3. Write `reports/followup/protocol_freeze.json` in the same shape as
   `reports/exploratory/protocol_freeze.json`, with `tag`, the conditions, `runs_folder:
   runs/followup`, the main `normalization` (normalization_v3.json) and a
   `normalization_by_condition` entry `{path, sha256}` for each front-end baseline.
   (Ask Claude to write it once step 2 is done.) Commit it and tag that commit, e.g.
   `followup-freeze-20261203`.
4. Train (seed 0 first; add 42 and 1234 if time allows):

   ```bash
   uv run --locked python scripts/run_experiments.py --freeze-record reports/followup/protocol_freeze.json --runs runs/followup --conditions room_device room_codec baseline_fmax7k baseline_level_norm --seeds 0 --verification-output reports/followup/run_verification.json
   ```

   The runner ends by verifying the runs against the main baseline's logs.
5. Score and verify:

   ```bash
   uv run --locked python scripts/score_runs.py --runs runs/followup --conditions room_device room_codec baseline_fmax7k baseline_level_norm --seeds 0 --plan reports/exploratory_analysis_plan.md --freeze-record reports/followup/protocol_freeze.json --verification reports/followup/run_verification.json --output reports/followup/scoring.json
   ```
