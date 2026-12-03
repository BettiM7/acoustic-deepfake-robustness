"""Score every verified run on the held-out clean and replay test sets.

For each run (condition x seed) and each checkpoint (the selected lowest-clean-validation-
loss checkpoint, and the last-epoch checkpoint for a descriptive side note only), this
calls `evaluate.score_checkpoint` on clean_test.csv and replay_test.csv. Outputs go to
`runs/<run>/heldout/<checkpoint>_<split>/` (metrics.json, provenance.json, scores.csv).

Preconditions, checked before any held-out audio is read:
- reports/analysis_plan.md exists (its hash is recorded, so the plan predates scoring);
- reports/pipeline/run_verification.json passed for every expected run at this freeze tag;
- the freeze tag points at HEAD with a clean protocol (checked again per checkpoint).

Complete outputs are skipped. An incomplete output folder stops the script; it never
deletes anything. Writes reports/heldout/scoring.json.

Post-hoc exploratory runs are scored the same way with their own plan, freeze record,
verification report and log, e.g.
  --runs runs/exploratory --conditions synthetic_room full_without_noise
  --plan reports/exploratory_analysis_plan.md
  --freeze-record reports/exploratory/protocol_freeze.json
  --verification reports/exploratory/run_verification.json
  --output reports/exploratory/scoring.json
"""
import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from acoustic_deepfake_robustness.augmentations import EXPLORATORY_CONDITIONS, MAIN_CONDITIONS
from acoustic_deepfake_robustness.config import CONFIG
from acoustic_deepfake_robustness.evaluate import score_checkpoint
from acoustic_deepfake_robustness.train import verify_freeze

CONDITIONS = MAIN_CONDITIONS
CHECKPOINTS = {'selected': 'checkpoint.pt', 'last': 'last_checkpoint.pt'}
SPLITS = ('clean_test', 'replay_test')
OUTPUT_FILES = ('metrics.json', 'provenance.json', 'scores.csv')
PLAN = Path('reports/analysis_plan.md')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jobs(runs_dir, seeds, conditions=CONDITIONS):
    """(run, checkpoint role, split, output folder) in a fixed order."""
    return [(runs_dir / f'{condition}_seed{seed}', role, split,
             runs_dir / f'{condition}_seed{seed}' / 'heldout' / f'{role}_{split}')
            for seed in seeds for condition in conditions for role in CHECKPOINTS for split in SPLITS]


def output_status(folder: Path) -> str:
    if not folder.exists():
        return 'missing'
    return 'complete' if all((folder / name).exists() for name in OUTPUT_FILES) else 'incomplete'


def check_preconditions(runs_dir, seeds, tag, verification, conditions=CONDITIONS, plan=PLAN):
    if not Path(plan).exists():
        raise SystemExit(f'{plan} is missing: write the analysis plan before scoring')
    report = json.loads(verification.read_text())
    if report.get('freeze_tag') != tag or not report.get('all_passed'):
        raise SystemExit(f'{verification} did not pass at {tag}; run scripts/verify_runs.py first')
    expected = {f'{c}_seed{s}' for s in seeds for c in conditions}
    missing = expected - {name for name, r in report['runs'].items() if r.get('passed')}
    if missing:
        raise SystemExit(f'Runs not verified: {sorted(missing)}')
    for name in expected:
        if not (runs_dir / name / 'checkpoint.pt').exists() or not (runs_dir / name / 'last_checkpoint.pt').exists():
            raise SystemExit(f'Checkpoint missing in {runs_dir / name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--freeze-tag', default=None,
                        help='Defaults to the current tag in --freeze-record')
    parser.add_argument('--freeze-record', type=Path, default=Path('reports/pipeline/protocol_freeze.json'))
    parser.add_argument('--conditions', nargs='+', choices=[*MAIN_CONDITIONS, *EXPLORATORY_CONDITIONS],
                        default=list(CONDITIONS))
    parser.add_argument('--plan', type=Path, default=PLAN)
    parser.add_argument('--seeds', type=int, nargs='+', default=CONFIG['training']['seeds'])
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--verification', type=Path, default=Path('reports/pipeline/run_verification.json'))
    parser.add_argument('--output', type=Path, default=Path('reports/heldout/scoring.json'))
    parser.add_argument('--dry-run', action='store_true', help='Check preconditions and list jobs only')
    args = parser.parse_args()

    tag = args.freeze_tag or json.loads(args.freeze_record.read_text())['current']['tag']
    freeze = verify_freeze(tag)
    check_preconditions(args.runs, args.seeds, tag, args.verification, args.conditions, args.plan)
    todo = jobs(args.runs, args.seeds, args.conditions)
    status = {folder: output_status(folder) for *_, folder in todo}
    blocked = [folder for folder, s in status.items() if s == 'incomplete']
    pending = [job for job in todo if status[job[3]] == 'missing']
    print(f'Freeze {tag}: {len(todo) - len(pending) - len(blocked)} complete, '
          f'{len(pending)} to score, {len(blocked)} blocked')
    if blocked:
        for folder in blocked:
            print(f'  BLOCKED  {folder}: incomplete output; move it aside and rerun')
        sys.exit(1)
    if args.dry_run:
        for run, role, split, _ in pending:
            print(f'  pending  {run.name} {role} {split}')
        return

    timings = []
    for index, (run, role, split, folder) in enumerate(pending, 1):
        start = time.perf_counter()
        result = score_checkpoint(run / CHECKPOINTS[role], Path('manifests') / f'{split}.csv',
                                  args.data_root, folder, tag)
        seconds = time.perf_counter() - start
        timings.append({'run': run.name, 'checkpoint': role, 'split': split, 'seconds': round(seconds, 3)})
        # Progress only; the predeclared analysis reads metrics from the saved files.
        print(f'[{index}/{len(pending)}] {run.name} {role} {split} ({seconds:.1f} s)', flush=True)
        del result

    log = json.loads(args.output.read_text()) if args.output.exists() else {'sessions': []}
    log['sessions'].append({
        'finished_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'freeze_tag': tag, 'freeze_commit': freeze['freeze_commit'],
        'analysis_plan': str(args.plan),
        'analysis_plan_sha256': sha256(args.plan),
        'run_verification_sha256': sha256(args.verification),
        'manifest_sha256': {f'{s}.csv': sha256(Path('manifests') / f'{s}.csv') for s in SPLITS},
        'scored': timings,
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(log, indent=2) + '\n')
    print(f'Scored {len(timings)} outputs -> {args.output}. Next: python scripts/verify_scores.py')


if __name__ == '__main__':
    main()
