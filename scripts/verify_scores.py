"""Verify saved held-out scores and metrics without rerunning inference.

For every run, checkpoint role and test split written by scripts/score_runs.py:
- scores.csv lists exactly the manifest's clips, in manifest order, with manifest labels,
  finite scores and no path from manifests/exclusions.csv;
- provenance matches the checkpoint file, manifest, freeze tag/commit and checkpoint role;
- the cutoff applied is the checkpoint's own clean-validation cutoff (for the selected
  checkpoint, also the one saved in validation_metrics.json);
- metrics.json equals metrics recomputed from the saved scores.

Scope: this checks saved files only. It does not rerun inference or reconstruct training.
Writes reports/heldout/score_verification.json. Checkpoints are kept out of Git: if any is
missing (for example in a fresh clone), the script lists them and exits with status 2
without writing a report, so a saved verification is never replaced by one that could not run.

Post-hoc exploratory runs: pass --runs runs/exploratory --conditions ... and their
--freeze-record, --scoring, --plan and --output (see scripts/score_runs.py).
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import torch

from acoustic_deepfake_robustness.augmentations import EXPLORATORY_CONDITIONS, MAIN_CONDITIONS
from acoustic_deepfake_robustness.config import CONFIG
from acoustic_deepfake_robustness.evaluate import metrics

CONDITIONS = MAIN_CONDITIONS
CHECKPOINTS = {'selected': ('checkpoint.pt', 'selected_lowest_clean_validation_loss'),
               'last': ('last_checkpoint.pt', 'last_epoch_descriptive_only')}
SPLITS = ('clean_test', 'replay_test')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def verify_output(run, role, split, manifest_dir, excluded, freeze):
    folder = run / 'heldout' / f'{role}_{split}'
    if not folder.exists():
        return {'passed': False, 'error': 'missing output'}
    file_name, expected_role = CHECKPOINTS[role]
    checkpoint = torch.load(run / file_name, map_location='cpu', weights_only=True)
    manifest_path = manifest_dir / f'{split}.csv'
    manifest = read_csv(manifest_path)
    saved = read_csv(folder / 'scores.csv')
    provenance = json.loads((folder / 'provenance.json').read_text())
    result = json.loads((folder / 'metrics.json').read_text())
    labels = [int(r['label']) for r in saved]
    scores = [float(r['score']) for r in saved]
    checks = {
        'rows_match_manifest_order': [r['path'] for r in saved] == [r['path'] for r in manifest],
        'labels_match_manifest': labels == [int(r['label']) for r in manifest],
        'scores_finite': all(math.isfinite(s) for s in scores),
        'no_excluded_paths': not excluded.intersection(r['path'] for r in saved),
        'checkpoint_hash': provenance['checkpoint_sha256'] == sha256(run / file_name),
        'checkpoint_role': provenance['checkpoint_role'] == checkpoint['role'] == expected_role,
        'checkpoint_epoch': provenance['checkpoint_epoch'] == checkpoint['epoch'],
        'manifest_hash': (provenance['manifest_name'] == manifest_path.name
                          and provenance['manifest_sha256'] == sha256(manifest_path)),
        'freeze': (provenance['freeze_tag'] == freeze['tag']
                   and provenance['freeze_commit'] == freeze['commit']),
        'cutoff_is_checkpoint_validation_cutoff': result['cutoff'] == checkpoint['validation_cutoff'],
    }
    if role == 'selected':
        validation = json.loads((run / 'validation_metrics.json').read_text())
        checks['cutoff_matches_saved_validation_metrics'] = result['cutoff'] == validation['cutoff']
    checks['metrics_recomputed'] = metrics(labels, scores, result['cutoff']) == result
    return {'clips': len(saved), 'fake': sum(labels), 'real': len(labels) - sum(labels),
            'checks': checks, 'passed': all(checks.values())}


def main(runs_dir, manifest_dir, seeds, output, conditions=CONDITIONS,
         freeze_path=Path('reports/pipeline/protocol_freeze.json'),
         scoring_path=Path('reports/heldout/scoring.json'), plan=Path('reports/analysis_plan.md')):
    freeze_record = json.loads(Path(freeze_path).read_text())['current']
    scoring = json.loads(Path(scoring_path).read_text())
    freeze = {'tag': freeze_record['tag'], 'commit': scoring['sessions'][-1]['freeze_commit']}
    excluded = {r['path'] for r in read_csv(manifest_dir / 'exclusions.csv')}
    absent = [runs_dir / f'{condition}_seed{seed}' / file_name for seed in seeds for condition in conditions
              for file_name, _ in CHECKPOINTS.values()
              if not (runs_dir / f'{condition}_seed{seed}' / file_name).exists()]
    if absent:
        for path in absent:
            print(f'missing {path}')
        print(f'{len(absent)} checkpoints are missing; they are not in Git. '
              f'Nothing verified; {output} left unchanged.')
        return None
    results = {}
    for seed in seeds:
        for condition in conditions:
            run = runs_dir / f'{condition}_seed{seed}'
            for role in CHECKPOINTS:
                for split in SPLITS:
                    key = f'{run.name}/{role}_{split}'
                    try:
                        results[key] = verify_output(run, role, split, manifest_dir, excluded, freeze)
                    except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
                        results[key] = {'passed': False, 'error': f'{type(exc).__name__}: {exc}'}
                    if not results[key]['passed']:
                        print(f'FAIL {key}: {results[key].get("error") or results[key]["checks"]}')
    plan_hashes = {s['analysis_plan_sha256'] for s in scoring['sessions']}
    # Scoring must have used the frozen plan. Exploratory and follow-up freeze records pin the
    # plan's hash, and a dated addendum may be appended to the file later, so the pinned hash is
    # the reference. The main plan was written after its freeze, so there the file is compared.
    pinned_plan = freeze_record.get('analysis_plan_sha256')
    plan_reference = pinned_plan if pinned_plan is not None else sha256(plan)
    report = {
        'freeze_tag': freeze['tag'], 'freeze_commit': freeze['commit'],
        'scope': 'Saved scores, metrics and provenance only; inference is not rerun and training is not reconstructed.',
        'exclusions_applied': sorted(excluded),
        'analysis_plan': str(plan),
        'analysis_plan_reference': 'freeze record' if pinned_plan is not None else 'plan file',
        'analysis_plan_unchanged_since_scoring': plan_hashes == {plan_reference},
        'outputs': results,
    }
    report['all_passed'] = (bool(results) and all(r['passed'] for r in results.values())
                            and report['analysis_plan_unchanged_since_scoring'])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(f"All passed: {report['all_passed']} ({len(results)} outputs) -> {output}")
    return report['all_passed']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--manifests', type=Path, default=Path('manifests'))
    parser.add_argument('--seeds', type=int, nargs='+', default=CONFIG['training']['seeds'])
    parser.add_argument('--output', type=Path, default=Path('reports/heldout/score_verification.json'))
    parser.add_argument('--conditions', nargs='+', choices=[*MAIN_CONDITIONS, *EXPLORATORY_CONDITIONS],
                        default=list(CONDITIONS))
    parser.add_argument('--freeze-record', type=Path, default=Path('reports/pipeline/protocol_freeze.json'))
    parser.add_argument('--scoring', type=Path, default=Path('reports/heldout/scoring.json'))
    parser.add_argument('--plan', type=Path, default=Path('reports/analysis_plan.md'))
    args = parser.parse_args()
    passed = main(args.runs, args.manifests, args.seeds, args.output, args.conditions,
                  args.freeze_record, args.scoring, args.plan)
    raise SystemExit(2 if passed is None else 0 if passed else 1)
