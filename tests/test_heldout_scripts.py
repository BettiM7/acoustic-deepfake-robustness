"""Synthetic-fixture tests for held-out scoring, saved-score verification and analysis tables."""
import csv
import hashlib
import json

import numpy as np
import pytest
import torch

from acoustic_deepfake_robustness.evaluate import metrics
from scripts import analyze, score_runs, verify_scores


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_score_jobs_and_output_status(tmp_path):
    todo = score_runs.jobs(tmp_path, [0])
    assert len(todo) == 6 * 2 * 2
    assert todo[0][3] == tmp_path / 'baseline_seed0' / 'heldout' / 'selected_clean_test'
    folder = todo[0][3]
    assert score_runs.output_status(folder) == 'missing'
    folder.mkdir(parents=True)
    (folder / 'metrics.json').write_text('{}')
    assert score_runs.output_status(folder) == 'incomplete'
    (folder / 'provenance.json').write_text('{}')
    (folder / 'scores.csv').write_text('')
    assert score_runs.output_status(folder) == 'complete'


def test_scoring_refuses_unverified_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    verification = tmp_path / 'verification.json'
    verification.write_text(json.dumps({'freeze_tag': 'tag', 'all_passed': True,
                                        'runs': {'baseline_seed0': {'passed': True}}}))
    with pytest.raises(SystemExit, match='analysis plan'):
        score_runs.check_preconditions(tmp_path, [0], 'tag', verification)
    (tmp_path / 'reports').mkdir()
    (tmp_path / 'reports' / 'analysis_plan.md').write_text('plan')
    with pytest.raises(SystemExit, match='not verified'):
        score_runs.check_preconditions(tmp_path, [0], 'tag', verification)
    with pytest.raises(SystemExit, match='did not pass'):
        score_runs.check_preconditions(tmp_path, [0], 'other-tag', verification)


def make_scored_run(root, manifest, cutoff=0.0):
    run = root / 'baseline_seed0'
    run.mkdir(parents=True)
    torch.save({'role': 'selected_lowest_clean_validation_loss', 'epoch': 3, 'validation_cutoff': cutoff},
               run / 'checkpoint.pt')
    (run / 'validation_metrics.json').write_text(json.dumps({'cutoff': cutoff}))
    rows = list(csv.DictReader(manifest.open(newline='')))
    labels = [int(r['label']) for r in rows]
    scores = [1.5 if y else -1.0 for y in labels]
    scores[0] = 0.5  # one real clip above the cutoff
    folder = run / 'heldout' / 'selected_replay_test'
    write_rows(folder / 'scores.csv', [{'path': r['path'], 'label': y, 'score': s} for r, y, s in zip(rows, labels, scores)])
    (folder / 'metrics.json').write_text(json.dumps(metrics(labels, scores, cutoff)))
    (folder / 'provenance.json').write_text(json.dumps({
        'checkpoint_sha256': hashlib.sha256((run / 'checkpoint.pt').read_bytes()).hexdigest(),
        'checkpoint_role': 'selected_lowest_clean_validation_loss', 'checkpoint_epoch': 3,
        'manifest_name': 'replay_test.csv', 'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
        'freeze_tag': 'tag', 'freeze_commit': 'abc'}))
    return run, folder


def test_score_verifier_passes_and_catches_changes(tmp_path):
    manifest = tmp_path / 'manifests' / 'replay_test.csv'
    write_rows(manifest, [{'path': f'c{i}.wav', 'label': i % 2} for i in range(6)])
    run, folder = make_scored_run(tmp_path / 'runs', manifest)
    freeze = {'tag': 'tag', 'commit': 'abc'}
    result = verify_scores.verify_output(run, 'selected', 'replay_test', manifest.parent, set(), freeze)
    assert result['passed'], result['checks']
    assert not verify_scores.verify_output(run, 'selected', 'replay_test', manifest.parent, {'c1.wav'}, freeze)['passed']
    # A tampered metric no longer matches the saved scores.
    saved = json.loads((folder / 'metrics.json').read_text())
    saved['eer'] += 0.01
    (folder / 'metrics.json').write_text(json.dumps(saved))
    result = verify_scores.verify_output(run, 'selected', 'replay_test', manifest.parent, set(), freeze)
    assert not result['checks']['metrics_recomputed']


def test_paired_deltas_and_direction():
    rows = []
    for seed, base_eer, room_eer in [(0, .30, .20), (42, .30, .25), (1234, .30, .35)]:
        for condition, eer in (('baseline', base_eer), ('room', room_eer)):
            rows.append({'condition': condition, 'seed': seed, 'split': 'replay_test', 'checkpoint': 'selected',
                         **{m: eer for m in analyze.METRICS}})
    deltas = analyze.paired_deltas(rows)
    eer = {d['seed']: d['delta_pp'] for d in deltas if d['metric'] == 'eer'}
    assert eer == pytest.approx({0: -10.0, 42: -5.0, 1234: 5.0})
    summary = {(s['metric']): s for s in analyze.summarize(deltas, [0, 42, 1234])}
    assert summary['eer']['seeds_improved'] == 2 and summary['eer']['direction'] == 'mixed'
    assert summary['eer']['mean_delta_pp'] == pytest.approx(-10 / 3)
    # For AUC the same deltas count as worse, since higher AUC is better.
    assert summary['roc_auc']['seeds_improved'] == 1


def test_results_tables_from_saved_metrics(tmp_path):
    rng = np.random.default_rng(0)
    seeds = [0, 42, 1234]
    for seed in seeds:
        for condition in analyze.CONDITIONS:
            run = tmp_path / f'{condition}_seed{seed}'
            values = lambda: {**{m: float(rng.uniform(0, .5)) for m in analyze.METRICS}, 'cutoff': 0.0}
            run.mkdir()
            (run / 'validation_metrics.json').write_text(json.dumps(values()))
            for role in ('selected', 'last'):
                for split in ('clean_test', 'replay_test'):
                    folder = run / 'heldout' / f'{role}_{split}'
                    folder.mkdir(parents=True)
                    (folder / 'metrics.json').write_text(json.dumps(values()))
    out = tmp_path / 'report'
    analyze.run_results(tmp_path, seeds, out)
    long_rows = list(csv.DictReader((out / 'metrics_long.csv').open()))
    assert len(long_rows) == 3 * 6 * 5
    assert len(list(csv.DictReader((out / 'paired_deltas.csv').open()))) == 3 * 5 * 3 * len(analyze.METRICS)
    assert all((out / name).exists() for name in ('eer_by_condition.png', 'delta_eer.png', 'replay_operating_point.png'))
    assert 'Paired ΔEER' in (out / 'results_tables.md').read_text()


def test_score_verification_without_checkpoints_writes_nothing(tmp_path):
    """A clone has scores but no checkpoints: report the gap, keep the saved report."""
    (tmp_path / 'runs' / 'baseline_seed0').mkdir(parents=True)
    (tmp_path / 'manifests').mkdir()
    (tmp_path / 'manifests' / 'exclusions.csv').write_text('path,reason\n')
    freeze = tmp_path / 'freeze.json'
    freeze.write_text(json.dumps({'current': {'tag': 'tag'}}))
    scoring = tmp_path / 'scoring.json'
    scoring.write_text(json.dumps({'sessions': [{'freeze_commit': 'c', 'analysis_plan_sha256': 'h'}]}))
    output = tmp_path / 'score_verification.json'
    passed = verify_scores.main(tmp_path / 'runs', tmp_path / 'manifests', [0], output, ('baseline',),
                                freeze, scoring, tmp_path / 'plan.md')
    assert passed is None and not output.exists()
