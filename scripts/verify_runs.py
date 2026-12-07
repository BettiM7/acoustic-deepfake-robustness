"""Verify finished training runs against the protocol freeze; never reads held-out audio.

Per run: freeze tag/commit and clean protocol, config/normalization/manifest/lock
identities, 20 epochs, selected checkpoint = lowest clean-validation loss, last
checkpoint = final epoch, logged clip order/labels/gates against the seeded streams,
augmentation applied exactly on gated clips with the condition's parameters logged,
validation cutoff rule and metrics recomputed from saved scores, and (unless
--skip-inference) reloading the checkpoint reproduces the clean-validation scores.

Across runs of the same seed: every condition logged the same clips, labels and
gates in every epoch. With --reference-runs (exploratory runs), each seed must also
match the main baseline's logs. Exploratory runs must log only synthetic RIRs or
low-passed noises where their condition requires it, and record the exploratory
config hash. Writes reports/pipeline/run_verification.json (or --output).

Checkpoints and augmentation logs are kept out of Git. If any run folder lacks them (for
example in a fresh clone), the script lists those runs and exits with status 2 without
writing a report, so a saved verification is never replaced by one that could not run.
"""
import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from acoustic_deepfake_robustness.augmentations import FOLLOWUP_CONDITIONS, STAGES, epoch_gates
from acoustic_deepfake_robustness.config import CONFIG, config_digest
from acoustic_deepfake_robustness.evaluate import metrics, validation_cutoff
from acoustic_deepfake_robustness.model import SpeechCNN
from acoustic_deepfake_robustness.train import clean_scores, feature_for, read_manifest

# Parameters each condition must log on an augmented clip.
REQUIRED = {
    'room': {'rir_id'},
    'noise': {'noise_id', 'snr_db', 'noise_offset', 'noise_scale', 'noise_redraws'},
    'device': {'speaker_hp_hz', 'speaker_lp_hz', 'mic_hp_hz', 'mic_lp_hz'},
    'codec': {'bitrate_kbps', 'codec_backend'},
}
REQUIRED['full'] = set().union(*REQUIRED.values())
REQUIRED['synthetic_room'] = REQUIRED['room']
REQUIRED['noise_lowpass'] = REQUIRED['noise']
REQUIRED['full_without_noise'] = REQUIRED['device'] | REQUIRED['room'] | REQUIRED['codec']
REQUIRED['room_device'] = REQUIRED['device'] | REQUIRED['room']
REQUIRED['room_codec'] = REQUIRED['room'] | REQUIRED['codec']
EXPECTED_BACKEND = {'codec': 'cache', 'full': 'online', 'full_without_noise': 'online', 'room_codec': 'online'}
# Logged asset-ID prefixes that exploratory conditions must use on every augmented clip.
EXPECTED_ASSET_PREFIX = {'synthetic_room': ('rir_id', 'synthetic/'), 'noise_lowpass': ('noise_id', 'lowpass/')}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def log_digests(run, epochs):
    """Per-epoch hash of the logged (path, label, gate) sequence."""
    digests = []
    for epoch in range(epochs):
        rows = [json.loads(line) for line in (run / f'augmentation_epoch_{epoch + 1:02d}.jsonl').read_text().splitlines()]
        digests.append(hashlib.sha256(json.dumps([[r['path'], r['label'], r['gate']] for r in rows]).encode()).hexdigest())
    return digests


# Run files that verification needs but Git does not carry (see .gitignore).
LOCAL_ONLY = ('checkpoint.pt', 'last_checkpoint.pt', 'augmentation_epoch_01.jsonl')


def missing_local_files(run):
    return [name for name in LOCAL_ONLY if not (run / name).exists()]


def order_and_gates(seed, epoch, count):
    order = np.random.default_rng(np.random.SeedSequence([seed, epoch, 0x4f524445])).permutation(count)
    return order, epoch_gates(seed, epoch, count).tolist()


def verify_run(run, freeze, tag_commit, train, val, data_root, inference):
    env = json.loads((run / 'environment.json').read_text())
    condition, seed = env['condition'], env['seed']
    checks, epoch_digests = {}, []
    checks['freeze_tag'] = env.get('freeze_tag') == freeze['tag']
    checks['commit_is_tag'] = env.get('git_commit') == tag_commit
    checks['git_dirty_false'] = env.get('git_dirty') is False
    checks['config'] = sha256(run / 'config.yaml') == freeze['config_sha256'] == env['config_sha256']
    checks['resolved_config'] = env['resolved_config_sha256'] == config_digest(CONFIG)
    # Follow-up baselines with their own front end have their own normalization file.
    expected_norm = freeze.get('normalization_by_condition', {}).get(condition, freeze['normalization'])
    checks['normalization'] = sha256(run / 'normalization.json') == expected_norm['sha256'] == env['normalization_sha256']
    checks['manifests'] = env['manifest_sha256'] == freeze['manifest_sha256']
    checks['uv_lock'] = env['uv_lock_sha256'] == freeze['uv_lock_sha256']

    epochs = CONFIG['training']['epochs']
    history = json.loads((run / 'history.json').read_text())
    checks['all_epochs'] = [h['epoch'] for h in history] == list(range(1, epochs + 1))
    best = min(history, key=lambda h: h['validation_loss'])
    selected = torch.load(run / 'checkpoint.pt', weights_only=True)
    last = torch.load(run / 'last_checkpoint.pt', weights_only=True)
    checks['selected_is_lowest_validation_loss'] = (selected['epoch'] == best['epoch'] and
                                                    selected['role'] == 'selected_lowest_clean_validation_loss')
    checks['last_is_final_epoch'] = last['epoch'] == epochs and last['role'] == 'last_epoch_descriptive_only'

    labels = {r['path']: int(r['label']) for r in train}
    logs_ok, applied_ok, params_ok, backend_ok, assets_ok = True, True, True, True, True
    applied_count = redraws = 0
    for epoch in range(epochs):
        rows = [json.loads(line) for line in (run / f'augmentation_epoch_{epoch + 1:02d}.jsonl').read_text().splitlines()]
        order, gates = order_and_gates(seed, epoch, len(train))
        logs_ok &= (len(rows) == len(train) and [r['path'] for r in rows] == [train[i]['path'] for i in order]
                    and all(r['label'] == labels[r['path']] for r in rows)
                    and [r['gate'] for r in rows] == gates)
        applied_ok &= [r['applied'] for r in rows] == [g and bool(STAGES[condition]) for g in gates]
        for r in rows:
            if r['applied']:
                applied_count += 1
                params_ok &= REQUIRED[condition] <= r.keys()
                redraws += r.get('noise_redraws', 0)
                if condition in EXPECTED_BACKEND:
                    backend_ok &= r.get('codec_backend') == EXPECTED_BACKEND[condition]
                if condition in EXPECTED_ASSET_PREFIX:
                    key, prefix = EXPECTED_ASSET_PREFIX[condition]
                    assets_ok &= str(r.get(key, '')).startswith(prefix)
        epoch_digests.append(hashlib.sha256(json.dumps([[r['path'], r['label'], r['gate']] for r in rows]).encode()).hexdigest())
    checks['order_labels_gates_match_seeded_streams'] = bool(logs_ok)
    checks['applied_exactly_on_gated_clips'] = bool(applied_ok)
    checks['condition_parameters_logged'] = bool(params_ok)
    checks['codec_backend'] = bool(backend_ok)
    if condition in EXPECTED_ASSET_PREFIX or condition == 'full_without_noise' or condition in FOLLOWUP_CONDITIONS:
        checks['exploratory_assets'] = bool(assets_ok)
        # Compare with the hash pinned in this study's freeze record, not the current file:
        # configs/exploratory.yaml gained the follow-up settings after the exploratory runs.
        pinned = freeze.get('exploratory_config_sha256')
        checks['exploratory_config'] = pinned is not None and env.get('exploratory_config_sha256') == pinned

    with (run / 'validation_scores.csv').open(newline='') as stream:
        saved = list(csv.DictReader(stream))
    checks['validation_rows_match_manifest'] = [r['path'] for r in saved] == [r['path'] for r in val]
    y, s = [int(r['label']) for r in saved], [float(r['score']) for r in saved]
    saved_metrics = json.loads((run / 'validation_metrics.json').read_text())
    checks['cutoff_rule'] = validation_cutoff(y, s) == selected['validation_cutoff'] == saved_metrics['cutoff']
    checks['validation_metrics_recomputed'] = metrics(y, s, saved_metrics['cutoff']) == saved_metrics
    if inference:
        model = SpeechCNN()
        model.load_state_dict(selected['model'])
        front = selected.get('front_end')
        _, again = clean_scores(model, feature_for(front), val, data_root, selected['normalization'],
                                CONFIG['training']['batch_size'], front=front)
        checks['reload_reproduces_validation_scores'] = bool(np.allclose(again, s, atol=1e-5))
    summary = {'condition': condition, 'seed': seed, 'selected_epoch': selected['epoch'],
               'augmented_clip_epochs': applied_count, 'noise_redraws': redraws,
               'checks': checks, 'passed': all(checks.values())}
    return summary, epoch_digests


def main(runs_dir, data_root, output, inference, freeze_record=Path('reports/pipeline/protocol_freeze.json'),
         reference_runs=None):
    freeze = json.loads(Path(freeze_record).read_text())['current']
    tag_commit = subprocess.run(['git', 'rev-list', '-n', '1', freeze['tag']], capture_output=True,
                                text=True, check=True).stdout.strip()
    train, val = read_manifest('manifests/train.csv'), read_manifest('manifests/validation.csv')
    torch.set_num_threads(1)
    runs = sorted(p for p in runs_dir.iterdir() if (p / 'environment.json').exists())
    absent = {run.name: missing_local_files(run) for run in runs if missing_local_files(run)}
    if absent:
        for name, files in absent.items():
            print(f'{name}: missing {", ".join(files)}')
        print(f'{len(absent)} of {len(runs)} runs lack local training files that are not in Git '
              f'(or are incomplete). Nothing verified; {output} left unchanged.')
        return None
    results, digests = {}, {}
    for run in runs:
        if not (run / 'history.json').exists() or not (run / 'last_checkpoint.pt').exists():
            results[run.name] = {'passed': False, 'error': 'incomplete run'}
            continue
        try:
            results[run.name], digests[run.name] = verify_run(run, freeze, tag_commit, train, val, data_root, inference)
        except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
            results[run.name] = {'passed': False, 'error': f'{type(exc).__name__}: {exc}'}
        print(f"{run.name}: {'PASS' if results[run.name]['passed'] else 'FAIL'}", flush=True)
    matched = {}
    for seed in sorted({r['seed'] for r in results.values() if 'seed' in r}):
        names = [n for n, r in results.items() if r.get('seed') == seed and n in digests]
        same = len({tuple(digests[n]) for n in names}) == 1
        matched[str(seed)] = {'runs': names, 'same_clips_labels_gates_every_epoch': same}
        if reference_runs is not None:
            reference = Path(reference_runs) / f'baseline_seed{seed}'
            try:
                ref = log_digests(reference, CONFIG['training']['epochs'])
            except OSError:
                ref = None
            matched[str(seed)]['reference_run'] = str(reference)
            matched[str(seed)]['same_clips_labels_gates_every_epoch'] = same and all(tuple(digests[n]) == tuple(ref or ()) for n in names)
    report = {'freeze_tag': freeze['tag'], 'freeze_commit': tag_commit,
              'scope': 'Training and clean-validation artifacts only; no held-out audio or scores. '
                       'Initialization equality across conditions is covered by fixture tests, not by saved artifacts.',
              'inference_rerun': inference, 'runs': results, 'matched_seeds': matched,
              'all_passed': bool(results) and all(r['passed'] for r in results.values())
                            and all(m['same_clips_labels_gates_every_epoch'] for m in matched.values())}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(f"All passed: {report['all_passed']} ({len(results)} runs) -> {output}")
    for seed, m in matched.items():
        print(f"seed {seed}: {len(m['runs'])} runs, matched clips/labels/gates: {m['same_clips_labels_gates_every_epoch']}")
    return report['all_passed']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('reports/pipeline/run_verification.json'))
    parser.add_argument('--skip-inference', action='store_true', help='Skip reloading checkpoints to rescore clean validation')
    parser.add_argument('--freeze-record', type=Path, default=Path('reports/pipeline/protocol_freeze.json'))
    parser.add_argument('--reference-runs', type=Path,
                        help='Main-study runs folder; each seed must match its baseline logs (exploratory runs)')
    args = parser.parse_args()
    passed = main(args.runs, args.data_root, args.output, not args.skip_inference,
                  args.freeze_record, args.reference_runs)
    raise SystemExit(2 if passed is None else 0 if passed else 1)
