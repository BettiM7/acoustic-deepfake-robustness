"""Post-hoc input-sensitivity rescoring of the 18 main runs, plus a rough noise-floor estimate.

Follows reports/exploratory_analysis_plan.md (sections A and B). Models, normalization and
validation cutoffs stay fixed; only the test inputs change:

- none          unchanged inputs; must reproduce the saved held-out scores (checked first);
- level         each clip scaled to the median training RMS (non-padded part), then the peak ceiling;
- zero_padding  repeat-padded samples set to zero (replay only; training clips are never padded);
- lowpass_7k    causal elliptic low-pass at 7 kHz (configs/exploratory.yaml).

These are sensitivity measurements on fixed models, not corrected results. Nothing here
feeds back into training, thresholds or selection.

Preconditions: the exploratory freeze tag points at HEAD with a clean protocol; the plan
exists and is committed; the main runs passed verification at the main freeze tag; and the
code and settings that turn audio into scores are unchanged since that tag.

Outputs:
- runs/<run>/input_sensitivity/<variant>_<split>.csv   per-clip scores (selected checkpoint);
- reports/exploratory/input_sensitivity/metrics.csv     per run, variant, split and subset;
- reports/exploratory/input_sensitivity/summary.md      per-condition deltas, every seed shown;
- reports/exploratory/input_sensitivity/noise_floor.csv and noise_floor.md;
- reports/exploratory/input_sensitivity/provenance.json.
"""
import argparse
import csv
import hashlib
import json
import subprocess
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from acoustic_deepfake_robustness.augmentations import MAIN_CONDITIONS
from acoustic_deepfake_robustness.config import CONFIG, CONFIG_PATH
from acoustic_deepfake_robustness.data import prepare_audio
from acoustic_deepfake_robustness.evaluate import metrics
from acoustic_deepfake_robustness.exploratory import (EXPLORATORY, EXPLORATORY_CONFIG_PATH,
                                                      frame_energy_ratio_db, input_variant, rms)
from acoustic_deepfake_robustness.features import LogMel
from acoustic_deepfake_robustness.model import SpeechCNN
from acoustic_deepfake_robustness.train import environment_info, read_manifest, verify_freeze

VARIANTS = {'none': ('clean_test', 'replay_test'), 'level': ('clean_test', 'replay_test'),
            'zero_padding': ('replay_test',), 'lowpass_7k': ('clean_test', 'replay_test')}
# Everything that turns a test clip into a score; must equal the main freeze.
SCORING_PATHS = ('src/acoustic_deepfake_robustness/data.py', 'src/acoustic_deepfake_robustness/features.py',
                 'src/acoustic_deepfake_robustness/model.py', 'src/acoustic_deepfake_robustness/evaluate.py',
                 'configs/experiment.yaml', 'manifests', 'uv.lock')
REPRODUCTION_ATOL = 1e-4


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(['git', *args], capture_output=True, text=True, check=True).stdout


def check_preconditions(freeze_record, plan, main_verification):
    if not Path(freeze_record).exists():
        raise SystemExit(f'{freeze_record} is missing: freeze the exploratory protocol first')
    tag = json.loads(Path(freeze_record).read_text())['current']['tag']
    freeze = verify_freeze(tag)
    if not Path(plan).exists() or git('status', '--porcelain', '--', str(plan)).strip():
        raise SystemExit(f'{plan} must exist and be committed before rescoring')
    main_tag = EXPLORATORY['main_freeze_tag']
    report = json.loads(Path(main_verification).read_text())
    if report.get('freeze_tag') != main_tag or not report.get('all_passed'):
        raise SystemExit(f'{main_verification} did not pass at {main_tag}')
    changed = git('diff', '--name-only', main_tag, 'HEAD', '--', *SCORING_PATHS).split()
    if changed:
        raise SystemExit(f'Scoring code or settings changed since {main_tag}: {changed}')
    return tag, freeze['freeze_commit'], main_tag


def load_split(name, data_root):
    rows = read_manifest(Path('manifests') / f'{name}.csv')
    audio = [prepare_audio(data_root / r['path'], expected_sha256=r['audio_sha256']) for r in rows]
    return rows, audio


def normalized_features(waves, norm, feature, batch_size):
    out = []
    with torch.no_grad():
        for start in range(0, len(waves), batch_size):
            x = torch.from_numpy(np.stack(waves[start:start + batch_size]).astype('float32'))
            out.append(((feature(x) - norm['mean']) / norm['std']).unsqueeze(1))
    return torch.cat(out)


def score(model, features, batch_size):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(features[s:s + batch_size]) for s in range(0, len(features), batch_size)]).tolist()


def subset_metrics(labels, scores, cutoff, mask):
    labels, scores = np.asarray(labels)[mask], np.asarray(scores)[mask]
    if set(labels.tolist()) != {0, 1}:
        return None
    return {'n': int(mask.sum()), **metrics(labels, scores, cutoff)}


def summarize(records):
    """Per condition, variant, split and subset: per-seed delta vs 'none' and sign agreement."""
    base = {(r['run'], r['split'], r['subset']): r for r in records if r['variant'] == 'none'}
    grouped = defaultdict(list)
    for r in records:
        if r['variant'] == 'none':
            continue
        ref = base[(r['run'], r['split'], r['subset'])]
        grouped[(r['condition'], r['variant'], r['split'], r['subset'])].append(
            (r['seed'], 100 * (r['eer'] - ref['eer']), 100 * (r['roc_auc'] - ref['roc_auc'])))
    lines = ['# Input sensitivity of the main runs (post hoc, exploratory)', '',
             'Δ = metric(variant) − metric(unchanged inputs), same run and clips, in percentage points.',
             'Selected checkpoints only. A direction is *consistent* only if all three seeds agree in sign.',
             'These are sensitivity measurements on fixed models, not corrected results.', '']
    for variant in [v for v in VARIANTS if v != 'none']:
        for split in VARIANTS[variant]:
            for subset in ('all', 'padded'):
                keys = [(c, variant, split, subset) for c in MAIN_CONDITIONS if (c, variant, split, subset) in grouped]
                if not keys:
                    continue
                lines += [f'## {variant}: {split} ({subset} clips)', '',
                          '| Condition | ΔEER per seed (pp) | mean ΔEER | ΔAUC per seed (pp) | direction |',
                          '|---|---|---:|---|---|']
                for key in keys:
                    values = sorted(grouped[key])
                    eer = [v[1] for v in values]
                    signs = {np.sign(round(v, 6)) for v in eer}
                    direction = ('consistent increase' if signs == {1} else
                                 'consistent decrease' if signs == {-1} else 'mixed')
                    lines.append(f"| {key[0]} | {', '.join(f'{v:+.1f}' for v in eer)} | {np.mean(eer):+.1f} | "
                                 f"{', '.join(f'{v[2]:+.1f}' for v in values)} | {direction} |")
                lines.append('')
    return '\n'.join(lines)


def noise_floor(splits, train_rows, train_audio):
    rows_out = []
    for split, (rows, audio) in {**splits, 'train': (train_rows, train_audio)}.items():
        for r, a in zip(rows, audio):
            rows_out.append({'split': split, 'path': r['path'], 'label': int(r['label']),
                             'valid_samples': a.valid_samples,
                             'frame_energy_ratio_db': frame_energy_ratio_db(a.waveform, a.valid_samples)})
    lo, hi = EXPLORATORY['noise_floor']['percentiles']
    lines = ['# Rough noise-floor estimate (post hoc, descriptive)', '',
             f'Per clip: ratio of the {hi}th to the {lo}th percentile of '
             f"{EXPLORATORY['noise_floor']['frame_ms']} ms frame energy over the non-padded part, in dB.",
             'FoR clips are silence-trimmed, so the low percentile is often still speech: this is a rough',
             'lower bound on SNR, not a measured SNR. Training noise was mixed at 10–30 dB SNR.', '',
             '| Split | Label | n | median (dB) | IQR (dB) |', '|---|---|---:|---:|---|']
    for split in ('train', 'clean_test', 'replay_test'):
        for label, name in ((0, 'real'), (1, 'fake')):
            v = np.array([r['frame_energy_ratio_db'] for r in rows_out if r['split'] == split and r['label'] == label])
            q1, q2, q3 = np.percentile(v, [25, 50, 75])
            lines.append(f'| {split} | {name} | {len(v)} | {q2:.1f} | {q1:.1f}–{q3:.1f} |')
    return rows_out, '\n'.join(lines) + '\n'


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--freeze-record', type=Path, default=Path('reports/exploratory/protocol_freeze.json'))
    parser.add_argument('--plan', type=Path, default=Path('reports/exploratory_analysis_plan.md'))
    parser.add_argument('--main-verification', type=Path, default=Path('reports/pipeline/run_verification.json'))
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--seeds', type=int, nargs='+', default=CONFIG['training']['seeds'])
    parser.add_argument('--output', type=Path, default=Path('reports/exploratory/input_sensitivity'))
    args = parser.parse_args()

    tag, commit, main_tag = check_preconditions(args.freeze_record, args.plan, args.main_verification)
    runs = [args.runs / f'{c}_seed{s}' for s in args.seeds for c in MAIN_CONDITIONS]
    for run in runs:
        if (run / 'input_sensitivity').exists():
            raise SystemExit(f'{run / "input_sensitivity"} exists; move it aside to rescore')
    if args.output.exists():
        raise SystemExit(f'{args.output} exists; move it aside to rescore')
    started = time.perf_counter()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    batch_size = CONFIG['training']['batch_size']

    print('Loading training clips (level target, noise-floor reference) and test clips...', flush=True)
    train_rows = read_manifest(Path('manifests/train.csv'))
    train_audio = [prepare_audio(args.data_root / r['path'], expected_sha256=r['audio_sha256']) for r in train_rows]
    # Median non-padded RMS of the prepared (peak-limited) training clips the models saw.
    target =float(np.median([rms(a.waveform[:a.valid_samples]) for a in train_audio]))
    splits = {name: load_split(name, args.data_root) for name in ('clean_test', 'replay_test')}

    # Build every input variant once; models and normalization are fixed.
    inputs = {}
    for variant, names in VARIANTS.items():
        for name in names:
            _, audio = splits[name]
            inputs[(variant, name)] = [input_variant(a.waveform, a.valid_samples, variant, target_rms=target)
                                       for a in audio]
    feature, features_cache = LogMel(), {}

    records, reproduction = [], {}
    for run in runs:
        checkpoint = torch.load(run / 'checkpoint.pt', map_location='cpu', weights_only=True)
        if checkpoint['config_sha256'] != sha256(CONFIG_PATH):
            raise SystemExit(f'{run}: checkpoint configuration differs from experiment.yaml')
        env = json.loads((run / 'environment.json').read_text())
        if env.get('freeze_tag') != main_tag:
            raise SystemExit(f'{run} was not trained at {main_tag}')
        model = SpeechCNN()
        model.load_state_dict(checkpoint['model'])
        norm = checkpoint['normalization']
        norm_key = (norm['mean'], norm['std'])
        cutoff = checkpoint['validation_cutoff']
        for (variant, name), waves in inputs.items():
            key = (norm_key, variant, name)
            if key not in features_cache:
                features_cache[key] = normalized_features(waves, norm, feature, batch_size)
            scores = score(model, features_cache[key], batch_size)
            rows, audio = splits[name]
            labels = [int(r['label']) for r in rows]
            if variant == 'none':
                with (run / 'heldout' / f'selected_{name}' / 'scores.csv').open(newline='') as stream:
                    saved = list(csv.DictReader(stream))
                if [s['path'] for s in saved] != [r['path'] for r in rows]:
                    raise SystemExit(f'{run}: saved {name} scores are in a different clip order')
                difference = float(np.max(np.abs(np.array([float(s['score']) for s in saved]) - scores)))
                reproduction[f'{run.name}/{name}'] = difference
                if difference > REPRODUCTION_ATOL:
                    raise SystemExit(f'{run} {name}: unchanged inputs do not reproduce the saved scores '
                                     f'(max |Δ| {difference:.2e}); stopping before any variant is reported')
            folder = run / 'input_sensitivity'
            folder.mkdir(exist_ok=True)
            with (folder / f'{variant}_{name}.csv').open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['path', 'label', 'valid_samples', 'score'])
                writer.writerows((r['path'], label, a.valid_samples, s) for r, label, a, s in zip(rows, labels, audio, scores))
            padded = np.array([a.valid_samples < len(a.waveform) for a in audio])
            for subset, mask in (('all', np.ones(len(rows), bool)), ('padded', padded)):
                if subset == 'padded' and name != 'replay_test':
                    continue
                result = subset_metrics(labels, scores, cutoff, mask)
                if result is not None:
                    records.append({'run': run.name, 'condition': env['condition'], 'seed': env['seed'],
                                    'variant': variant, 'split': name, 'subset': subset, **result})
        print(f'{run.name}: scored {len(inputs)} variant/split inputs', flush=True)

    args.output.mkdir(parents=True)
    write_csv(args.output / 'metrics.csv', records)
    (args.output / 'summary.md').write_text(summarize(records))
    floor_rows, floor_md = noise_floor(splits, train_rows, train_audio)
    write_csv(args.output / 'noise_floor.csv', floor_rows)
    (args.output / 'noise_floor.md').write_text(floor_md)
    padded_counts = {name: int(sum(a.valid_samples < len(a.waveform) for a in audio))
                     for name, (_, audio) in splits.items()}
    (args.output / 'provenance.json').write_text(json.dumps({
        'finished_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'exploratory_freeze_tag': tag, 'exploratory_freeze_commit': commit, 'main_freeze_tag': main_tag,
        'analysis_plan': str(args.plan), 'analysis_plan_sha256': sha256(args.plan),
        'exploratory_config_sha256': sha256(EXPLORATORY_CONFIG_PATH),
        'main_run_verification_sha256': sha256(args.main_verification),
        'checkpoint': 'selected (lowest clean-validation loss)',
        'level_target_rms': target, 'level_target_dbfs': 20 * np.log10(target),
        'level_target_source': f'median non-padded RMS of {len(train_audio)} prepared training clips',
        'padded_clips': padded_counts, 'variants': {k: list(v) for k, v in VARIANTS.items()},
        'lowpass': EXPLORATORY['lowpass'],
        'reproduction_max_abs_score_difference': reproduction, 'reproduction_atol': REPRODUCTION_ATOL,
        'seconds': round(time.perf_counter() - started, 1), 'environment': environment_info(),
    }, indent=2) + '\n')
    print(f'Done in {time.perf_counter() - started:.0f} s -> {args.output}')


if __name__ == '__main__':
    main()
