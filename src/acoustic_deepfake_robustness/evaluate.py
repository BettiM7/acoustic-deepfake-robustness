"""Fake-positive ranking and validation-selected operating-point metrics."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def roc_points(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    if labels.ndim != 1 or scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError('Expected matching one-dimensional finite scores and labels')
    if set(labels.tolist()) != {0, 1}:
        raise ValueError('Both real (0) and fake (1) labels are required')
    return roc_curve(labels, scores, pos_label=1, drop_intermediate=False)


def validation_cutoff(labels, scores):
    """Observed score where false-positive and false-negative rates are closest; higher on ties.

    roc_curve prepends an artificial +inf threshold (nothing called fake). It is not an
    observed score, so it is excluded: with fully tied scores the rule would otherwise
    choose +inf, an unusable cutoff that is also invalid JSON.
    """
    fpr, tpr, thresholds = roc_points(labels, scores)
    observed = np.isfinite(thresholds)
    fpr, tpr, thresholds = fpr[observed], tpr[observed], thresholds[observed]
    distance = np.abs(fpr - (1 - tpr))
    return float(np.max(thresholds[np.isclose(distance, distance.min(), rtol=0, atol=1e-12)]))


def metrics(labels, scores, cutoff):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    fpr, tpr, _ = roc_points(labels, scores)
    fnr = 1 - tpr
    # Linear interpolation at the crossing; this is descriptive, not a cutoff.
    delta = fpr - fnr
    index = int(np.flatnonzero(delta >= 0)[0])
    if index == 0:
        eer = (fpr[0] + fnr[0]) / 2
    else:
        fraction = -delta[index-1] / (delta[index] - delta[index-1])
        eer = fpr[index-1] + fraction * (fpr[index] - fpr[index-1])
    predictions = scores >= cutoff
    fake_as_real = float(np.mean(~predictions[labels == 1]))
    real_as_fake = float(np.mean(predictions[labels == 0]))
    return {'eer': float(eer), 'roc_auc': float(roc_auc_score(labels, scores)),
            'balanced_accuracy': 1 - (fake_as_real + real_as_fake) / 2,
            'fake_as_real': fake_as_real, 'real_as_fake': real_as_fake, 'cutoff': float(cutoff)}


def score_checkpoint(checkpoint_path, manifest_path, data_root, output_dir, freeze_tag=None):
    """Score an already selected checkpoint.

    Held-out manifests (clean_test.csv, replay_test.csv) require freeze_tag: the tag
    must point at HEAD with no protocol changes, and the run must have been trained
    at that same tag and commit with a clean protocol tree.
    """
    import csv
    import hashlib
    import json
    from pathlib import Path
    import torch
    from .model import SpeechCNN
    from .train import check_overlap, clean_scores, feature_for, read_manifest, verify_freeze
    from .config import CONFIG, CONFIG_PATH, config_digest

    checkpoint_path, manifest_path, output_dir = Path(checkpoint_path), Path(manifest_path), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError('Choose a new output directory')
    freeze = {'freeze_tag': None, 'freeze_commit': None}
    if manifest_path.name in ('clean_test.csv', 'replay_test.csv'):
        if freeze_tag is None:
            raise ValueError('Held-out scoring requires a freeze tag')
        freeze = verify_freeze(freeze_tag)
        run_env = json.loads((checkpoint_path.parent / 'environment.json').read_text())
        if (run_env.get('freeze_tag') != freeze_tag or run_env.get('git_commit') != freeze['freeze_commit']
                or run_env.get('git_dirty') is not False):
            raise ValueError('Checkpoint was not trained at the frozen protocol; retrain at the freeze tag')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    if digest(CONFIG_PATH) != checkpoint['config_sha256']:
        raise ValueError('Current configuration does not match the training checkpoint')
    if config_digest(CONFIG) != checkpoint['resolved_config_sha256']:
        raise ValueError('Effective configuration does not match the training checkpoint')
    resolved = json.loads((checkpoint_path.parent / 'resolved_config.json').read_text())
    if config_digest(resolved) != checkpoint['resolved_config_sha256']:
        raise ValueError('Saved effective configuration does not match the checkpoint')
    identities = checkpoint['manifest_sha256']
    if identities.get(manifest_path.name) != digest(manifest_path):
        raise ValueError('Evaluation manifest differs from the training-time manifest')
    saved = checkpoint_path.parent / 'manifests'
    for name, expected in identities.items():
        if digest(saved / name) != expected:
            raise ValueError(f'Training-time manifest snapshot differs: {name}')
    rows = read_manifest(manifest_path)
    if manifest_path.name in ('clean_test.csv', 'replay_test.csv'):
        check_overlap(read_manifest(saved / 'train.csv'), read_manifest(saved / 'validation.csv'), rows)
        with (saved / 'exclusions.csv').open(newline='') as stream:
            excluded = {row['path'] for row in csv.DictReader(stream)}
        if excluded.intersection(row['path'] for row in rows):
            raise ValueError('Evaluation manifest contains an explicitly excluded path')
    model = SpeechCNN()
    model.load_state_dict(checkpoint['model'])
    # Follow-up baselines carry their own input front end; every other checkpoint has none.
    front = checkpoint.get('front_end')
    labels, scores = clean_scores(model, feature_for(front), rows, Path(data_root),
                                  checkpoint['normalization'], CONFIG['training']['batch_size'], front=front)
    result = metrics(labels, scores, checkpoint['validation_cutoff'])
    output_dir.mkdir(parents=True)
    (output_dir / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    (output_dir / 'provenance.json').write_text(json.dumps({
        'checkpoint_sha256': digest(checkpoint_path),
        'manifest_name': manifest_path.name,
        'manifest_sha256': digest(manifest_path),
        'config_sha256': checkpoint['config_sha256'],
        'checkpoint_epoch': checkpoint['epoch'],
        **freeze,
        'checkpoint_role': checkpoint.get('role'),
    }, indent=2))
    with (output_dir / 'scores.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['path', 'label', 'score'])
        writer.writerows((r['path'], label, score) for r, label, score in zip(rows, labels, scores))
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Score a checkpoint after the required protocol freeze.')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--freeze-tag', help='Required for clean_test.csv and replay_test.csv')
    args = parser.parse_args()
    score_checkpoint(args.checkpoint, args.manifest, args.data_root, args.output, args.freeze_tag)


if __name__ == '__main__':
    main()
