"""Short six-condition integration smoke on a balanced train/validation subset.

This changes training settings in memory for a one-epoch smoke. It is not a main
experiment and never reads held-out audio. Outputs go to a temporary directory;
the compact verification report records no model scores.
"""
import argparse
import csv
import json
from pathlib import Path
import shutil
import signal
import tempfile
import time

import torch

from acoustic_deepfake_robustness import train as pipeline
from acoustic_deepfake_robustness.assets import load_asset_pools
from acoustic_deepfake_robustness.evaluate import metrics, score_checkpoint


def subset(source, count_per_label):
    rows = pipeline.read_manifest(source)
    return [row for label in ('0', '1') for row in [r for r in rows if r['label'] == label][:count_per_label]]


def write_manifest(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--cache', type=Path, default=Path('data/codec_cache'))
    parser.add_argument('--output', type=Path, default=Path('reports/pipeline/smoke_test.json'))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Refusing to overwrite the smoke report')
    signal.alarm(50)
    start = time.perf_counter()
    torch.set_num_threads(1)
    pipeline.CONFIG['training']['epochs'] = 1
    pipeline.CONFIG['training']['batch_size'] = 2
    train_rows = subset(Path('manifests/train.csv'), 2)
    val_rows = subset(Path('manifests/validation.csv'), 1)
    conditions = ('baseline', 'room', 'noise', 'device', 'codec', 'full')
    pools = load_asset_pools(Path('manifests/augmentation_assets.csv'), args.data_root)
    pipeline.load_asset_pools = lambda manifest, root: pools
    summary = {}
    with tempfile.TemporaryDirectory(prefix='aurigin_smoke_') as temporary:
        root = Path(temporary)
        manifests = root / 'manifests'; manifests.mkdir()
        write_manifest(manifests / 'train.csv', train_rows)
        write_manifest(manifests / 'validation.csv', val_rows)
        shutil.copyfile('manifests/augmentation_assets.csv', manifests / 'augmentation_assets.csv')
        norm = root / 'normalization.json'
        pipeline.prepare_normalization(args.data_root, manifests / 'train.csv', norm)
        for condition in conditions:
            output = root / condition
            pipeline.train(args.data_root, args.cache, output, condition, 0, norm, manifests)
            with (output / 'augmentation_epoch_01.jsonl').open() as stream:
                entries = [json.loads(line) for line in stream]
            with (output / 'validation_scores.csv').open(newline='') as stream:
                scores = list(csv.DictReader(stream))
            saved = json.loads((output / 'validation_metrics.json').read_text())
            calculated = metrics([int(r['label']) for r in scores],
                                 [float(r['score']) for r in scores], saved['cutoff'])
            assert saved == calculated
            reloaded = score_checkpoint(output / 'checkpoint.pt', manifests / 'validation.csv',
                                        args.data_root, root / (condition + '_reload'))
            assert saved == reloaded
            checkpoint = torch.load(output / 'checkpoint.pt', weights_only=True)
            assert checkpoint['epoch'] == 1 and checkpoint['role'] == 'selected_lowest_clean_validation_loss'
            assert (output / 'last_checkpoint.pt').exists()
            assert (output / 'normalization.json').read_bytes() == norm.read_bytes()
            assert len(entries) == 4 and len(scores) == 2
            summary[condition] = {'examples': len(entries), 'validation_examples': len(scores),
                                  'order_labels_gates': [[r['path'], r['label'], r['gate']] for r in entries],
                                  'applied': [r['applied'] for r in entries],
                                  'checkpoint_reload_metrics_match': True}
        reference = summary['baseline']['order_labels_gates']
        assert any(r[2] for r in reference) and not all(r[2] for r in reference)
        for condition in conditions:
            assert summary[condition]['order_labels_gates'] == reference
            assert summary[condition]['applied'] == [r[2] and condition != 'baseline' for r in reference]
        report = {'scope': 'Four real training clips, two clean validation clips, balanced by label; one epoch, batch size 2, seed 0. Not main results; no held-out audio.',
                  'training_manifest_sha256': pipeline.sha256('manifests/train.csv'),
                  'validation_manifest_sha256': pipeline.sha256('manifests/validation.csv'),
                  'asset_manifest_sha256': pipeline.sha256('manifests/augmentation_assets.csv'),
                  'settings': {'epochs': 1, 'batch_size': 2, 'torch_threads': 1, 'seed': 0},
                  'elapsed_seconds': time.perf_counter() - start, 'conditions': summary,
                  'environment': pipeline.environment_info()}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        print(f"Six-condition smoke passed in {report['elapsed_seconds']:.2f} seconds")


if __name__ == '__main__':
    main()
