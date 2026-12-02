"""Superseded by scripts/smoke_test.py, which checks the same clips through all six
conditions and also trains, reloads and validates; its report was removed as redundant.

Short real-training-clip integration check; never reads held-out audio."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import time

import numpy as np
import soundfile as sf
import torch

from acoustic_deepfake_robustness.codec_cache import ffmpeg_build
from acoustic_deepfake_robustness.features import LogMel
from acoustic_deepfake_robustness.model import SpeechCNN
from acoustic_deepfake_robustness.train import epoch_examples, read_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--cache', type=Path, default=Path('data/codec_cache'))
    parser.add_argument('--output', type=Path, default=Path('reports/pipeline/training_loader_check.json'))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Refusing to overwrite the existing report')
    signal.alarm(45)
    start = time.perf_counter()
    rows = read_manifest(Path('manifests/train.csv'))
    sample = [row for label in ('0', '1') for row in [r for r in rows if r['label'] == label][:2]]
    assets = read_asset_examples(args.data_root)
    build = ffmpeg_build()
    torch.set_num_threads(1)
    feature, model = LogMel().eval(), SpeechCNN().eval()
    results = {}
    with torch.inference_mode():
        for condition in ('baseline', 'room', 'noise', 'device', 'codec', 'full'):
            examples = list(epoch_examples(sample, args.data_root, condition, 0, 0,
                                           assets['rir'], assets['noise'], args.cache, build))
            results[condition] = []
            for row, wave, gate, info in examples:
                mel = feature(torch.as_tensor(wave, dtype=torch.float32))
                output = model(mel.unsqueeze(0).unsqueeze(0))
                if mel.shape != (80, 197) or output.shape != (1,) or not torch.isfinite(output).all():
                    raise AssertionError('Invalid feature or model output')
                results[condition].append({'path': row['path'], 'label': int(row['label']),
                                           'gate': gate, 'details': info})
    reference = [(row['path'], row['label'], row['gate']) for row in results['baseline']]
    if not any(gate for _, _, gate in reference) or all(gate for _, _, gate in reference):
        raise AssertionError('Example requires both gate states')
    for condition, entries in results.items():
        if [(row['path'], row['label'], row['gate']) for row in entries] != reference:
            raise AssertionError(f'Order, labels or gates differ for {condition}')
        for row in entries:
            expected = row['gate'] and condition != 'baseline'
            if row['details']['applied'] != expected:
                raise AssertionError(f'Unexpected application in {condition}')
            if expected and condition in ('codec', 'full'):
                backend = 'cache' if condition == 'codec' else 'online'
                if row['details']['codec_backend'] != backend:
                    raise AssertionError('Unexpected codec backend')
    report = {'scope': 'Four clean training clips; one reviewed RIR and one reviewed noise asset; untrained model. No held-out audio or trained-model scores.',
              'training_manifest_sha256': hashlib.sha256(Path('manifests/train.csv').read_bytes()).hexdigest(),
              'assets': {kind: [item[0] for item in pool] for kind, pool in assets.items()},
              'elapsed_seconds': time.perf_counter() - start, 'conditions': results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2)
    print(f'Passed: {len(sample)} clips across six conditions; {report["elapsed_seconds"]:.2f} s')


def read_asset_examples(root):
    import csv
    with Path('manifests/augmentation_assets.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    pools = {}
    for kind in ('rir', 'noise'):
        row = next(r for r in rows if r['kind'] == kind)
        path = root / row['path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f'Asset hash mismatch: {row["path"]}')
        if kind == 'noise' and row['review'] != 'speech-free (listener review)':
            raise ValueError('Noise review missing')
        audio, rate = sf.read(path, dtype='float32')
        if rate != 16000 or audio.ndim != 1 or not np.isfinite(audio).all():
            raise ValueError('Unexpected asset format')
        pools[kind] = [(row['path'], audio)]
    return pools


if __name__ == '__main__':
    main()
