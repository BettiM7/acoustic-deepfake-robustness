"""Log two training-clip examples using the reviewed asset manifest."""
from __future__ import annotations

import csv
import argparse
import json
from pathlib import Path

import numpy as np
from acoustic_deepfake_robustness.augmentations import augment, parameter_rng
from acoustic_deepfake_robustness.assets import load_asset_pools
from acoustic_deepfake_robustness.config import AUDIO
from acoustic_deepfake_robustness.data import prepare_audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    root = parser.parse_args().data_root
    with Path('manifests/train.csv').open(newline='') as stream:
        train = list(csv.DictReader(stream))
    rirs, noises = load_asset_pools(Path('manifests/augmentation_assets.csv'), root)
    rir_id, rir = rirs[0]
    noise_id, noise = noises[0]
    examples = []
    for label in ('0', '1'):
        source = next(row for row in train if row['label'] == label)
        prepared = prepare_audio(root / source['path'])
        for condition in ('baseline', 'room', 'noise', 'device', 'codec', 'full'):
            y, meta = augment(prepared.waveform, AUDIO['sample_rate_hz'], prepared.valid_samples,
                              condition, True, parameter_rng(42, 0), rir=rir, noise=noise)
            examples.append({'source': source['path'], 'label': int(label),
                             'valid_samples': prepared.valid_samples, 'rir': rir_id,
                             'noise': noise_id, 'noise_review': 'speech-free (listener review)',
                             'parameters': meta, 'samples': len(y), 'finite': bool(np.isfinite(y).all()),
                             'output_peak': float(np.max(np.abs(y)))})
    Path('reports/dsp/real_clip_examples.json').write_text(json.dumps(examples, indent=2) + '\n')


if __name__ == '__main__':
    main()
