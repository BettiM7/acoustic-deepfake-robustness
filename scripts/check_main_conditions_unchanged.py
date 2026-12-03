"""Check that the current code reproduces the main runs' logged augmentation draws.

Replays the first N clips of each epoch checked (default: epoch 1) for every augmented
main condition and seed with the current `train.epoch_examples`, and compares every
logged field (gate, applied, asset IDs, SNR, offsets, filter cutoffs, bitrate, gains)
with the main run's augmentation log. Run after changing the augmentation code; the
main runs were trained at the main freeze tag. Reads training audio and assets only.
Writes reports/exploratory/main_condition_check.json.
"""
import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np

from acoustic_deepfake_robustness.assets import load_asset_pools
from acoustic_deepfake_robustness.codec_cache import ffmpeg_build
from acoustic_deepfake_robustness.config import CONFIG
from acoustic_deepfake_robustness.train import epoch_examples, read_manifest

CONDITIONS = ('room', 'noise', 'device', 'codec', 'full')


def same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return bool(np.isclose(a, b, rtol=0, atol=1e-12))
    return a == b


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--cache', type=Path, default=Path('data/codec_cache'))
    parser.add_argument('--clips', type=int, default=40)
    parser.add_argument('--epochs', type=int, nargs='+', default=[1])
    parser.add_argument('--output', type=Path, default=Path('reports/exploratory/main_condition_check.json'))
    args = parser.parse_args()
    rows = read_manifest(Path('manifests/train.csv'))
    rirs, noises = load_asset_pools(Path('manifests/augmentation_assets.csv'), args.data_root)
    build = ffmpeg_build()
    results, all_ok = {}, True
    for seed in CONFIG['training']['seeds']:
        for condition in CONDITIONS:
            run = args.runs / f'{condition}_seed{seed}'
            for epoch in args.epochs:
                logged = [json.loads(line) for line in
                          islice((run / f'augmentation_epoch_{epoch:02d}.jsonl').open(), args.clips)]
                fresh = list(islice(epoch_examples(rows, args.data_root, condition, seed, epoch - 1, rirs, noises,
                                                   args.cache if condition == 'codec' else None,
                                                   build if condition == 'codec' else None), args.clips))
                mismatches = []
                for i, (log, (row, _, gate, info)) in enumerate(zip(logged, fresh)):
                    now = {'path': row['path'], 'label': int(row['label']), 'gate': gate, **info}
                    if set(now) != set(log) or not all(same(now[k], log[k]) for k in log):
                        mismatches.append(i)
                ok = len(logged) == len(fresh) == args.clips and not mismatches
                all_ok &= ok
                results[f'{run.name}/epoch{epoch}'] = {'clips': len(logged), 'augmented': sum(r['applied'] for r in logged),
                                                       'mismatched_positions': mismatches, 'passed': ok}
                print(f"{run.name} epoch {epoch}: {'PASS' if ok else 'FAIL'}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'scope': f'first {args.clips} clips of epochs {args.epochs}; logged fields only '
                                                '(waveforms were not saved during training)',
                                       'all_passed': all_ok, 'runs': results}, indent=2) + '\n')
    print(f'All passed: {all_ok} -> {args.output}')
    raise SystemExit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
