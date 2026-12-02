"""Read-only verification of cache coverage and integrity against a manifest."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from acoustic_deepfake_robustness.codec_cache import cache_key, ffmpeg_build, load_variant
from acoustic_deepfake_robustness.config import OPUS
from acoustic_deepfake_robustness.data import prepare_audio


def verify(manifest: Path, data_root: Path, cache_dir: Path) -> dict:
    with manifest.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(row['source_split'] != 'train' for row in rows):
        raise ValueError('Expected a nonempty training-only manifest')
    if len({row['path'] for row in rows}) != len(rows):
        raise ValueError('Duplicate source path in manifest')
    build = ffmpeg_build()
    expected = set()
    for index, row in enumerate(rows, 1):
        path = data_root / row['path']
        samples, rate = sf.read(path, dtype='float32', always_2d=True)
        digest = hashlib.sha256(f'{rate}:{samples.shape[1]}:{len(samples)}:'.encode())
        digest.update(samples.astype('<f4', copy=False).tobytes())
        if digest.hexdigest() != row['audio_sha256']:
            raise ValueError(f'Source does not match manifest: {row["path"]}')
        waveform = prepare_audio(path).waveform
        for bitrate in OPUS['bitrates_kbps']:
            key = cache_key(waveform, row['path'], bitrate, build)
            expected.add(Path(key[:2]) / f'{key}.npz')
            load_variant(cache_dir, waveform, row['path'], bitrate, build)
        if index % 250 == 0 or index == len(rows):
            print(f'{index}/{len(rows)} training clips verified', flush=True)
    actual = {path.relative_to(cache_dir) for path in cache_dir.rglob('*.npz')}
    if actual != expected:
        raise ValueError(f'Unexpected cache membership: {len(expected - actual)} missing, {len(actual - expected)} extra')
    return {'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
            'training_clips': len(rows), 'verified_entries': len(expected),
            'bitrates_kbps': OPUS['bitrates_kbps'], 'ffmpeg_version': build.splitlines()[0],
            'scope': 'Checks source hashes, expected keys, cached sample digests, shapes and peaks; does not rerun Opus.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--manifest', type=Path, default=Path('manifests/train.csv'))
    parser.add_argument('--cache-dir', type=Path, default=Path('data/codec_cache'))
    parser.add_argument('--report', type=Path, default=Path('reports/dsp/codec_cache_verification.json'))
    args = parser.parse_args()
    result = verify(args.manifest, args.data_root, args.cache_dir)
    args.report.write_text(json.dumps(result, indent=2) + '\n')
    print(f'Wrote {args.report}')


if __name__ == '__main__':
    main()
