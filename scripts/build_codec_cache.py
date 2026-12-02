"""Build resumable codec-only variants from the frozen training manifest."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf

from acoustic_deepfake_robustness.codec_cache import cache_variant, ffmpeg_build
from acoustic_deepfake_robustness.config import OPUS
from acoustic_deepfake_robustness.data import prepare_audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--manifest', type=Path, default=Path('manifests/train.csv'))
    parser.add_argument('--cache-dir', type=Path, default=Path('data/codec_cache'))
    args = parser.parse_args()
    with args.manifest.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(row['source_split'] != 'train' for row in rows):
        raise ValueError('Expected a nonempty training-only manifest')
    build = ffmpeg_build()
    made = reused = 0
    for index, row in enumerate(rows, 1):
        path = args.data_root / row['path']
        audio, rate = sf.read(path, dtype='float32', always_2d=True)
        digest = hashlib.sha256(f'{rate}:{audio.shape[1]}:{len(audio)}:'.encode())
        digest.update(audio.astype('<f4', copy=False).tobytes())
        if digest.hexdigest() != row['audio_sha256']:
            raise ValueError(f'Source does not match manifest: {row["path"]}')
        x = prepare_audio(path).waveform
        for bitrate in OPUS['bitrates_kbps']:
            _, created = cache_variant(args.cache_dir, x, row['path'], bitrate, build)
            made += int(created)
            reused += int(not created)
        if index % 100 == 0 or index == len(rows):
            print(f'{index}/{len(rows)} clips: {made} created, {reused} verified existing', flush=True)


if __name__ == '__main__':
    main()
