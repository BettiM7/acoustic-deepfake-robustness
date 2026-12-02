import csv
import hashlib

import numpy as np
import pytest
import soundfile as sf

from acoustic_deepfake_robustness.codec_cache import cache_variant, ffmpeg_build
from acoustic_deepfake_robustness.data import prepare_audio
from scripts.verify_codec_cache import verify


def test_verify_checks_coverage_and_source(tmp_path):
    root = tmp_path / 'data'; root.mkdir()
    sf.write(root / 'fixture.wav', np.random.default_rng(0).normal(0, .1, 32000), 16000)
    samples, rate = sf.read(root / 'fixture.wav', dtype='float32', always_2d=True)
    digest = hashlib.sha256(f'{rate}:{samples.shape[1]}:{len(samples)}:'.encode())
    digest.update(samples.astype('<f4', copy=False).tobytes())
    manifest = tmp_path / 'train.csv'
    with manifest.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, ['path', 'source_split', 'audio_sha256'])
        writer.writeheader(); writer.writerow({'path': 'fixture.wav', 'source_split': 'train', 'audio_sha256': digest.hexdigest()})
    cache = tmp_path / 'cache'
    x = prepare_audio(root / 'fixture.wav').waveform
    build = ffmpeg_build()
    for bitrate in (12, 24, 48):
        cache_variant(cache, x, 'fixture.wav', bitrate, build)
    assert verify(manifest, root, cache)['verified_entries'] == 3
    extra = cache / 'unexpected.npz'; extra.touch()
    with pytest.raises(ValueError, match='extra'):
        verify(manifest, root, cache)
    extra.unlink()
    next(cache.rglob('*.npz')).unlink()
    with pytest.raises(FileNotFoundError):
        verify(manifest, root, cache)
    sf.write(root / 'fixture.wav', np.zeros(32000), 16000)
    with pytest.raises(ValueError, match='Source does not match'):
        verify(manifest, root, cache)
