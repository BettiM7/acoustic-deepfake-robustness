import numpy as np
import pytest

from acoustic_deepfake_robustness.augmentations import augment, opus_roundtrip, parameter_rng, peak_ceiling
from acoustic_deepfake_robustness.codec_cache import cache_key, cache_variant, codec_loader, ffmpeg_build, load_variant


def test_cache_roundtrip_reuse_and_keys(tmp_path, monkeypatch):
    x = np.random.default_rng(4).normal(0, .1, 32000).astype('float32')
    build = ffmpeg_build()
    expected, _ = peak_ceiling(opus_roundtrip(peak_ceiling(x)[0], 16000, 24))
    actual, created = cache_variant(tmp_path, x, 'train/example.wav', 24, build)
    assert created and np.array_equal(actual, expected.astype('float32'))
    def fail(*args, **kwargs):
        raise AssertionError('Cache hit must not run FFmpeg')
    monkeypatch.setattr('acoustic_deepfake_robustness.codec_cache.opus_roundtrip', fail)
    reused, created = cache_variant(tmp_path, x, 'train/example.wav', 24, build)
    assert not created and np.array_equal(actual, reused)
    assert np.array_equal(actual, load_variant(tmp_path, x, 'train/example.wav', 24, build))
    with pytest.raises(FileNotFoundError):
        load_variant(tmp_path, x, 'train/missing.wav', 24, build)
    key = cache_key(x, 'train/example.wav', 24, build)
    assert key != cache_key(x, 'train/example.wav', 12, build)
    assert key != cache_key(x, 'train/other.wav', 24, build)
    assert key != cache_key(x, 'train/example.wav', 24, build + ' changed')
    changed = x.copy(); changed[0] += .01
    assert key != cache_key(changed, 'train/example.wav', 24, build)


def test_corrupt_cache_is_an_error(tmp_path):
    x = np.zeros(32000, dtype='float32')
    build = ffmpeg_build()
    cache_variant(tmp_path, x, 'fixture', 12, build)
    entry = next(tmp_path.rglob('*.npz'))
    np.savez(entry, audio=np.ones(32000, dtype='float32'), sha256='wrong')
    with pytest.raises(ValueError, match='Corrupt'):
        cache_variant(tmp_path, x, 'fixture', 12, build)


def test_codec_only_augmentation_uses_cache_and_full_rejects_it(tmp_path, monkeypatch):
    x = np.random.default_rng(3).normal(0, .1, 32000).astype('float32')
    x[0] = 1.1  # The cache identity is the original input, before peak attenuation.
    build = ffmpeg_build()
    for bitrate in (12, 24, 48):
        cache_variant(tmp_path, x, 'fixture', bitrate, build)
    online, online_meta = augment(x, 16000, len(x), 'codec', True, parameter_rng(7, 1))
    loader = codec_loader(tmp_path, 'fixture', build)
    def fail(*args, **kwargs):
        raise AssertionError('Cached path must not invoke FFmpeg')
    monkeypatch.setattr('acoustic_deepfake_robustness.augmentations.opus_roundtrip', fail)
    cached, meta = augment(x, 16000, len(x), 'codec', True, parameter_rng(7, 1), codec_loader=loader)
    assert meta['codec_backend'] == 'cache' and online_meta['codec_backend'] == 'online'
    assert meta['bitrate_kbps'] == online_meta['bitrate_kbps']
    assert np.allclose(cached, online, atol=1e-7, rtol=0)
    with pytest.raises(ValueError, match='codec-only'):
        augment(x, 16000, len(x), 'full', True, parameter_rng(7, 1), codec_loader=loader)
    untouched, meta = augment(x, 16000, len(x), 'codec', False, parameter_rng(7, 1), codec_loader=loader)
    assert np.array_equal(untouched, x) and not meta['applied']
