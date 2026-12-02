"""Content-addressed decoded Opus variants for the codec-only condition."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .augmentations import opus_roundtrip, peak_ceiling
from .config import AUDIO, OPUS

TRANSFORM = 'opus-ogg-f32-v1'
SETTINGS = (f"mono {AUDIO['sample_rate_hz']}Hz; ogg/libopus; vbr {OPUS['vbr']}; "
            f"application {OPUS['application']}; frame {OPUS['frame_duration_ms']}ms; "
            f"compression {OPUS['compression_level']}; decode f32le; ceiling {AUDIO['peak_ceiling']}")


def ffmpeg_build() -> str:
    return subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True, check=True).stdout.strip()


def cache_key(waveform: np.ndarray, source_id: str, bitrate: int, build: str) -> str:
    x = np.asarray(waveform, dtype='<f4')
    if x.shape != (AUDIO['samples'],) or not np.isfinite(x).all():
        raise ValueError('Expected finite mono audio of the configured length')
    if bitrate not in OPUS['bitrates_kbps']:
        raise ValueError('Unsupported bitrate')
    metadata = json.dumps({'transform': TRANSFORM, 'settings': SETTINGS,
                           'bitrate_kbps': bitrate, 'variant': 0,
                           'source_id': source_id, 'ffmpeg_build': build},
                          sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(metadata + b'\0' + x.tobytes()).hexdigest()


def load_variant(cache_dir: Path, waveform: np.ndarray, source_id: str,
                 bitrate: int, build: str) -> np.ndarray:
    """Load a verified entry without encoding; missing or corrupt entries fail."""
    key = cache_key(waveform, source_id, bitrate, build)
    path = cache_dir / key[:2] / f'{key}.npz'
    with np.load(path, allow_pickle=False) as stored:
        y = stored['audio']
        digest = str(stored['sha256'].item())
    if (y.shape != (AUDIO['samples'],) or y.dtype != np.dtype('float32') or
            not np.isfinite(y).all() or np.max(np.abs(y)) > AUDIO['peak_ceiling'] + 1e-6 or
            hashlib.sha256(y.astype('<f4', copy=False).tobytes()).hexdigest() != digest):
        raise ValueError(f'Corrupt codec cache entry: {path}')
    return y


def codec_loader(cache_dir: Path, source_id: str, build: str):
    """Bind the verified codec-only cache to one training clip identity."""
    def load(waveform: np.ndarray, rate: int, bitrate: int) -> np.ndarray:
        if rate != AUDIO['sample_rate_hz']:
            raise ValueError('Cached codec variants require the configured sample rate')
        return load_variant(cache_dir, waveform, source_id, bitrate, build)
    return load


def cache_variant(cache_dir: Path, waveform: np.ndarray, source_id: str,
                  bitrate: int, build: str) -> tuple[np.ndarray, bool]:
    """Return the cached output and whether it was created, failing on corruption."""
    key = cache_key(waveform, source_id, bitrate, build)
    path = cache_dir / key[:2] / f'{key}.npz'
    if path.exists():
        return load_variant(cache_dir, waveform, source_id, bitrate, build), False
    # Match the codec-only chain's attenuation before and after the round trip.
    x, _ = peak_ceiling(waveform)
    y, _ = peak_ceiling(opus_roundtrip(x, AUDIO['sample_rate_hz'], bitrate))
    y = np.asarray(y, dtype='<f4')
    digest = hashlib.sha256(y.tobytes()).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.codec-', suffix='.npz', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.savez(stream, audio=y, sha256=digest)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    return y, True
