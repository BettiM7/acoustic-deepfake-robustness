"""Audio preparation shared by the audit and future training code."""
from dataclasses import dataclass
import hashlib
from math import gcd

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from .config import AUDIO

RATE = int(AUDIO['sample_rate_hz'])
LENGTH = int(AUDIO['samples'])


@dataclass
class PreparedAudio:
    waveform: np.ndarray
    valid_samples: int
    padded_samples: int
    attenuated: bool
    gain: float = 1.0  # peak-ceiling scale applied; waveform / gain recovers the pre-ceiling signal


def prepare_audio(path, rate: int = RATE, length: int = LENGTH, *, expected_sha256=None) -> PreparedAudio:
    """Average channels, resample, crop, then right-pad by repeating the clip.

    Repetition was chosen before training because replay clips often need padding;
    the valid length still identifies original (non-padding) samples.
    """
    audio, source_rate = sf.read(path, dtype='float32', always_2d=True)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError(f'Empty or non-finite audio: {path}')
    if expected_sha256 is not None:
        digest = hashlib.sha256(f'{source_rate}:{audio.shape[1]}:{len(audio)}:'.encode())
        digest.update(audio.astype('<f4', copy=False).tobytes())
        if digest.hexdigest() != expected_sha256:
            raise ValueError(f'Decoded audio does not match the manifest: {path}')
    x = audio.mean(axis=1)
    if source_rate != rate:
        divisor = gcd(source_rate, rate)
        x = resample_poly(x, rate // divisor, source_rate // divisor)
    x = x[:length]
    valid = len(x)
    if valid < length:
        x = np.pad(x, (0, length - valid), mode='wrap')
    peak = float(np.max(np.abs(x)))
    ceiling = float(AUDIO['peak_ceiling'])
    attenuated = peak > ceiling
    gain = ceiling / peak if attenuated else 1.0
    x = x * gain
    return PreparedAudio(np.asarray(x, dtype=np.float32), valid, length - valid, attenuated, float(gain))
