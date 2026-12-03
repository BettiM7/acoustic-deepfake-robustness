"""Causal waveform augmentation primitives; fake/real labels are never inputs.

The caller supplies independent gate and parameter RNGs. Codec-only caching and
asset selection are separate responsibilities.
"""
from __future__ import annotations

import subprocess

import numpy as np
from scipy import signal

from .config import AUDIO, AUGMENTATION, OPUS


# Stages each condition applies, always in the physical order
# speaker -> room -> noise -> microphone -> codec ('device' = speaker and microphone).
# The conditions after 'full' are post-hoc exploratory controls: synthetic_room and
# noise_lowpass differ from room and noise only in the asset pools the caller passes.
STAGES = {
    'baseline': frozenset(),
    'room': frozenset({'room'}),
    'noise': frozenset({'noise'}),
    'device': frozenset({'device'}),
    'codec': frozenset({'codec'}),
    'full': frozenset({'device', 'room', 'noise', 'codec'}),
    'synthetic_room': frozenset({'room'}),
    'noise_lowpass': frozenset({'noise'}),
    'full_without_noise': frozenset({'device', 'room', 'codec'}),
    # Follow-up controls (post hoc): which stage removes room's benefit, and two
    # unaugmented baselines that differ only in their input front end (see exploratory.py).
    'room_device': frozenset({'device', 'room'}),
    'room_codec': frozenset({'room', 'codec'}),
    'baseline_fmax7k': frozenset(),
    'baseline_level_norm': frozenset(),
}
MAIN_CONDITIONS = ('baseline', 'room', 'noise', 'device', 'codec', 'full')
EXPLORATORY_CONDITIONS = ('synthetic_room', 'full_without_noise', 'noise_lowpass',
                          'room_device', 'room_codec', 'baseline_fmax7k', 'baseline_level_norm')
FOLLOWUP_CONDITIONS = EXPLORATORY_CONDITIONS[3:]


def _wave(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected a nonempty finite mono waveform')
    return x


def gate_rng(seed: int, epoch: int):
    return np.random.default_rng(np.random.SeedSequence([seed, epoch, 0x47415445]))


def epoch_gates(seed: int, epoch: int, count: int):
    """One label-independent gate per sample in the shared epoch order.

    The training caller must use the same clip order across conditions. Baseline
    ignores these decisions; the full chain consumes one decision for all stages.
    """
    if count < 0:
        raise ValueError('Expected a non-negative sample count')
    return gate_rng(seed, epoch).random(count) < AUGMENTATION['gate_probability']


def parameter_rng(seed: int, epoch: int):
    return np.random.default_rng(np.random.SeedSequence([seed, epoch, 0x50415241]))


def prepare_rir(rir):
    rir = _wave(rir)
    peak = np.max(np.abs(rir))
    if peak <= 1e-12:
        raise ValueError('Silent RIR')
    start = np.flatnonzero(np.abs(rir) >= AUGMENTATION['rir_onset_peak_fraction'] * peak)[0]
    rir = rir[start:]
    return rir / np.linalg.norm(rir)


def room(x, rir):
    x = _wave(x)
    # Crop the causal convolution at the original endpoint, not around its centre.
    return signal.fftconvolve(x, prepare_rir(rir), mode='full')[:len(x)]


def noise_mix(x, noise, snr_db: float, valid_samples: int, rng):
    x, noise = _wave(x), _wave(noise)
    if not 0 < valid_samples <= len(x) or not np.isfinite(snr_db):
        raise ValueError('Invalid valid length or SNR')
    ps = np.mean(x[:valid_samples] ** 2)
    if ps <= 1e-12:
        raise ValueError('Near-silent signal at mix point')
    # Some recordings contain stretches of near-digital silence (~-96 dBFS in PCM16).
    # Scaling such a crop up to the target SNR would add amplified quantization noise
    # rather than the recorded environment, so the offset is re-drawn and the count logged.
    floor = 10 ** (AUGMENTATION['noise_min_power_dbfs'] / 10)
    for redraws in range(AUGMENTATION['noise_max_redraws'] + 1):
        if len(noise) >= len(x):
            # A long recording can always supply a contiguous crop without a seam.
            start = int(rng.integers(len(noise) - len(x) + 1))
            n = noise[start:start + len(x)]
        else:
            # Repetition is necessary for short recordings; retain the random offset.
            start = int(rng.integers(len(noise)))
            n = noise[(start + np.arange(len(x))) % len(noise)]
        pn = np.mean(n[:valid_samples] ** 2)
        if pn >= floor:
            break
    else:
        raise ValueError(f'No noise crop above {AUGMENTATION["noise_min_power_dbfs"]} dBFS '
                         f'after {AUGMENTATION["noise_max_redraws"]} redraws')
    scale = np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    return x + scale * n, {'noise_offset': start, 'noise_scale': float(scale), 'snr_db': float(snr_db),
                           'noise_redraws': redraws}


def device_filter(x, rate: int, highpass: float, lowpass: float):
    x = _wave(x)
    if not 0 < highpass < lowpass < rate / 2:
        raise ValueError('Invalid device filter cutoffs')
    hp = signal.butter(2, highpass, 'highpass', fs=rate, output='sos')
    lp = signal.butter(2, lowpass, 'lowpass', fs=rate, output='sos')
    return signal.sosfilt(lp, signal.sosfilt(hp, x))


def peak_ceiling(x, ceiling=None):
    x = _wave(x)
    if ceiling is None:
        ceiling = AUDIO['peak_ceiling']
    if not 0 < ceiling <= 1:
        raise ValueError('Invalid peak ceiling')
    peak = np.max(np.abs(x))
    gain = min(1., ceiling / peak) if peak else 1.
    return x * gain, float(gain)


def opus_roundtrip(x, rate: int, bitrate: int):
    x = _wave(x)
    if rate != AUDIO['sample_rate_hz'] or bitrate not in OPUS['bitrates_kbps']:
        raise ValueError('Sample rate or bitrate does not match the experiment configuration')
    encode = ['ffmpeg', '-v', 'error', '-f', 'f32le', '-ar', str(rate), '-ac', '1', '-i', 'pipe:0', '-c:a', 'libopus', '-b:a', f'{bitrate}k', '-vbr', str(OPUS['vbr']), '-application', OPUS['application'], '-frame_duration', str(OPUS['frame_duration_ms']), '-compression_level', str(OPUS['compression_level']), '-f', 'ogg', 'pipe:1']
    decode = ['ffmpeg', '-v', 'error', '-i', 'pipe:0', '-f', 'f32le', '-ar', str(AUDIO['sample_rate_hz']), '-ac', '1', 'pipe:1']
    try:
        encoded = subprocess.run(encode, input=x.astype('<f4').tobytes(), capture_output=True, check=True).stdout
        decoded = subprocess.run(decode, input=encoded, capture_output=True, check=True).stdout
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f'Opus round trip failed: {exc.stderr.decode(errors="replace")}') from exc
    y = np.frombuffer(decoded, dtype='<f4').astype(np.float64)
    if len(y) != len(x) or not np.isfinite(y).all():
        raise ValueError('Opus output has incorrect length or non-finite samples')
    return y


def augment(x, rate: int, valid_samples: int, condition: str, apply: bool, rng, *, rir=None, noise=None, codec_loader=None):
    """Apply one shared gate and return waveform plus reproducibility metadata.

    A codec-only loader receives the original prepared waveform, sample rate and
    sampled bitrate. The full chain always encodes its freshly transformed audio.
    """
    x = _wave(x)
    if condition not in STAGES:
        raise ValueError('Unknown condition')
    stages = STAGES[condition]
    if codec_loader is not None and condition != 'codec':
        raise ValueError('Cached codec loading is supported only for codec-only augmentation')
    # A condition without stages (any baseline) is never augmented, even on an open gate.
    info = {'condition': condition, 'applied': bool(apply and stages)}
    if not info['applied']:
        return x.copy(), info
    y = x.copy()
    if 'device' in stages:
        hp = rng.uniform(*AUGMENTATION['speaker_highpass_hz'])
        lp = rng.uniform(*AUGMENTATION['speaker_lowpass_hz'])
        y = device_filter(y, rate, hp, lp)
        info.update(speaker_hp_hz=float(hp), speaker_lp_hz=float(lp))
    if 'room' in stages:
        if rir is None:
            raise ValueError('RIR required')
        y = room(y, rir)
    if 'noise' in stages:
        if noise is None:
            raise ValueError('Noise required')
        y, details = noise_mix(y, noise, rng.uniform(*AUGMENTATION['noise_snr_db']), valid_samples, rng)
        info.update(details)
    if 'device' in stages:
        hp = rng.uniform(*AUGMENTATION['microphone_highpass_hz'])
        lp = rng.uniform(*AUGMENTATION['microphone_lowpass_hz'])
        y = device_filter(y, rate, hp, lp)
        info.update(mic_hp_hz=float(hp), mic_lp_hz=float(lp))
    # Prevent encoder input clipping; retain the common attenuation in the log.
    y, gain = peak_ceiling(y)
    info['pre_codec_gain'] = gain
    if 'codec' in stages:
        bitrate = int(rng.choice(OPUS['bitrates_kbps']))
        if codec_loader is None:
            y = opus_roundtrip(y, rate, bitrate)
            info['codec_backend'] = 'online'
        else:
            y = _wave(codec_loader(x, rate, bitrate))
            if len(y) != len(x):
                raise ValueError('Cached codec output has incorrect length')
            info['codec_backend'] = 'cache'
        info['bitrate_kbps'] = bitrate
    y, gain = peak_ceiling(y)
    info['output_gain'] = gain
    return y, info


def augment_from_pools(x, rate: int, valid_samples: int, condition: str, apply: bool, rng,
                       *, rirs=(), noises=(), codec_loader=None):
    """Select named assets from preloaded (ID, waveform) pools and log their IDs."""
    rir = noise = None
    selected = {}
    if condition not in STAGES:
        raise ValueError('Unknown condition')
    if apply and 'room' in STAGES[condition]:
        if not rirs:
            raise ValueError('RIR pool is empty')
        rir_id, rir = rirs[int(rng.integers(len(rirs)))]
        selected['rir_id'] = str(rir_id)
    if apply and 'noise' in STAGES[condition]:
        if not noises:
            raise ValueError('Noise pool is empty')
        noise_id, noise = noises[int(rng.integers(len(noises)))]
        selected['noise_id'] = str(noise_id)
    y, info = augment(x, rate, valid_samples, condition, apply, rng,
                      rir=rir, noise=noise, codec_loader=codec_loader)
    info.update(selected)
    return y, info
