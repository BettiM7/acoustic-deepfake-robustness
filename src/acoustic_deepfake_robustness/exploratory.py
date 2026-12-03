"""Post-hoc exploratory controls: synthetic RIRs, low-pass filtering and test-input variants.

Everything here was added after the main held-out scoring (see
reports/exploratory_analysis_plan.md). Main-study conditions do not use this module.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import yaml
from scipy import signal

from .augmentations import prepare_rir
from .config import AUDIO

EXPLORATORY_CONFIG_PATH = Path(__file__).resolve().parents[2] / 'configs' / 'exploratory.yaml'
with EXPLORATORY_CONFIG_PATH.open() as stream:
    EXPLORATORY = yaml.safe_load(stream)

RATE = int(AUDIO['sample_rate_hz'])


# --- Room measures and synthetic RIRs -------------------------------------------------

def energy_decay_db(rir):
    """Schroeder backward-integrated energy decay curve, 0 dB at the start."""
    energy = np.cumsum(np.asarray(rir, dtype=np.float64)[::-1] ** 2)[::-1]
    return 10 * np.log10(energy / energy[0] + 1e-300)


def t60_from_t30(rir, rate: int = RATE, fit_db=None):
    """Decay time to -60 dB, extrapolated from a line fitted over fit_db (default -5 to -35 dB)."""
    high, low = sorted(fit_db or EXPLORATORY['synthetic_room']['t30_fit_db'], reverse=True)
    edc = energy_decay_db(rir)
    inside = np.flatnonzero((edc <= high) & (edc >= low))
    if edc.min() > low or len(inside) < 10:
        raise ValueError('Energy decay does not cover the fitting range')
    slope, _ = np.polyfit(inside / rate, edc[inside], 1)
    if slope >= 0:
        raise ValueError('Energy decay is not decreasing')
    return float(-60 / slope)


def direct_to_reverberant_db(rir, rate: int = RATE, window_ms=None):
    """Energy up to window_ms after the peak, over the energy after it."""
    rir = np.asarray(rir, dtype=np.float64)
    window = int(round((window_ms or EXPLORATORY['synthetic_room']['direct_window_ms']) * rate / 1000))
    end = int(np.argmax(np.abs(rir))) + window + 1
    direct, reverberant = np.sum(rir[:end] ** 2), np.sum(rir[end:] ** 2)
    if reverberant <= 0:
        raise ValueError('RIR has no reverberant energy')
    return float(10 * np.log10(direct / reverberant))


def synthetic_rir(length: int, t60_s: float, drr_db: float, rng, rate: int = RATE, window_ms=None):
    """Unit direct impulse at sample 0 plus white Gaussian noise under an exponential envelope.

    Matches a measured RIR in length, broadband decay time and DRR only: there is no
    frequency-dependent decay, no early-reflection structure and no measurement-chain
    coloration. That difference is what the control is meant to test.
    """
    if length < 2 or not t60_s > 0 or not np.isfinite(drr_db):
        raise ValueError('Invalid synthetic RIR target')
    window = int(round((window_ms or EXPLORATORY['synthetic_room']['direct_window_ms']) * rate / 1000))
    n = np.arange(length)
    # Amplitude falls 60 dB (energy 60 dB) over t60_s.
    tail = rng.standard_normal(length) * 10 ** (-3 * n / (t60_s * rate))
    tail[0] = 0.
    # The impulse is the peak if the tail stays below 1, so the direct window is [0, window].
    a, b = np.sum(tail[:window + 1] ** 2), np.sum(tail[window + 1:] ** 2)
    target = 10 ** (drr_db / 10)
    denominator = target * b - a
    if denominator <= 0:
        raise ValueError('Target DRR is too low for this envelope')
    gain = np.sqrt(1 / denominator)
    h = gain * tail
    h[0] = 1.
    if np.max(np.abs(h[1:])) >= 1:
        raise ValueError('Synthetic tail exceeds the direct impulse; DRR target too low')
    return h


def rir_measures(rir, rate: int = RATE):
    """Length, T60 (from T30) and DRR of an RIR after the training-time trim and normalization."""
    prepared = prepare_rir(rir)
    return {'length': len(prepared), 't60_s': t60_from_t30(prepared, rate),
            'drr_db': direct_to_reverberant_db(prepared, rate)}


def synthetic_rir_pool(rirs, seed=None):
    """One synthetic RIR per measured (ID, waveform), same order, IDs prefixed 'synthetic/'.

    Measures come from the training-side measured RIRs only, never from test data.
    """
    seed = EXPLORATORY['synthetic_room']['generator_seed'] if seed is None else seed
    pool, table = [], []
    for index, (rir_id, rir) in enumerate(rirs):
        target = rir_measures(rir)
        rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
        h = synthetic_rir(target['length'], target['t60_s'], target['drr_db'], rng)
        made = rir_measures(h)
        pool.append((f'synthetic/{rir_id}', h.astype(np.float32)))
        table.append({'rir_id': f'synthetic/{rir_id}', 'measured_rir_id': rir_id, 'index': index,
                      'measured_length': target['length'], 'measured_t60_s': target['t60_s'],
                      'measured_drr_db': target['drr_db'], 'synthetic_length': made['length'],
                      'synthetic_t60_s': made['t60_s'], 'synthetic_drr_db': made['drr_db'],
                      'synthetic_sha256': hashlib.sha256(h.astype('<f4').tobytes()).hexdigest()})
    return pool, table


# --- Low-pass filtering ---------------------------------------------------------------

def lowpass_sos(rate: int = RATE):
    settings = EXPLORATORY['lowpass']
    if settings['type'] != 'elliptic' or not 0 < settings['cutoff_hz'] < rate / 2:
        raise ValueError('Unsupported low-pass configuration')
    return signal.ellip(settings['order'], settings['passband_ripple_db'], settings['stopband_attenuation_db'],
                        settings['cutoff_hz'], btype='lowpass', fs=rate, output='sos')


def lowpass(x, rate: int = RATE):
    """Causal low-pass (sosfilt, zero initial state); output length equals input length."""
    return signal.sosfilt(lowpass_sos(rate), np.asarray(x, dtype=np.float64))


def lowpass_noise_pool(noises, rate: int = RATE):
    """Filter each whole recording once, before cropping and SNR scaling, so the SNR and the
    power floor in noise_mix are measured on the noise that is actually added."""
    return [(f'lowpass/{noise_id}', lowpass(noise, rate).astype(np.float32)) for noise_id, noise in noises]


def pool_digest(pool):
    digest = hashlib.sha256()
    for name, wave in pool:
        digest.update(name.encode())
        digest.update(np.asarray(wave, dtype='<f4').tobytes())
    return digest.hexdigest()


# --- Test-input variants for rescoring fixed models -----------------------------------

def peak_limit(x, ceiling=None):
    ceiling = AUDIO['peak_ceiling'] if ceiling is None else ceiling
    peak = float(np.max(np.abs(x)))
    return x * (ceiling / peak) if peak > ceiling else x


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


def input_variant(x, valid_samples: int, variant: str, *, target_rms=None, rate: int = RATE):
    """Apply one test-input variant to a prepared (padded, peak-limited) waveform.

    - none: unchanged (reproduction check against the saved held-out scores);
    - level: scale so the non-padded RMS equals target_rms, then the peak ceiling;
    - zero_padding: repeat-padded samples set to zero (training clips were never padded);
    - lowpass_7k: causal elliptic low-pass at the configured cutoff.
    """
    x = np.asarray(x, dtype=np.float64)
    if not 0 < valid_samples <= len(x):
        raise ValueError('Invalid valid length')
    if variant == 'none':
        y = x.copy()
    elif variant == 'level':
        current = rms(x[:valid_samples])
        if target_rms is None or current <= 1e-12:
            raise ValueError('Level variant needs a target and a non-silent clip')
        y = peak_limit(x * (target_rms / current))
    elif variant == 'zero_padding':
        y = x.copy()
        y[valid_samples:] = 0.
    elif variant == 'lowpass_7k':
        y = lowpass(x, rate)
    else:
        raise ValueError(f'Unknown input variant: {variant}')
    return y.astype(np.float32)


# --- Input front ends of the follow-up baselines -------------------------------------

def front_end(condition: str):
    """Input front end of a condition: None for every condition except the two follow-up
    baselines. Stored in the normalization artifact and the checkpoint, so training,
    validation and held-out scoring all use the same front end."""
    settings = EXPLORATORY.get('followup', {})
    if condition == 'baseline_fmax7k':
        return {'max_hz': float(settings['fmax7k_max_hz'])}
    if condition == 'baseline_level_norm':
        return {'level_rms': float(settings['level_norm_target_rms'])}
    return None


def apply_front_end(x, valid_samples: int, front):
    """Per-clip level normalization when the front end asks for it; otherwise unchanged."""
    if not front or 'level_rms' not in front:
        return x
    return input_variant(x, valid_samples, 'level', target_rms=front['level_rms'])


# --- Rough noise-floor estimate -------------------------------------------------------

def frame_energy_ratio_db(x, valid_samples: int, rate: int = RATE):
    """Ratio (dB) of high to low percentile 25 ms frame energy over the non-padded part.

    FoR clips are silence-trimmed, so the low percentile is often still speech: this is a
    rough lower bound on SNR, not a measurement of it.
    """
    settings = EXPLORATORY['noise_floor']
    frame = int(round(settings['frame_ms'] * rate / 1000))
    hop = int(round(settings['hop_ms'] * rate / 1000))
    x = np.asarray(x, dtype=np.float64)[:valid_samples]
    if len(x) < frame:
        raise ValueError('Clip shorter than one frame')
    starts = np.arange(0, len(x) - frame + 1, hop)
    energy = np.array([np.mean(x[s:s + frame] ** 2) for s in starts]) + 1e-12
    low, high = np.percentile(energy, settings['percentiles'])
    return float(10 * np.log10(high / low))
