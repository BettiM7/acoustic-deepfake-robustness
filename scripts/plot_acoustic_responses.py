"""Plot selected RIR magnitudes and device-filter response, with plot data."""
from __future__ import annotations

import csv
import argparse
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
import soundfile as sf

from acoustic_deepfake_robustness.augmentations import prepare_rir
from acoustic_deepfake_robustness.config import AUDIO, AUGMENTATION

OUT = Path('reports/dsp')
RATE = AUDIO['sample_rate_hz']


def device_sos(hp: float, lp: float) -> np.ndarray:
    return np.vstack((signal.butter(2, hp, 'highpass', fs=RATE, output='sos'),
                      signal.butter(2, lp, 'lowpass', fs=RATE, output='sos')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    root = parser.parse_args().data_root
    with Path('manifests/augmentation_assets.csv').open(newline='') as stream:
        rirs = [row for row in csv.DictReader(stream) if row['kind'] == 'rir']
    if len(rirs) != 16:
        raise ValueError('Expected 16 selected RIRs')
    nfft = 16384
    freq = np.fft.rfftfreq(nfft, 1 / RATE)
    responses = []
    for row in rirs:
        path = root / row['path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f'RIR differs from selected manifest: {path}')
        x, rate = sf.read(path, dtype='float64')
        if rate != RATE or x.ndim != 1:
            raise ValueError(f'Unexpected RIR format: {row["path"]}')
        responses.append(np.abs(np.fft.rfft(prepare_rir(x), n=nfft)))
    responses = np.asarray(responses)
    # Mean linear magnitude is descriptive, not a transfer-function estimate for FoR.
    mean_db = 20 * np.log10(np.maximum(np.mean(responses, axis=0), 1e-12))
    shp, slp = AUGMENTATION['speaker_highpass_hz'], AUGMENTATION['speaker_lowpass_hz']
    mhp, mlp = AUGMENTATION['microphone_highpass_hz'], AUGMENTATION['microphone_lowpass_hz']
    _, speaker_lo = signal.sosfreqz(device_sos(shp[0], slp[1]), worN=freq, fs=RATE)
    _, speaker_hi = signal.sosfreqz(device_sos(shp[1], slp[0]), worN=freq, fs=RATE)
    _, mic_lo = signal.sosfreqz(device_sos(mhp[0], mlp[1]), worN=freq, fs=RATE)
    _, mic_hi = signal.sosfreqz(device_sos(mhp[1], mlp[0]), worN=freq, fs=RATE)
    # A fixed representative device pair for phase and group-delay inspection.
    sos = np.vstack((device_sos(np.mean(shp), np.mean(slp)), device_sos(np.mean(mhp), np.mean(mlp))))
    _, response = signal.sosfreqz(sos, worN=freq, fs=RATE)
    phase = np.unwrap(np.angle(response))
    delay_ms = -np.gradient(phase, 2 * np.pi * freq / RATE) / RATE * 1000
    db = lambda z: 20 * np.log10(np.maximum(np.abs(z), 1e-12))
    columns = [freq, mean_db, db(speaker_lo), db(speaker_hi), db(mic_lo), db(mic_hi), db(response), phase, delay_ms]
    with (OUT / 'responses.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['frequency_hz', 'rir_mean_magnitude_db', 'speaker_wide_db', 'speaker_narrow_db',
                         'mic_wide_db', 'mic_narrow_db', 'device_representative_db', 'device_phase_rad', 'device_group_delay_ms'])
        writer.writerows(zip(*columns))
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True, constrained_layout=True)
    axes[0].plot(freq, mean_db, label='16 RIRs: mean linear magnitude (dB)')
    axes[0].fill_between(freq, db(speaker_lo), db(speaker_hi), alpha=.25, label='speaker cutoff range')
    axes[0].fill_between(freq, db(mic_lo), db(mic_hi), alpha=.25, label='microphone cutoff range')
    axes[0].set_ylim(-60, 25); axes[0].set_ylabel('Magnitude (dB)'); axes[0].legend(fontsize=8)
    axes[1].plot(freq, phase); axes[1].set_ylabel('Phase (radians)')
    axes[2].plot(freq, delay_ms); axes[2].set_ylim(0, 6); axes[2].set_ylabel('Group delay (ms)')
    axes[2].set_xlabel('Frequency (Hz)')
    for ax in axes:
        ax.set_xlim(0, RATE / 2); ax.grid(alpha=.25)
    fig.suptitle('Selected RIRs and device filters; phase/delay for representative pair')
    fig.savefig(OUT / 'responses.png', dpi=150)


if __name__ == '__main__':
    main()
