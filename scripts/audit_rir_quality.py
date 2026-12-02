"""Describe candidate RIR onset, peak and retained tail energy."""
from __future__ import annotations

import csv
import hashlib
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

from acoustic_deepfake_robustness.config import AUDIO, AUGMENTATION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    root = parser.parse_args().data_root
    with Path('reports/dsp/asset_candidates.csv').open(newline='') as stream:
        candidates = [r for r in csv.DictReader(stream) if r['kind'] == 'rir']
    if len(candidates) != 16:
        raise ValueError('Expected 16 provisional RIR candidates')
    output = []
    for row in candidates:
        path = root / row['path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f'RIR differs from candidate inventory: {path}')
        x, rate = sf.read(path, dtype='float64')
        if x.ndim != 1 or rate != AUDIO['sample_rate_hz'] or not np.isfinite(x).all():
            raise ValueError(f'Invalid RIR: {row["path"]}')
        peak = np.max(np.abs(x))
        if peak <= 1e-12:
            raise ValueError(f'Silent RIR: {row["path"]}')
        start = int(np.flatnonzero(np.abs(x) >= AUGMENTATION['rir_onset_peak_fraction'] * peak)[0])
        trimmed = x[start:]
        power = trimmed ** 2
        total = float(np.sum(power))
        tail_samples = min(len(power), int(.05 * rate))
        cumulative = np.cumsum(power)
        energy_99 = int(np.searchsorted(cumulative, .99 * total) + 1)
        output.append({'path': row['path'], 'room': row['room'],
                       'source_sha256': row['sha256'], 'trim_samples': start,
                       'peak_after_trim_ms': (int(np.argmax(np.abs(trimmed))) / rate) * 1000,
                       'trimmed_duration_ms': len(trimmed) / rate * 1000,
                       'energy_99_duration_ms': energy_99 / rate * 1000,
                       'last_50ms_energy_fraction': float(np.sum(power[-tail_samples:]) / total),
                       'rail_samples': row['rail_samples']})
    target = Path('reports/dsp/rir_quality_candidates.csv')
    with target.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=output[0].keys())
        writer.writeheader(); writer.writerows(output)
    print(f'Wrote {len(output)} candidate RIR descriptions to {target}')


if __name__ == '__main__':
    main()
