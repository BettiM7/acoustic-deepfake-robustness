"""Compare the selected augmentation assets with what their dataset sources document.

Added after the main and post-hoc results, as a check of the BUT ReverbDB and MUSAN papers
and their distributed metadata. It reads only the asset files and their metadata; no model or
test audio is involved, and no protocol setting depends on it.

1. RIRs: for each selected BUT ReverbDB response, the onset and peak position in the file
   (BUT already removed the propagation delay), the tail level in the last 100 ms, and the
   per-microphone metadata (mounting, placement, distance, RT30/RT60) next to our own
   decay and DRR estimates from reports/exploratory/synthetic_rirs.csv.
2. Noise: for each selected MUSAN file, the upper bandwidth edge (highest Welch bin within
   60 dB of the spectral maximum), the 7-8 kHz power share, and whether MUSAN's own
   ANNOTATIONS file lists it as a background noise.

Writes reports/dsp/asset_sources/rir_metadata.csv, noise_bandwidth.csv and summary.json.
The written interpretation is in reports/dsp/asset_sources/README.md.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import welch

OUT = Path('reports/dsp/asset_sources')
ASSETS = Path('manifests/augmentation_assets.csv')
SYNTHETIC = Path('reports/exploratory/synthetic_rirs.csv')
EDGE_DB = 60.0  # bandwidth edge: highest frequency whose PSD is within this many dB of the maximum


def read_meta(path: Path) -> dict:
    """BUT metadata files are lines of '$Key<tab>value'."""
    meta = {}
    for line in path.read_text(errors='ignore').splitlines():
        match = re.match(r'\$(\S+)\s+(.*)', line.strip())
        if match:
            meta[match[1]] = match[2].strip()
    return meta


def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float('nan')


def describe_rir(path: str, data_root: Path, ours: dict) -> dict:
    x, sr = sf.read(data_root / path)
    a = np.abs(x)
    peak = int(a.argmax())
    onset = int(np.argmax(a >= 0.01 * a[peak]))  # same 1% rule as the room stage
    tail = x[-sr // 10:]
    # Directory layout (BUT read_me): PLACE/MIC_SETUP/SPK_SETUP/MIC_ID/RIR/file.
    parts = Path(path).parts
    meta = read_meta(data_root / Path(path).parents[1] / 'mic_meta.txt')
    return {
        'rir_id': path,
        'room': parts[1],
        'speaker_setup': parts[3].split('_')[0],
        'mic_channel': parts[4],
        'samples': len(x),
        'onset_sample': onset,
        'peak_sample': peak,
        'tail_last_100ms_db_re_peak': round(10 * np.log10(np.mean(tail ** 2) / x[peak] ** 2), 1),
        'meta_mic_mounting': meta.get('EnvMic1Mounting', ''),
        'meta_mic_placing': meta.get('EnvMic1Placing', ''),
        'meta_mic_type': meta.get('EnvMic1Type', ''),
        'meta_distance_m': round(as_float(meta.get('EnvMic1RelDistance')), 2),
        'meta_rt30_s': round(as_float(meta.get('EnvMic1RelRT30')), 2),
        'meta_rt60_s': round(as_float(meta.get('EnvMic1RelRT60')), 2),
        'our_t60_s': round(as_float(ours.get('measured_t60_s')), 2),
        'our_drr_db': round(as_float(ours.get('measured_drr_db')), 1),
    }


def describe_noise(path: str, data_root: Path, background: set) -> dict:
    x, sr = sf.read(data_root / path, always_2d=True)
    f, psd = welch(x.mean(axis=1), sr, nperseg=1024)
    level = 10 * np.log10(psd / psd.max() + 1e-30)
    return {
        'noise_id': path,
        'sample_rate_hz': sr,
        'bandwidth_edge_hz': round(float(f[np.where(level > -EDGE_DB)[0].max()])),
        'power_share_7k_8k_db': round(10 * np.log10(psd[f >= 7000].sum() / psd.sum() + 1e-30), 1),
        'musan_background_annotation': Path(path).stem in background,
    }


def write_csv(path: Path, rows: list) -> None:
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    assets = list(csv.DictReader(ASSETS.open()))
    ours = {r['measured_rir_id']: r for r in csv.DictReader(SYNTHETIC.open())}
    annotations = (args.data_root / 'musan/noise/free-sound/ANNOTATIONS').read_text().splitlines()
    background = {line.strip() for line in annotations if line.startswith('noise-')}

    rirs = [describe_rir(r['path'], args.data_root, ours.get(r['path'], {})) for r in assets if r['kind'] == 'rir']
    noises = [describe_noise(r['path'], args.data_root, background) for r in assets if r['kind'] == 'noise']
    write_csv(OUT / 'rir_metadata.csv', rirs)
    write_csv(OUT / 'noise_bandwidth.csv', noises)

    narrow = [n for n in noises if n['bandwidth_edge_hz'] < 7000]
    summary = {
        'rirs': len(rirs),
        'rir_mic_channels': sorted({r['mic_channel'] for r in rirs}),
        'rir_mic_mountings': sorted({r['meta_mic_mounting'] for r in rirs}),
        'rir_onset_sample_range': [min(r['onset_sample'] for r in rirs), max(r['onset_sample'] for r in rirs)],
        'rir_tail_db_range': [min(r['tail_last_100ms_db_re_peak'] for r in rirs),
                              max(r['tail_last_100ms_db_re_peak'] for r in rirs)],
        'rir_peak_after_5ms': sum(r['peak_sample'] > 80 for r in rirs),
        'rir_max_abs_t60_minus_meta_rt30_s': round(max(abs(r['our_t60_s'] - r['meta_rt30_s']) for r in rirs), 2),
        'rir_meta_rt60_range_s': [min(r['meta_rt60_s'] for r in rirs), max(r['meta_rt60_s'] for r in rirs)],
        'noise_files': len(noises),
        'noise_in_background_annotation': sum(n['musan_background_annotation'] for n in noises),
        'noise_edge_below_7khz': len(narrow),
        'noise_edge_below_7khz_range_hz': [min(n['bandwidth_edge_hz'] for n in narrow),
                                           max(n['bandwidth_edge_hz'] for n in narrow)] if narrow else [],
        'noise_edge_below_7khz_ids': [Path(n['noise_id']).stem[-4:] for n in narrow],
        'edge_threshold_db': EDGE_DB,
    }
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
