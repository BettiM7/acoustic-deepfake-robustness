"""Time augmentation stages on preloaded training clips, with no feature extraction."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from acoustic_deepfake_robustness.assets import load_asset_pools
from acoustic_deepfake_robustness.augmentations import (
    augment, device_filter, noise_mix, opus_roundtrip, parameter_rng, room,
)
from acoustic_deepfake_robustness.codec_cache import ffmpeg_build, load_variant
from acoustic_deepfake_robustness.data import prepare_audio
from acoustic_deepfake_robustness.config import AUDIO, AUGMENTATION, OPUS, CONFIG_PATH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--clips-per-class', type=int, default=20)
    parser.add_argument('--cache', type=Path, default=Path('data/codec_cache'))
    args = parser.parse_args()
    if not 1 <= args.clips_per_class <= 20:
        raise ValueError('Choose 1–20 clips per class')
    if AUDIO['samples'] != 2 * AUDIO['sample_rate_hz']:
        raise ValueError('This benchmark reports times for two-second clips')
    training_manifest = Path('manifests/train.csv')
    asset_manifest = Path('manifests/augmentation_assets.csv')
    with training_manifest.open(newline='') as stream:
        train = list(csv.DictReader(stream))
    chosen = [r for label in ('0', '1') for r in [r for r in train if r['label'] == label][:args.clips_per_class]]
    if len(chosen) != 2 * args.clips_per_class:
        raise ValueError('Not enough examples of each class')
    clips = [(row['path'], prepare_audio(args.data_root / row['path'])) for row in chosen]
    rirs, noises = load_asset_pools(asset_manifest, args.data_root)
    rir_id, rir = rirs[0]
    noise_id, noise = noises[0]
    rng = parameter_rng(42, 0)
    noise_rng = np.random.default_rng(42)
    rate = AUDIO['sample_rate_hz']
    speaker_hp = float(np.mean(AUGMENTATION['speaker_highpass_hz']))
    speaker_lp = float(np.mean(AUGMENTATION['speaker_lowpass_hz']))
    microphone_hp = float(np.mean(AUGMENTATION['microphone_highpass_hz']))
    microphone_lp = float(np.mean(AUGMENTATION['microphone_lowpass_hz']))
    snr = float(np.mean(AUGMENTATION['noise_snr_db']))
    bitrate = OPUS['bitrates_kbps'][len(OPUS['bitrates_kbps']) // 2]
    build = ffmpeg_build()

    def full(x, valid, source):
        return augment(x, rate, valid, 'full', True, rng, rir=rir, noise=noise)

    stages = {
        'speaker': lambda x, valid, source: (device_filter(x, rate, speaker_hp, speaker_lp), {}),
        'room': lambda x, valid, source: (room(x, rir), {}),
        'noise': lambda x, valid, source: noise_mix(x, noise, snr, valid, noise_rng),
        'microphone': lambda x, valid, source: (device_filter(x, rate, microphone_hp, microphone_lp), {}),
        'device_pair': lambda x, valid, source: (device_filter(device_filter(x, rate, speaker_hp, speaker_lp), rate, microphone_hp, microphone_lp), {}),
        f'opus_{bitrate}kbps': lambda x, valid, source: (opus_roundtrip(x, rate, bitrate), {}),
        # How the codec-only condition trains: read and hash-check a precomputed variant.
        f'opus_{bitrate}kbps_cache_load': lambda x, valid, source: (load_variant(args.cache, x, source, bitrate, build), {}),
        'full_chain_online': full,
    }
    records = []
    for name, fn in stages.items():
        # Two untimed runs after all audio has been loaded.
        for source, audio in clips[:2]:
            fn(audio.waveform, audio.valid_samples, source)
        for source, audio in clips:
            start = time.perf_counter()
            result, info = fn(audio.waveform, audio.valid_samples, source)
            elapsed_ms = (time.perf_counter() - start) * 1000
            if len(result) != len(audio.waveform) or not np.isfinite(result).all():
                raise ValueError(f'Invalid {name} result for {source}')
            records.append({'stage': name, 'source': source, 'milliseconds': elapsed_ms,
                            'bitrate_kbps': info.get('bitrate_kbps', ''),
                            'pre_codec_gain': info.get('pre_codec_gain', ''),
                            'output_gain': info.get('output_gain', '')})
    summary = {name: float(np.median([r['milliseconds'] for r in records if r['stage'] == name])) for name in stages}
    try:
        cpu = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True, check=True).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        try:
            hardware = subprocess.run(['system_profiler', 'SPHardwareDataType', '-detailLevel', 'mini'],
                                      capture_output=True, text=True, check=True).stdout
            cpu = next(line.split(':', 1)[1].strip() for line in hardware.splitlines() if line.strip().startswith('Chip:'))
        except (FileNotFoundError, subprocess.CalledProcessError, StopIteration):
            cpu = platform.processor() or platform.machine()
    ffmpeg = subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    full_rows = [r for r in records if r['stage'] == 'full_chain_online']
    metadata = {'cpu': cpu, 'platform': platform.platform(), 'python': platform.python_version(),
                'ffmpeg': ffmpeg,
                'thread_environment': {name: os.environ.get(name, 'unset') for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')},
                'clips_per_class': args.clips_per_class, 'warmup_per_stage': min(2, len(clips)),
                'rir_id': rir_id, 'noise_id': noise_id,
                'training_manifest_sha256': hashlib.sha256(training_manifest.read_bytes()).hexdigest(),
                'asset_manifest_sha256': hashlib.sha256(asset_manifest.read_bytes()).hexdigest(),
                'config_sha256': hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest(),
                'full_chain_pre_codec_attenuated': sum(r['pre_codec_gain'] < 1 for r in full_rows),
                'full_chain_output_attenuated': sum(r['output_gain'] < 1 for r in full_rows),
                'median_ms_per_2s_clip': summary,
                'scope': f'Preloaded clean training clips and reviewed assets; forced augmentation, perf_counter; excludes file loading and features. Opus includes FFmpeg startup and pipe I/O. Full chain uses online Opus; standalone Opus is {bitrate} kbps. The cache-load stage reads and hash-checks the precomputed codec-only variant, as codec-only training does, including disk I/O. Fixed midpoint filter settings and {snr:g} dB SNR; full-chain parameters are sampled with seed 42.'}
    out = Path('reports/dsp')
    with (out / 'augmentation_timing_samples.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader(); writer.writerows(records)
    (out / 'augmentation_timing.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
