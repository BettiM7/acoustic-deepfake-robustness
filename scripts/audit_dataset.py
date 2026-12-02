"""Produce the dataset shortcut audit and feature-choice EDA from saved manifests."""
from __future__ import annotations
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from sklearn.metrics import roc_auc_score

from acoustic_deepfake_robustness.data import RATE, LENGTH, prepare_audio

SPLITS = ('train', 'validation', 'clean_test', 'replay_test')
MEASURES = ('rms_dbfs', 'peak_dbfs', 'leading_silence_ms', 'trailing_silence_ms', 'padded_fraction', 'bandwidth99_hz',
            'energy_above_4khz', 'energy_above_7500hz_db', 'dc_offset', 'rail_samples', 'clipped_samples')
CLIP_MIN = 3  # rail samples per clip before they count as clipping; 1-2 are typical of peak normalization


def db(value):
    return float(20 * np.log10(max(float(value), 1e-12)))


def rail_mask(raw, subtype):
    """Mark decoded samples at either representable PCM rail, or at/beyond full scale for other encodings."""
    bits = {'PCM_S8': 8, 'PCM_U8': 8, 'PCM_16': 16, 'PCM_24': 24, 'PCM_32': 32}
    positive_rail = 1.0 - 2.0 ** (1 - bits[subtype]) if subtype in bits else 1.0
    return (raw <= -1.0) | (raw >= positive_rail)


def source_clipped_count(raw, subtype):
    """All samples at a rail, including isolated peak-normalized maxima."""
    return int(np.count_nonzero(rail_mask(raw, subtype)))


def clipped_count(raw, subtype, min_rail=CLIP_MIN):
    """Rail samples, counted as clipping only when a clip has at least `min_rail` of them.

    Peak normalization puts one (occasionally two) samples on a rail. Contiguous-run rules miss
    real clipping here: replay clips hit the rail on alternate samples of a near-Nyquist
    oscillation, so their rail samples are rarely consecutive.
    """
    rail = source_clipped_count(raw, subtype)
    return rail if rail >= min_rail else 0


def frame_energies(x, frame=400, hop=160, pad_end=False):
    """Mean power per frame. pad_end zero-pads so frames start at every hop up to the last sample,
    which removes the partial-frame floor that would otherwise bias trailing silence."""
    x = np.asarray(x, dtype=np.float64)
    if pad_end:
        x = np.r_[x, np.zeros(frame)]
    if len(x) < frame:
        x = np.r_[x, np.zeros(frame - len(x))]
    frames = np.lib.stride_tricks.sliding_window_view(x, frame)[::hop]
    return np.mean(frames ** 2, axis=1)


def silence_ms(x, frame=400, hop=160):
    """Leading/trailing silence of x (ms) using frames within 40 dB of the maximum frame energy."""
    n = len(x)
    energy = frame_energies(x, frame, hop, pad_end=True)[: (n - 1) // hop + 1]
    if not energy.max() > 0:
        return n / RATE * 1000, n / RATE * 1000
    active = np.flatnonzero(energy >= energy.max() * 1e-4)
    leading = active[0] * hop
    trailing = max(0, n - (active[-1] * hop + frame))
    return leading / RATE * 1000, trailing / RATE * 1000


def measures(x, valid, gain, rail, clipped):
    """Shortcut measures on the source signal: the non-padded part, before the peak ceiling.

    Measuring after repeat padding would hide trailing silence and repeat content, and measuring
    after the 0.99 ceiling would collapse every attenuated clip to the same peak.
    """
    source = np.asarray(x[:valid], dtype=np.float64) / gain
    leading, trailing = silence_ms(source)
    f, power = signal.welch(source, RATE, nperseg=min(1024, len(source)))
    total = power.sum()
    bandwidth = float(f[np.searchsorted(np.cumsum(power), .99 * total)]) if total else 0.0
    above_7500 = power[f >= 7500].sum() / total if total else 0.
    return {'rms_dbfs': db(np.sqrt(np.mean(source**2))), 'peak_dbfs': db(np.max(np.abs(source))),
            'leading_silence_ms': float(leading), 'trailing_silence_ms': float(trailing),
            'padded_fraction': (LENGTH - valid) / LENGTH, 'bandwidth99_hz': bandwidth,
            'energy_above_4khz': float(power[f > 4000].sum() / total) if total else 0.,
            'energy_above_7500hz_db': float(10 * np.log10(above_7500 + 1e-12)),
            'dc_offset': float(np.mean(source)), 'rail_samples': int(rail), 'clipped_samples': int(clipped)}


def mel_bank(freqs):
    """HTK-spaced triangular power weights at the Welch frequencies."""
    hz_to_mel = lambda h: 2595 * np.log10(1 + h / 700)
    mel_to_hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    edges = mel_to_hz(np.linspace(hz_to_mel(0), hz_to_mel(8000), 82))
    weights = np.maximum(0, np.minimum((freqs[None, :] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None],
                                        (edges[2:, None] - freqs[None, :]) / (edges[2:] - edges[1:-1])[:, None]))
    return edges[1:-1], weights


def run(data_root, manifest_root, output):
    import soundfile as sf
    output.mkdir(parents=True, exist_ok=True)
    eda = output / 'eda'
    audit_dir = output / 'audit'
    audit_dir.mkdir(exist_ok=True)
    eda.mkdir(exist_ok=True)
    rows, spectra, voice, example = [], defaultdict(list), defaultdict(list), None
    for split in SPLITS:
        with (manifest_root / f'{split}.csv').open(newline='') as f:
            manifest = list(csv.DictReader(f))
        for item in manifest:
            path = data_root / item['path']
            clip = prepare_audio(path)
            info = sf.info(path)
            # float64 preserves the positive rail of 32-bit PCM when decoded.
            raw, raw_rate = sf.read(path, dtype='float64', always_2d=True)
            # Clipping is counted over the same first two seconds that the model sees.
            window = raw[:int(round(LENGTH * raw_rate / RATE))]
            rail = source_clipped_count(window, info.subtype)
            clipped = clipped_count(window, info.subtype)
            row = {'split': split, 'label': int(item['label']), 'path': item['path'],
                   'source_duration_seconds': len(raw) / raw_rate, 'valid_samples': clip.valid_samples, 'padded_samples': clip.padded_samples,
                   'attenuated': int(clip.attenuated), 'ceiling_gain_db': db(clip.gain),
                   **measures(clip.waveform, clip.valid_samples, clip.gain, rail, clipped)}
            rows.append(row)
            if split == 'train':
                freqs, psd = signal.welch(clip.waveform, RATE, nperseg=1024)
                spectra[row['label']].append(psd)
                energies = frame_energies(clip.waveform)
                voiced = energies > energies.max() * 1e-3 if energies.max() else np.zeros(len(energies), dtype=bool)
                changes = np.diff(np.r_[False, voiced, False].astype(int))
                voice[row['label']].extend(((np.flatnonzero(changes == -1) - np.flatnonzero(changes == 1)) * 10).tolist())
                if example is None:
                    example = (item['path'], clip.waveform.copy())
        print(f'Processed {split}: {len(manifest)} clips', flush=True)
    with (audit_dir / 'shortcut_per_clip.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    aucs = []
    for split in ('train', 'replay_test'):
        subset = [r for r in rows if r['split'] == split]
        for metric in MEASURES:
            values = [r[metric] for r in subset]
            auc = float(roc_auc_score([r['label'] for r in subset], values))
            aucs.append({'split': split, 'measure': metric, 'auc_fake_positive': auc,
                         'possible_shortcut': auc > .7 or auc < .3,
                         'near_threshold': (.6 <= auc <= .7) or (.3 <= auc <= .4),
                         'constant': len(set(values)) == 1})
    with (audit_dir / 'shortcut_auc.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=aucs[0].keys()); writer.writeheader(); writer.writerows(aucs)
    fig, axes = plt.subplots(len(MEASURES), 4, figsize=(16, 25), constrained_layout=True)
    for i, metric in enumerate(MEASURES):
        for j, split in enumerate(SPLITS):
            ax = axes[i, j]
            vals = [[r[metric] for r in rows if r['split'] == split and r['label'] == lab] for lab in (0, 1)]
            ax.hist(vals, bins=35, density=False, histtype='step', label=['real', 'fake'])
            ax.set_title(f'{split}: {metric}', fontsize=8)
            if i == 0 and j == 0: ax.legend()
    fig.savefig(audit_dir / 'shortcut_distributions.png', dpi=140); plt.close(fig)
    summary = {}
    for split in SPLITS:
        for label in (0, 1):
            rs = [r for r in rows if r['split'] == split and r['label'] == label]
            attenuation = [r['ceiling_gain_db'] for r in rs if r['attenuated']]
            summary[f'{split}/{label}'] = {'clips': len(rs), 'padded_clips': sum(r['padded_samples'] > 0 for r in rs),
                                           'padded_samples': sum(r['padded_samples'] for r in rs), 'attenuated_clips': sum(r['attenuated'] for r in rs),
                                           'max_attenuation_db': round(-min(attenuation), 4) if attenuation else 0.0,
                                           'clips_with_rail_samples': sum(r['rail_samples'] > 0 for r in rs),
                                           'clips_with_clipping': sum(r['clipped_samples'] > 0 for r in rs)}
    (audit_dir / 'preprocessing_summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    def status(a):
        if a['constant']:
            return 'constant: no information in this split'
        if a['possible_shortcut']:
            return '**possible shortcut**'
        return 'near threshold' if a['near_threshold'] else ''

    report = ['# Shortcut audit', '', 'Fake is positive. Values are single-feature ROC-AUCs, not model performance.',
              'AUC above 0.7 or below 0.3 is flagged as a possible shortcut; 0.6–0.7 and 0.3–0.4 are listed as near threshold.',
              'These cues have not been removed.', '',
              '## Measurement conventions', '',
              '- All signal measures use the source signal: the non-padded samples of the first two seconds, before the 0.99 peak ceiling. '
              'Measuring after the ceiling would set every attenuated clip to the same peak; measuring after repeat padding would hide trailing silence.',
              '- Silence: 25 ms frames, 10 ms hop, frames within 40 dB of the maximum frame energy; the end is zero-padded so trailing silence has no partial-frame floor. '
              'FoR clips were silence-trimmed by the dataset creators (`_silence` in the filenames), so near-zero silence is expected.',
              f'- `rail_samples` counts every decoded sample at an integer PCM rail (or at/beyond full scale for other encodings). '
              f'One or two rail samples are what peak normalization produces, so `clipped_samples` counts rail samples only in clips with at least {CLIP_MIN} of them. '
              'A consecutive-run rule was rejected: replay clips hit the rail on alternate samples, so their clipping is rarely contiguous. '
              'Both are counted over the first two seconds of the source file.',
              '- `energy_above_7500hz_db` is the fraction of Welch power at or above 7.5 kHz, in dB; `bandwidth99_hz` is too coarse to see the top band because 99% of speech energy lies far below it.',
              '- Padding counts are newly added samples only; any padding already present in source files is unknown.', '',
              '## All measures', '',
              '| Split | Measure | Fake-positive AUC | Status |', '|---|---|---:|---|']
    report.extend(f"| {a['split']} | {a['measure']} | {a['auc_fake_positive']:.3f} | {status(a)} |" for a in aucs)
    report.extend(['', 'See shortcut_auc.csv and shortcut_per_clip.csv for all values, shortcut_distributions.png for all splits, '
                   'and preprocessing_summary.json for padding, attenuation (largest gain reduction) and clipping counts.',
                   'A post-training augmentation comparison is required to assess whether any cue separation changes.'])
    (audit_dir / 'shortcut_audit.md').write_text('\n'.join(report) + '\n')
    fig, ax = plt.subplots(figsize=(9, 5))
    spectral_rows = []
    for label, name in ((0, 'real'), (1, 'fake')):
        a = np.asarray(spectra[label]); q = np.quantile(a, [.25, .5, .75], axis=0)
        ax.plot(freqs, 10*np.log10(np.maximum(q[1], 1e-20)), label=name)
        ax.fill_between(freqs, 10*np.log10(np.maximum(q[0], 1e-20)), 10*np.log10(np.maximum(q[2], 1e-20)), alpha=.2)
        for i, hz in enumerate(freqs):
            spectral_rows.append({'label': name, 'frequency_hz': hz, 'q25_power': q[0,i], 'median_power': q[1,i], 'q75_power': q[2,i], 'mean_power': a[:,i].mean()})
    ax.set(xlabel='Frequency (Hz)', ylabel='Welch power (dB/Hz)', title='Training spectra: median and IQR'); ax.legend()
    fig.savefig(eda / 'welch_spectra.png', dpi=150); plt.close(fig)
    with (eda / 'welch_spectra.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=spectral_rows[0].keys()); w.writeheader(); w.writerows(spectral_rows)
    centers, weights = mel_bank(freqs)
    fig, ax = plt.subplots(figsize=(9,5)); mel_rows=[]
    for label, name in ((0,'real'),(1,'fake')):
        mean = np.mean(spectra[label], axis=0)
        mel = weights @ mean / np.maximum(weights.sum(axis=1), 1e-20)
        ax.plot(freqs, 10*np.log10(np.maximum(mean,1e-20)), alpha=.5, label=f'{name} Welch')
        ax.plot(centers, 10*np.log10(np.maximum(mel,1e-20)), label=f'{name} 80-band')
        mel_rows.extend({'label':name, 'center_hz': hz, 'mean_power': p} for hz,p in zip(centers,mel))
    ax.set(xlabel='Frequency (Hz)', ylabel='Mean power (dB/Hz)', title='Training spectrum and 80-band projection'); ax.legend()
    fig.savefig(eda / 'mel_projection.png', dpi=150); plt.close(fig)
    with (eda / 'mel_projection.csv').open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=mel_rows[0].keys()); w.writeheader(); w.writerows(mel_rows)
    fig, ax = plt.subplots(figsize=(8,5))
    ax.hist([voice[0],voice[1]], bins=np.arange(0, 2050, 20), histtype='step', label=['real','fake']); ax.set(xlabel='Energy-active segment duration (ms)', ylabel='Count', title='Training: energy activity, not a phonetic voice detector'); ax.legend()
    fig.savefig(eda / 'active_segment_durations.png', dpi=150); plt.close(fig)
    with (eda / 'active_segment_durations.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['label','duration_ms']); w.writerows((label,v) for label in (0,1) for v in voice[label])
    fig, axes = plt.subplots(2,1, figsize=(10,7), constrained_layout=True)
    spec_rows=[]
    for ax, window in zip(axes,(400,1024)):
        f,t,p=signal.spectrogram(example[1],RATE,window='hann',nperseg=window,noverlap=window-160,nfft=1024,mode='psd')
        ax.pcolormesh(t,f,10*np.log10(np.maximum(p,1e-20)),vmin=-120,vmax=-20,shading='auto'); ax.set(title=f'{window/RATE*1000:g} ms window, 10 ms hop',ylabel='Hz',xlabel='Seconds')
        np.savez_compressed(eda / f'spectrogram_{window}.npz', frequency_hz=f,time_seconds=t,power=p,path=example[0])
    fig.savefig(eda / 'window_comparison.png', dpi=150); plt.close(fig)
    fig, axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    for ax,split in zip(axes.flat,SPLITS):
        vals=[[r['source_duration_seconds'] for r in rows if r['split']==split and r['label']==label] for label in (0,1)]
        ax.hist(vals,bins=np.linspace(0, max(2.05, max(r['source_duration_seconds'] for r in rows)), 42),histtype='step',label=['real','fake']); ax.set(title=split,xlabel='Native clip duration (s)',ylabel='Count'); ax.legend()
    fig.savefig(eda / 'durations.png',dpi=150); plt.close(fig)
    (output / 'AUDIT_RERUN_REQUIRED.md').unlink(missing_ok=True)
    print('Reports saved to', output, flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=Path('data'))
    p.add_argument('--manifest-root',type=Path,default=Path('manifests'))
    p.add_argument('--output',type=Path,default=Path('reports'))
    args=p.parse_args(); run(args.data_root,args.manifest_root,args.output)
