"""Post-hoc diagnostics for the noise-augmentation result (one seed; no test audio).

Designed after the held-out scoring, so everything here is exploratory. It looks for a
pipeline bug before any mechanism is proposed, and only uses training logs, the noise
assets and clean *validation* clips:

1. Training logs (every seed, every epoch): are SNR, noise file, redraws and peak
   attenuation distributed the same for real and fake clips?
2. Re-mixing: rebuild a sample of logged noisy training clips from the logged noise file,
   offset and scale, and check that the realised SNR equals the logged one for both labels.
3. Noise files: spectral flatness, strongest tonal peak, energy above 7 kHz and a
   voicing measure (autocorrelation peak in the 60-400 Hz pitch range), to flag tonal or
   speech-like recordings.
4. Fixed models on noisy validation: the selected baseline and noise checkpoints of one
   seed scored on validation clips with noise added at fixed SNRs (10-30 dB), and per noise
   file at one SNR. Δ = noise model - baseline model, in pp.
5. Listening examples: a few real and fake training clips, clean and with noise at 10 dB,
   written under data/ (kept out of Git) for a human to listen to.

Writes reports/exploratory/noise_diagnostics/ (summary.md and CSVs).
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy import signal

from acoustic_deepfake_robustness.assets import load_asset_pools
from acoustic_deepfake_robustness.augmentations import noise_mix, peak_ceiling
from acoustic_deepfake_robustness.config import AUDIO
from acoustic_deepfake_robustness.data import prepare_audio
from acoustic_deepfake_robustness.evaluate import metrics
from acoustic_deepfake_robustness.features import LogMel
from acoustic_deepfake_robustness.model import SpeechCNN
from acoustic_deepfake_robustness.train import read_manifest

RATE = int(AUDIO['sample_rate_hz'])
SEEDS = (0, 42, 1234)
SNRS = (10, 15, 20, 25, 30)
OUT = Path('reports/exploratory/noise_diagnostics')


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# --- 1. training logs -------------------------------------------------------------------

def log_checks(runs):
    rows, ids = [], {}
    for seed in SEEDS:
        entries = []
        for path in sorted((runs / f'noise_seed{seed}').glob('augmentation_epoch_*.jsonl')):
            entries += [json.loads(line) for line in path.read_text().splitlines()]
        for label in (0, 1):
            group = [e for e in entries if e['label'] == label]
            applied = [e for e in group if e['applied']]
            snr = np.array([e['snr_db'] for e in applied])
            rows.append({'seed': seed, 'label': 'fake' if label else 'real', 'clip_epochs': len(group),
                         'applied': len(applied), 'applied_share': round(len(applied) / len(group), 4),
                         'snr_mean_db': round(float(snr.mean()), 3), 'snr_median_db': round(float(np.median(snr)), 3),
                         'noise_redraws': sum(e['noise_redraws'] for e in applied),
                         'peak_attenuated': sum(e['output_gain'] < 1 for e in applied)})
            ids[(seed, label)] = Counter(e['noise_id'] for e in applied)
    share_gap = {}
    for seed in SEEDS:
        real, fake = ids[(seed, 0)], ids[(seed, 1)]
        nr, nf = sum(real.values()), sum(fake.values())
        share_gap[seed] = max(abs(real[k] / nr - fake[k] / nf) for k in set(real) | set(fake))
    return rows, share_gap


# --- 2. re-mixing ------------------------------------------------------------------------

def remix_check(runs, data_root, noises, per_label=50):
    pool = dict(noises)
    entries = [json.loads(line) for line in (runs / 'noise_seed0' / 'augmentation_epoch_01.jsonl').read_text().splitlines()]
    rows, taken = [], Counter()
    for e in entries:
        if not e['applied'] or taken[e['label']] >= per_label:
            continue
        taken[e['label']] += 1
        audio = prepare_audio(data_root / e['path'])
        x, valid = audio.waveform.astype(np.float64), audio.valid_samples
        noise = pool[e['noise_id']].astype(np.float64)
        n = (noise[e['noise_offset']:e['noise_offset'] + len(x)] if len(noise) >= len(x)
             else noise[(e['noise_offset'] + np.arange(len(x))) % len(noise)])
        added = e['noise_scale'] * n
        realised = 10 * np.log10(np.mean(x[:valid] ** 2) / np.mean(added[:valid] ** 2))
        rows.append({'label': 'fake' if e['label'] else 'real', 'path': e['path'], 'noise_id': e['noise_id'],
                     'logged_snr_db': e['snr_db'], 'realised_snr_db': float(realised),
                     'abs_error_db': float(abs(realised - e['snr_db']))})
    return rows


# --- 3. noise files ----------------------------------------------------------------------

def describe_noise(noise_id, wave):
    x = np.asarray(wave, dtype=np.float64)
    f, psd = signal.welch(x, RATE, nperseg=1024)
    psd = psd + 1e-20
    smooth = signal.medfilt(psd, 31)
    tonal_peak_db = float(np.max(10 * np.log10(psd[f > 50] / smooth[f > 50])))
    _, _, spec = signal.stft(x, RATE, nperseg=512, noverlap=352)
    power = np.abs(spec) ** 2 + 1e-20
    flatness = np.exp(np.mean(np.log(power), axis=0)) / np.mean(power, axis=0)
    # Voicing: normalised autocorrelation peak over 2.5-16.7 ms lags (60-400 Hz pitch), 40 ms frames.
    frame, hop = 640, 320
    x = x[:60 * RATE]  # first minute is enough for a voicing estimate and keeps this fast
    starts = range(0, len(x) - frame, hop)
    energies = np.array([np.mean(x[s:s + frame] ** 2) for s in starts])
    loud = energies > np.percentile(energies, 50)
    peaks = []
    for s, keep in zip(starts, loud):
        if not keep:
            continue
        seg = x[s:s + frame] - np.mean(x[s:s + frame])
        ac = np.correlate(seg, seg, 'full')[frame - 1:]
        if ac[0] <= 0:
            continue
        peaks.append(np.max(ac[40:268]) / ac[0])
    peaks = np.array(peaks)
    return {'noise_id': noise_id, 'seconds': round(len(x) / RATE, 1),
            'median_spectral_flatness': round(float(np.median(flatness)), 4),
            'strongest_tonal_peak_db': round(tonal_peak_db, 1),
            'energy_above_7khz_share': round(float(psd[f >= 7000].sum() / psd.sum()), 5),
            'voiced_frame_share': round(float(np.mean(peaks > 0.6)) if len(peaks) else 0.0, 3),
            'median_pitch_range_autocorr': round(float(np.median(peaks)) if len(peaks) else 0.0, 3)}


# --- 4. fixed models on noisy validation -------------------------------------------------

def load_model(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = SpeechCNN()
    model.load_state_dict(checkpoint['model'])
    model.eval()
    return model, checkpoint['normalization']


def score(model, norm, feature, waves):
    with torch.no_grad():
        x = torch.from_numpy(np.stack(waves).astype('float32'))
        out = []
        for i in range(0, len(x), 256):
            features = ((feature(x[i:i + 256]) - norm['mean']) / norm['std']).unsqueeze(1)
            out.extend(model(features).tolist())
    return np.array(out)


def summarise(labels, scores):
    m = metrics(labels, scores, 0.0)
    labels = np.asarray(labels)
    return {'eer': m['eer'], 'roc_auc': m['roc_auc'],
            'median_real_score': float(np.median(scores[labels == 0])),
            'median_fake_score': float(np.median(scores[labels == 1]))}


def noisy_validation(runs, data_root, noises, seed, file_clips):
    rows = read_manifest('manifests/validation.csv')
    clips = [prepare_audio(data_root / r['path'], expected_sha256=r['audio_sha256']) for r in rows]
    labels = [int(r['label']) for r in rows]
    feature = LogMel()
    models = {c: load_model(runs / f'{c}_seed{seed}' / 'checkpoint.pt') for c in ('baseline', 'noise')}

    def mixed(clip, noise, snr, rng):
        y, _ = noise_mix(clip.waveform, noise, snr, clip.valid_samples, rng)
        return peak_ceiling(y)[0]

    by_snr = []
    variants = {'clean': [c.waveform for c in clips]}
    # One fixed noise file and offset per clip (same draw at every SNR), from a dedicated RNG.
    pick = np.random.default_rng(20261203).integers(len(noises), size=len(clips))
    for snr in SNRS:
        rng = np.random.default_rng([20261203, snr])
        variants[f'{snr} dB'] = [mixed(c, noises[k][1], snr, rng) for c, k in zip(clips, pick)]
    for name, waves in variants.items():
        row = {'input': name}
        for condition, (model, norm) in models.items():
            for key, value in summarise(labels, score(model, norm, feature, waves)).items():
                row[f'{condition}_{key}'] = value
        row['delta_eer_pp'] = 100 * (row['noise_eer'] - row['baseline_eer'])
        by_snr.append(row)

    # Per noise file: a fixed balanced subset at 15 dB.
    order = np.random.default_rng(7).permutation(len(clips))
    subset = [i for i in order if labels[i] == 0][:file_clips // 2] + [i for i in order if labels[i] == 1][:file_clips // 2]
    sub_labels = [labels[i] for i in subset]
    by_file = []
    for k, (noise_id, noise) in enumerate(noises):
        rng = np.random.default_rng([20261203, 1000 + k])
        waves = [mixed(clips[i], noise, 15, rng) for i in subset]
        row = {'noise_id': noise_id}
        for condition, (model, norm) in models.items():
            for key, value in summarise(sub_labels, score(model, norm, feature, waves)).items():
                row[f'{condition}_{key}'] = value
        row['delta_eer_pp'] = 100 * (row['noise_eer'] - row['baseline_eer'])
        by_file.append(row)
    return by_snr, by_file, clips, rows


# --- 5. listening examples ---------------------------------------------------------------

def listening_examples(data_root, noises, folder, count=3):
    rows = read_manifest('manifests/train.csv')
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261203)
    written = []
    for label, name in ((0, 'real'), (1, 'fake')):
        for i, row in enumerate([r for r in rows if r['label'] == str(label)][:count]):
            clip = prepare_audio(data_root / row['path'], expected_sha256=row['audio_sha256'])
            noise_id, noise = noises[int(rng.integers(len(noises)))]
            y, info = noise_mix(clip.waveform, noise, 10.0, clip.valid_samples, rng)
            y = peak_ceiling(y)[0]
            sf.write(folder / f'{name}{i + 1}_clean.wav', clip.waveform, RATE)
            sf.write(folder / f'{name}{i + 1}_noise10db.wav', y.astype(np.float32), RATE)
            written.append({'file': f'{name}{i + 1}', 'source': row['path'], 'noise_id': noise_id})
    return written


def fmt(v, d=1):
    return f'{v:.{d}f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--file-clips', type=int, default=200)
    parser.add_argument('--listening', type=Path, default=Path('data/listening/noise'))
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    _, noises = load_asset_pools(Path('manifests/augmentation_assets.csv'), args.data_root)

    log_rows, share_gap = log_checks(args.runs)
    write_csv(OUT / 'log_balance.csv', log_rows)
    remix = remix_check(args.runs, args.data_root, noises)
    write_csv(OUT / 'remix_snr.csv', remix)
    files = [describe_noise(i, w) for i, w in noises]
    write_csv(OUT / 'noise_files.csv', files)
    by_snr, by_file, _, _ = noisy_validation(args.runs, args.data_root, noises, args.seed, args.file_clips)
    write_csv(OUT / 'validation_by_snr.csv', by_snr)
    for row, desc in zip(by_file, files):
        row.update({k: desc[k] for k in ('strongest_tonal_peak_db', 'voiced_frame_share', 'median_spectral_flatness')})
    write_csv(OUT / 'validation_by_noise_file.csv', by_file)
    listening = listening_examples(args.data_root, noises, args.listening)

    errors = defaultdict(list)
    for r in remix:
        errors[r['label']].append(r['abs_error_db'])
    tonal = [f for f in files if f['strongest_tonal_peak_db'] >= 20]
    voiced = [f for f in files if f['voiced_frame_share'] >= 0.5]
    worst = sorted(by_file, key=lambda r: -r['noise_eer'])[:5]
    lines = [
        '# Noise diagnostics (post hoc, exploratory)', '',
        'Designed after the held-out scoring. No test audio is used: training logs, noise assets and clean '
        f'validation clips only. Model checks use seed {args.seed} (selected checkpoints). Generated by '
        '`scripts/noise_diagnostics.py`.', '',
        '## 1. Training logs: is the noise stage label-independent?', '',
        '| Seed | Label | Clip-epochs | Augmented share | Mean SNR (dB) | Median SNR (dB) | Redraws | Peak-attenuated |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    lines += [f"| {r['seed']} | {r['label']} | {r['clip_epochs']} | {r['applied_share']:.3f} | {r['snr_mean_db']:.2f} | "
              f"{r['snr_median_db']:.2f} | {r['noise_redraws']} | {r['peak_attenuated']} |" for r in log_rows]
    lines += ['', 'Largest difference between labels in the share of any one noise file: ' +
              ', '.join(f'seed {s}: {100 * g:.2f} pp' for s, g in share_gap.items()) + '.', '',
              '## 2. Re-mixing logged clips (seed 0, epoch 1)', '',
              f"Realised SNR over the non-padded part vs logged SNR, {len(remix)} clips: max |error| "
              f"real {max(errors['real']):.2e} dB, fake {max(errors['fake']):.2e} dB.", '',
              '## 3. Noise files', '',
              f'{len(tonal)} of {len(files)} files have a tonal peak ≥ 20 dB above the local spectral median; '
              f'{len(voiced)} have ≥ 50% strongly periodic (pitch-range) loud frames. Full table: `noise_files.csv`.', '']
    if tonal or voiced:
        lines += ['| File | Tonal peak (dB) | Voiced-frame share | Flatness |', '|---|---:|---:|---:|']
        for f in sorted({f['noise_id']: f for f in tonal + voiced}.values(), key=lambda f: f['noise_id']):
            lines.append(f"| {f['noise_id']} | {f['strongest_tonal_peak_db']} | {f['voiced_frame_share']} | "
                         f"{f['median_spectral_flatness']} |")
        lines.append('')
    lines += ['## 4. Fixed models on noisy validation clips', '',
              'Clean validation clips (1,000) with one fixed noise draw per clip, at each SNR. EER and AUC in %; '
              'scores are logits (fake positive).', '',
              '| Input | Baseline EER | Noise-model EER | Δ (pp) | Baseline AUC | Noise-model AUC | '
              'Baseline median real / fake | Noise-model median real / fake |', '|---|---:|---:|---:|---:|---:|---|---|']
    lines += [f"| {r['input']} | {fmt(100 * r['baseline_eer'])} | {fmt(100 * r['noise_eer'])} | {r['delta_eer_pp']:+.1f} | "
              f"{fmt(100 * r['baseline_roc_auc'])} | {fmt(100 * r['noise_roc_auc'])} | "
              f"{fmt(r['baseline_median_real_score'])} / {fmt(r['baseline_median_fake_score'])} | "
              f"{fmt(r['noise_median_real_score'])} / {fmt(r['noise_median_fake_score'])} |" for r in by_snr]
    lines += ['', f'Per noise file at 15 dB SNR ({args.file_clips} balanced validation clips): noise-model EER '
              f"median {fmt(100 * float(np.median([r['noise_eer'] for r in by_file])))}%, max "
              f"{fmt(100 * max(r['noise_eer'] for r in by_file))}%; baseline median "
              f"{fmt(100 * float(np.median([r['baseline_eer'] for r in by_file])))}%. Five files with the highest "
              'noise-model EER:', '',
              '| File | Noise-model EER | Baseline EER | Tonal peak (dB) | Voiced share |', '|---|---:|---:|---:|---:|']
    lines += [f"| {r['noise_id']} | {fmt(100 * r['noise_eer'])} | {fmt(100 * r['baseline_eer'])} | "
              f"{r['strongest_tonal_peak_db']} | {r['voiced_frame_share']} |" for r in worst]
    lines += ['', '## 5. Listening examples', '',
              f'Written to `{args.listening}/` (not tracked): {len(listening)} training clips, each clean and with '
              'noise at 10 dB SNR. Listening is left to a person; nothing here replaces it.', '',
              '## Limits', '',
              '- One seed for the model checks; validation clips are from the training distribution, so this '
              'shows how the models treat noise, not why the test sets get worse.',
              '- The tonal and voicing measures are heuristics with fixed thresholds, not speech detection.',
              '- Re-mixing checks the SNR arithmetic and logged parameters, not the training-time waveforms.']
    (OUT / 'summary.md').write_text('\n'.join(lines) + '\n')
    (OUT / 'provenance.json').write_text(json.dumps({
        'script': 'scripts/noise_diagnostics.py', 'seed': args.seed, 'snrs_db': SNRS, 'file_clips': args.file_clips,
        'listening_examples': listening, 'scope': 'post hoc; training logs, noise assets and clean validation only'},
        indent=2) + '\n')
    print((OUT / 'summary.md').read_text())


if __name__ == '__main__':
    main()
