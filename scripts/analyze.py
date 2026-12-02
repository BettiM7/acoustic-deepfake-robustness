"""Results tables and figures, spectral-shift analysis and post-training shortcut check.

Two subcommands:

  results  Reads saved metrics only (runs/*/validation_metrics.json and the held-out
           outputs from scripts/score_runs.py) and writes reports/results/: a long metric
           table, per-seed paired differences from the matched baseline (percentage
           points), across-seed summaries, markdown tables and figures. Follows
           reports/analysis_plan.md; the selected checkpoint is primary and the last
           epoch is a labelled side note.

  signals  Descriptive signal analysis (no model, no scores), written to reports/signals/:
           - spectral shift: level-normalized Welch PSD ratios per label, replay test vs
             clean test (unpaired group medians) and each augmentation vs its own clean
             training clip (paired), on a fixed random subset of training clips;
           - shortcut check: the shortcut-audit single-measure AUCs on the same clips,
             clean and after each augmentation, next to the audited replay AUCs.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from acoustic_deepfake_robustness.config import CONFIG  # noqa: E402

CONDITIONS = ('baseline', 'room', 'noise', 'device', 'codec', 'full')
AUGMENTED = CONDITIONS[1:]
METRICS = ('eer', 'roc_auc', 'balanced_accuracy', 'fake_as_real', 'real_as_fake')
# Sign of an improvement for each metric (EER and error rates fall, AUC and accuracy rise).
BETTER = {'eer': -1, 'roc_auc': 1, 'balanced_accuracy': 1, 'fake_as_real': -1, 'real_as_fake': -1}
SPLITS = ('validation', 'clean_test', 'replay_test')
SPLIT_NAMES = {'validation': 'Clean validation', 'clean_test': 'Clean test (FoR-2sec)',
               'replay_test': 'Replay test (FoR-rerec)'}
# First three slots of the validated categorical palette (all-pairs safe for three series).
SEED_COLORS = ('#257de0', '#f47230', '#00b894')
NEUTRAL, TEXT_SECONDARY, GRID = '#8c8c8c', '#666666', '#e6e6e6'
ANALYSIS_SEED = 20261127


def style(ax):
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(NEUTRAL)
    ax.tick_params(colors=TEXT_SECONDARY)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------- results


def load_metrics(runs_dir, seeds):
    rows = []
    for seed in seeds:
        for condition in CONDITIONS:
            run = runs_dir / f'{condition}_seed{seed}'
            sources = [('selected', 'validation', run / 'validation_metrics.json')]
            sources += [(role, split, run / 'heldout' / f'{role}_{split}' / 'metrics.json')
                        for role in ('selected', 'last') for split in ('clean_test', 'replay_test')]
            for role, split, path in sources:
                values = json.loads(path.read_text())
                rows.append({'run': run.name, 'condition': condition, 'seed': seed, 'checkpoint': role,
                             'split': split, **{m: values[m] for m in METRICS}, 'cutoff': values['cutoff']})
    return rows


def paired_deltas(rows, role='selected'):
    """Per-seed condition minus matched-baseline difference, in percentage points."""
    index = {(r['condition'], r['seed'], r['split']): r for r in rows if r['checkpoint'] == role}
    deltas = []
    for (condition, seed, split), r in index.items():
        if condition == 'baseline':
            continue
        base = index[('baseline', seed, split)]
        for m in METRICS:
            deltas.append({'condition': condition, 'seed': seed, 'split': split, 'metric': m,
                           'value': r[m], 'baseline': base[m], 'delta_pp': 100 * (r[m] - base[m])})
    return deltas


def summarize(deltas, seeds):
    summary = []
    keys = sorted({(d['condition'], d['split'], d['metric']) for d in deltas},
                  key=lambda k: (SPLITS.index(k[1]), METRICS.index(k[2]), CONDITIONS.index(k[0])))
    for condition, split, metric in keys:
        per_seed = {d['seed']: d['delta_pp'] for d in deltas
                    if (d['condition'], d['split'], d['metric']) == (condition, split, metric)}
        values = np.array([per_seed[s] for s in seeds])
        improved = int(np.sum(BETTER[metric] * values > 0))
        worse = int(np.sum(BETTER[metric] * values < 0))
        direction = ('consistent improvement' if improved == len(seeds) else
                     'consistent worsening' if worse == len(seeds) else
                     'no change' if not improved and not worse else 'mixed')
        summary.append({'condition': condition, 'split': split, 'metric': metric,
                        **{f'delta_pp_seed{s}': per_seed[s] for s in seeds},
                        'mean_delta_pp': float(values.mean()), 'min_delta_pp': float(values.min()),
                        'max_delta_pp': float(values.max()), 'seeds_improved': improved,
                        'direction': direction})
    return summary


def pct(value):
    return f'{100 * value:.1f}'


def markdown_tables(rows, summary, seeds):
    by = {(r['condition'], r['seed'], r['split'], r['checkpoint']): r for r in rows}
    lines = ['# Held-out results tables (generated by `scripts/analyze.py results`)', '',
             'Selected checkpoint = lowest clean-validation loss. Fake is the positive class. '
             'Values in %; Δ = condition − matched baseline in percentage points (negative ΔEER = better). '
             'Clean and replay test sets are unpaired. Three seeds: no significance claims.', '']
    for split in SPLITS:
        lines += [f'## EER (%), {SPLIT_NAMES[split]}', '',
                  '| Condition | ' + ' | '.join(f'seed {s}' for s in seeds) + ' | mean |',
                  '|---|' + '---:|' * (len(seeds) + 1)]
        for c in CONDITIONS:
            values = [by[(c, s, split, 'selected')]['eer'] for s in seeds]
            lines.append(f'| {c} | ' + ' | '.join(pct(v) for v in values) + f' | {pct(np.mean(values))} |')
        lines.append('')
    for split in ('replay_test', 'clean_test'):
        lines += [f'## Paired ΔEER vs baseline (pp), {SPLIT_NAMES[split]}', '',
                  '| Condition | ' + ' | '.join(f'seed {s}' for s in seeds) + ' | mean | seeds better | direction |',
                  '|---|' + '---:|' * (len(seeds) + 2) + '---|']
        for row in summary:
            if row['split'] == split and row['metric'] == 'eer':
                lines.append(f"| {row['condition']} | " + ' | '.join(f"{row[f'delta_pp_seed{s}']:+.1f}" for s in seeds)
                             + f" | {row['mean_delta_pp']:+.1f} | {row['seeds_improved']}/{len(seeds)} | {row['direction']} |")
        lines.append('')
    lines += ['## Ranking vs operating point, replay test (mean over seeds, %)', '',
              'Operating point = each run\'s clean-validation cutoff. ROC-AUC is threshold-free; '
              'balanced accuracy and the two error rates depend on where the clean-validation cutoff lands.', '',
              '| Condition | EER | ROC-AUC | Balanced acc. | Fake-as-real | Real-as-fake |', '|---|---:|---:|---:|---:|---:|']
    for c in CONDITIONS:
        mean = {m: np.mean([by[(c, s, 'replay_test', 'selected')][m] for s in seeds]) for m in METRICS}
        lines.append(f'| {c} | ' + ' | '.join(pct(mean[m]) for m in METRICS) + ' |')
    lines += ['', '## Side note: last-epoch checkpoint (descriptive only, never used for selection)', '',
              '| Condition | Replay EER, selected (mean %) | Replay EER, last epoch (mean %) | Clean EER, selected | Clean EER, last epoch |',
              '|---|---:|---:|---:|---:|']
    for c in CONDITIONS:
        cell = lambda split, role: pct(np.mean([by[(c, s, split, role)]['eer'] for s in seeds]))
        lines.append(f"| {c} | {cell('replay_test', 'selected')} | {cell('replay_test', 'last')} | "
                     f"{cell('clean_test', 'selected')} | {cell('clean_test', 'last')} |")
    return '\n'.join(lines) + '\n'


def seed_strip(ax, values_by_condition, seeds, conditions, show_mean=True):
    """Per-seed dots (offset by seed) with a short neutral mean tick per condition."""
    for i, c in enumerate(conditions):
        values = values_by_condition[c]
        for j, s in enumerate(seeds):
            ax.scatter(i + (j - 1) * 0.14, values[j], s=42, color=SEED_COLORS[j], edgecolor='white',
                       linewidth=1.5, zorder=3, label=f'seed {s}' if i == 0 else None)
        if show_mean:
            ax.hlines(np.mean(values), i - 0.3, i + 0.3, color=NEUTRAL, linewidth=2, zorder=2,
                      label='mean' if i == 0 else None)
    ax.set_xticks(range(len(conditions)), conditions)
    style(ax)


def results_figures(rows, deltas, seeds, out):
    by = {(r['condition'], r['seed'], r['split']): r for r in rows if r['checkpoint'] == 'selected'}
    # EER per condition, clean and replay side by side with the same y-axis.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, split in zip(axes, ('clean_test', 'replay_test')):
        seed_strip(ax, {c: [100 * by[(c, s, split)]['eer'] for s in seeds] for c in CONDITIONS}, seeds, CONDITIONS)
        ax.set_title(SPLIT_NAMES[split], fontsize=11, loc='left')
    axes[0].set_ylabel('EER (%)')
    axes[0].set_ylim(bottom=0)
    axes[1].legend(frameon=False, fontsize=9, loc='best')
    fig.tight_layout()
    fig.savefig(out / 'eer_by_condition.png', dpi=200)
    plt.close(fig)
    # Paired differences from the matched baseline, same y-axis for both test sets.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, split in zip(axes, ('clean_test', 'replay_test')):
        values = {c: [next(d['delta_pp'] for d in deltas if (d['condition'], d['seed'], d['split'], d['metric'])
                           == (c, s, split, 'eer')) for s in seeds] for c in AUGMENTED}
        ax.axhline(0, color=NEUTRAL, linewidth=1)
        seed_strip(ax, values, seeds, AUGMENTED)
        ax.set_title(SPLIT_NAMES[split], fontsize=11, loc='left')
    axes[0].set_ylabel('ΔEER vs matched baseline (pp)\nbelow 0 = augmentation helped')
    axes[1].legend(frameon=False, fontsize=9, loc='best')
    fig.tight_layout()
    fig.savefig(out / 'delta_eer.png', dpi=200)
    plt.close(fig)
    # Operating point on replay: the two class-specific errors at the clean-validation cutoff.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, metric, title in zip(axes, ('fake_as_real', 'real_as_fake'),
                                 ('Fake accepted as real (FNR)', 'Real rejected as fake (FPR)')):
        seed_strip(ax, {c: [100 * by[(c, s, 'replay_test')][metric] for s in seeds] for c in CONDITIONS},
                   seeds, CONDITIONS)
        ax.set_title(f'Replay test, clean-validation cutoff: {title}', fontsize=10, loc='left')
    axes[0].set_ylabel('Error rate (%)')
    axes[0].set_ylim(-2, 102)
    axes[1].legend(frameon=False, fontsize=9, loc='best')
    fig.tight_layout()
    fig.savefig(out / 'replay_operating_point.png', dpi=200)
    plt.close(fig)


def run_results(runs_dir, seeds, out):
    out.mkdir(parents=True, exist_ok=True)
    rows = load_metrics(runs_dir, seeds)
    deltas = paired_deltas(rows)
    summary = summarize(deltas, seeds)
    write_csv(out / 'metrics_long.csv', rows)
    write_csv(out / 'paired_deltas.csv', deltas)
    write_csv(out / 'summary.csv', summary)
    (out / 'results_tables.md').write_text(markdown_tables(rows, summary, seeds))
    results_figures(rows, deltas, seeds, out)
    print(f'Wrote {out}: metrics_long.csv, paired_deltas.csv, summary.csv, results_tables.md, 3 figures')


# ---------------------------------------------------------------- signals

NPERSEG = 1024  # 15.6 Hz resolution, as in the feature-choice EDA
EPS = 1e-12
SHORTCUT_MEASURES = ('rms_dbfs', 'peak_dbfs', 'trailing_silence_ms', 'bandwidth99_hz',
                     'energy_above_4khz', 'energy_above_7500hz_db', 'dc_offset')


def shape_db(x):
    """Level-normalized Welch spectrum in dB: each clip's PSD divided by its total power.

    Removing broadband level isolates spectral shape; level is reported separately as RMS.
    """
    from scipy import signal
    f, p = signal.welch(np.asarray(x, dtype=np.float64), 16000, nperseg=NPERSEG)
    return f, 10 * np.log10(p / max(p.sum(), EPS) + EPS)


def rms_db(x):
    return float(20 * np.log10(max(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)), 1e-12)))


def choose_clips(train_rows, per_class):
    rng = np.random.default_rng(ANALYSIS_SEED)
    chosen = []
    for label in ('0', '1'):
        pool = [r for r in train_rows if r['label'] == label]
        chosen += [pool[i] for i in sorted(rng.choice(len(pool), per_class, replace=False))]
    return chosen


def run_signals(data_root, per_class, out):
    from sklearn.metrics import roc_auc_score
    from acoustic_deepfake_robustness.assets import load_asset_pools
    from acoustic_deepfake_robustness.augmentations import augment_from_pools
    from acoustic_deepfake_robustness.data import prepare_audio
    from acoustic_deepfake_robustness.train import read_manifest
    from scripts.audit_dataset import measures

    out.mkdir(parents=True, exist_ok=True)
    rate = CONFIG['audio']['sample_rate_hz']
    rirs, noises = load_asset_pools(Path('manifests/augmentation_assets.csv'), data_root)
    clips = choose_clips(read_manifest('manifests/train.csv'), per_class)
    labels = np.array([int(r['label']) for r in clips])

    # Test sets: valid (non-padded) part only, so replay repeat padding does not enter.
    test = {}
    for split in ('clean_test', 'replay_test'):
        shapes, levels, ys = [], [], []
        for row in read_manifest(f'manifests/{split}.csv'):
            audio = prepare_audio(data_root / row['path'], expected_sha256=row['audio_sha256'])
            source = audio.waveform[:audio.valid_samples] / audio.gain
            freqs, s = shape_db(source)
            shapes.append(s); levels.append(rms_db(source)); ys.append(int(row['label']))
        test[split] = (np.array(shapes), np.array(levels), np.array(ys))

    # Training clips, clean and with each augmentation forced on (one fixed parameter stream per condition).
    waves = {'clean': []}
    for row in clips:
        audio = prepare_audio(data_root / row['path'], expected_sha256=row['audio_sha256'])
        waves['clean'].append((audio.waveform, audio.valid_samples))
    log = []
    for index, condition in enumerate(AUGMENTED):
        rng = np.random.default_rng(np.random.SeedSequence([ANALYSIS_SEED, index]))
        waves[condition] = []
        for row, (x, valid) in zip(clips, waves['clean']):
            y, info = augment_from_pools(x, rate, valid, condition, True, rng, rirs=rirs, noises=noises)
            waves[condition].append((y, valid))
            log.append({'path': row['path'], **info})
        print(f'augmented {len(clips)} clips: {condition}', flush=True)
    shapes = {k: np.array([shape_db(x)[1] for x, _ in v]) for k, v in waves.items()}
    levels = {k: np.array([rms_db(x) for x, _ in v]) for k, v in waves.items()}

    # Spectral-shift curves.
    curves, level_rows = [], []
    for label, name in ((0, 'real'), (1, 'fake')):
        clean_ref = np.median(test['clean_test'][0][test['clean_test'][2] == label], axis=0)
        replay = test['replay_test'][0][test['replay_test'][2] == label] - clean_ref
        entries = [('replay_vs_clean_test_unpaired', replay)]
        entries += [(f'{c}_vs_clean_train_paired', (shapes[c] - shapes['clean'])[labels == label]) for c in AUGMENTED]
        for kind, diff in entries:
            q25, med, q75 = np.percentile(diff, [25, 50, 75], axis=0)
            curves += [{'label': name, 'comparison': kind, 'frequency_hz': float(f), 'median_db': float(m),
                        'q25_db': float(a), 'q75_db': float(b)} for f, m, a, b in zip(freqs, med, q25, q75)]
        rl, cl = test['replay_test'][1][test['replay_test'][2] == label], test['clean_test'][1][test['clean_test'][2] == label]
        level_rows.append({'label': name, 'comparison': 'replay_vs_clean_test_unpaired',
                           'median_rms_change_db': float(np.median(rl) - np.median(cl))})
        level_rows += [{'label': name, 'comparison': f'{c}_vs_clean_train_paired',
                        'median_rms_change_db': float(np.median((levels[c] - levels['clean'])[labels == label]))}
                       for c in AUGMENTED]
    write_csv(out / 'spectral_shift.csv', curves)
    write_csv(out / 'level_change.csv', level_rows)
    spectral_figure(curves, out / 'spectral_shift.png')

    # Shortcut measures on the same clips: clean and after each augmentation.
    audited = {}
    with open('reports/audit/shortcut_auc.csv', newline='') as stream:
        for r in csv.DictReader(stream):
            audited[(r['split'], r['measure'])] = r['auc_fake_positive']
    auc_rows = []
    for key, items in waves.items():
        values = [measures(x, valid, 1.0, 0, 0) for x, valid in items]
        for m in SHORTCUT_MEASURES:
            v = np.array([d[m] for d in values])
            auc = float(roc_auc_score(labels, v)) if np.ptp(v) > 0 else float('nan')
            auc_rows.append({'measure': m, 'signal': key, 'auc_fake_positive': auc})
    table = []
    for m in SHORTCUT_MEASURES:
        row = {'measure': m}
        for r in auc_rows:
            if r['measure'] == m:
                row[f"{r['signal']}_train_subset"] = r['auc_fake_positive']
        row['audited_train_all'] = audited.get(('train', m), '')
        row['audited_replay_test'] = audited.get(('replay_test', m), '')
        table.append(row)
    write_csv(out / 'shortcut_after_augmentation.csv', table)
    write_csv(out / 'augmentation_parameters.csv', normalize_log(log))
    lines = ['# Shortcut measures after augmentation (generated by `scripts/analyze.py signals`)', '',
             f'Fake-positive single-measure ROC-AUC on {len(clips)} training clips ({per_class} per class, '
             f'seed {ANALYSIS_SEED}), clean and with each augmentation applied to every clip. Training applies '
             'augmentation to only half of the clips per epoch. Last two columns: the shortcut audit on all 4,000 '
             'training clips and on the replay test set. AUC far from 0.5 means the measure alone separates the classes.', '',
             '| Measure | clean | ' + ' | '.join(AUGMENTED) + ' | audited train | audited replay |',
             '|---|' + '---:|' * (len(AUGMENTED) + 3)]
    fmt = lambda v: '' if v in ('', None) else ('n/a' if np.isnan(float(v)) else f'{float(v):.3f}')
    for row in table:
        lines.append(f"| {row['measure']} | {fmt(row['clean_train_subset'])} | "
                     + ' | '.join(fmt(row[f'{c}_train_subset']) for c in AUGMENTED)
                     + f" | {fmt(row['audited_train_all'])} | {fmt(row['audited_replay_test'])} |")
    (out / 'shortcut_after_augmentation.md').write_text('\n'.join(lines) + '\n')
    (out / 'signals_provenance.json').write_text(json.dumps({
        'analysis_seed': ANALYSIS_SEED, 'clips_per_class': per_class,
        'train_clips': [r['path'] for r in clips], 'welch_nperseg': NPERSEG,
        'level_normalization': 'each clip PSD divided by its total power before dB; RMS change reported separately',
        'test_sets': 'all clips, non-padded part, before the peak ceiling; replay vs clean is unpaired',
        'codec': 'online FFmpeg/libopus for codec and full (equivalent to the cached variants within float32 rounding)',
        'clean_test_clips': int(len(test['clean_test'][2])), 'replay_test_clips': int(len(test['replay_test'][2])),
    }, indent=2) + '\n')
    print(f'Wrote {out}')


def normalize_log(log):
    keys = sorted({k for r in log for k in r})
    return [{k: r.get(k, '') for k in keys} for r in log]


def spectral_figure(curves, path):
    fig, axes = plt.subplots(2, len(AUGMENTED), figsize=(16, 6.5), sharex=True, sharey=True)
    for row, label in enumerate(('real', 'fake')):
        get = lambda kind: [c for c in curves if c['label'] == label and c['comparison'] == kind]
        replay = get('replay_vs_clean_test_unpaired')
        f = np.array([c['frequency_hz'] for c in replay]) / 1000
        for col, condition in enumerate(AUGMENTED):
            ax = axes[row, col]
            aug = get(f'{condition}_vs_clean_train_paired')
            ax.axhline(0, color=NEUTRAL, linewidth=0.8)
            ax.fill_between(f, [c['q25_db'] for c in replay], [c['q75_db'] for c in replay], color=NEUTRAL, alpha=0.25, linewidth=0)
            ax.plot(f, [c['median_db'] for c in replay], color=NEUTRAL, linewidth=2, label='replay vs clean test (unpaired)')
            ax.fill_between(f, [c['q25_db'] for c in aug], [c['q75_db'] for c in aug], color=SEED_COLORS[0], alpha=0.2, linewidth=0)
            ax.plot(f, [c['median_db'] for c in aug], color=SEED_COLORS[0], linewidth=2, label='augmented vs clean train (paired)')
            style(ax)
            if row == 0:
                ax.set_title(condition, fontsize=11, loc='left')
            if col == 0:
                ax.set_ylabel(f'{label}: level-normalized\nPSD ratio (dB)')
            if row == 1:
                ax.set_xlabel('Frequency (kHz)')
    axes[0, 0].set_ylim(-40, 40)
    axes[0, 0].set_xlim(0, 8)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc='upper center', ncol=2, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    results = sub.add_parser('results', help='Tables and figures from saved metrics')
    results.add_argument('--runs', type=Path, default=Path('runs'))
    results.add_argument('--seeds', type=int, nargs='+', default=CONFIG['training']['seeds'])
    results.add_argument('--output', type=Path, default=Path('reports/results'))
    signals = sub.add_parser('signals', help='Spectral shift and post-training shortcut check')
    signals.add_argument('--data-root', type=Path, default=Path('data'))
    signals.add_argument('--clips-per-class', type=int, default=100)
    signals.add_argument('--output', type=Path, default=Path('reports/signals'))
    args = parser.parse_args()
    if args.command == 'results':
        run_results(args.runs, args.seeds, args.output)
    else:
        run_signals(args.data_root, args.clips_per_class, args.output)


if __name__ == '__main__':
    main()
