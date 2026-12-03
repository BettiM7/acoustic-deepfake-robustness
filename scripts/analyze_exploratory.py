"""Results of the post-hoc exploratory training conditions (reports/exploratory_analysis_plan.md, C).

Reads saved metrics only: main runs from runs/ and exploratory runs from runs/exploratory/
(selected checkpoint = lowest clean-validation loss). Writes reports/exploratory/results/:
- metrics_long.csv     every run x split (validation, clean test, replay test) x metric;
- paired_deltas.csv    per-seed differences for each predeclared comparison, in pp;
- results.md           tables with every seed and the sign-agreement rule;
- delta_eer.png (+ delta_eer.csv)  per-seed ΔEER dots, clean and replay on the same y-axis.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import METRICS, SPLIT_NAMES, seed_strip, write_csv  # noqa: E402
from acoustic_deepfake_robustness.config import CONFIG  # noqa: E402

MAIN = ('baseline', 'room', 'noise', 'full')
EXPLORATORY = ('synthetic_room', 'full_without_noise', 'noise_lowpass')
# (condition, reference) pairs fixed in the exploratory analysis plan.
COMPARISONS = (('synthetic_room', 'room'), ('synthetic_room', 'baseline'),
               ('full_without_noise', 'full'), ('full_without_noise', 'room'),
               ('full_without_noise', 'baseline'), ('noise_lowpass', 'noise'),
               ('noise_lowpass', 'baseline'))
SPLITS = ('validation', 'clean_test', 'replay_test')


def run_dir(condition, seed, main_runs, exploratory_runs):
    return (exploratory_runs if condition in EXPLORATORY else main_runs) / f'{condition}_seed{seed}'


def load(main_runs, exploratory_runs, seeds):
    rows = []
    for condition in (*MAIN, *EXPLORATORY):
        for seed in seeds:
            run = run_dir(condition, seed, main_runs, exploratory_runs)
            files = {'validation': run / 'validation_metrics.json',
                     'clean_test': run / 'heldout' / 'selected_clean_test' / 'metrics.json',
                     'replay_test': run / 'heldout' / 'selected_replay_test' / 'metrics.json'}
            for split, path in files.items():
                m = json.loads(path.read_text())
                rows.append({'condition': condition, 'seed': seed, 'split': split,
                             'exploratory': condition in EXPLORATORY, **{k: m[k] for k in (*METRICS, 'cutoff')}})
    return rows


def direction(values):
    signs = {np.sign(round(v, 9)) for v in values}
    return 'consistent decrease' if signs == {-1} else 'consistent increase' if signs == {1} else 'mixed'


def paired(rows, seeds):
    by = {(r['condition'], r['seed'], r['split']): r for r in rows}
    out = []
    for condition, reference in COMPARISONS:
        for split in ('clean_test', 'replay_test'):
            for metric in METRICS:
                for seed in seeds:
                    out.append({'condition': condition, 'reference': reference, 'split': split, 'metric': metric,
                                'seed': seed, 'delta_pp': 100 * (by[(condition, seed, split)][metric]
                                                                 - by[(reference, seed, split)][metric])})
    return out


def tables(rows, deltas, seeds):
    by = {(r['condition'], r['seed'], r['split']): r for r in rows}
    lines = ['# Exploratory training conditions (post hoc)', '',
             'Selected checkpoint (lowest clean-validation loss). Fake is the positive class. Δ is the paired',
             'per-seed difference in percentage points; *consistent* only if all three seeds agree in sign.',
             'No significance is claimed. These runs were designed after the held-out sets had been scored.', '',
             '## Mean over seeds', '',
             '| Condition | Clean val. EER | Clean test EER | Clean test AUC | Replay EER | Replay AUC | '
             'Replay bal. acc. | Replay fake-as-real | Replay real-as-fake |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for c in (*MAIN, *EXPLORATORY):
        m = lambda split, k: 100 * np.mean([by[(c, s, split)][k] for s in seeds])
        lines.append(f"| {c}{' (exploratory)' if c in EXPLORATORY else ''} | {m('validation', 'eer'):.1f} | "
                     f"{m('clean_test', 'eer'):.1f} | {m('clean_test', 'roc_auc'):.1f} | {m('replay_test', 'eer'):.1f} | "
                     f"{m('replay_test', 'roc_auc'):.1f} | {m('replay_test', 'balanced_accuracy'):.1f} | "
                     f"{m('replay_test', 'fake_as_real'):.1f} | {m('replay_test', 'real_as_fake'):.1f} |")
    lines += ['', '## Per-seed EER (%)', '', '| Condition | Split | ' + ' | '.join(f'seed {s}' for s in seeds) + ' |',
              '|---|---|' + '---:|' * len(seeds)]
    for c in (*MAIN, *EXPLORATORY):
        for split in SPLITS:
            lines.append(f'| {c} | {split} | ' + ' | '.join(f"{100 * by[(c, s, split)]['eer']:.1f}" for s in seeds) + ' |')
    lines += ['', '## Predeclared paired comparisons', '',
              '| Condition − reference | Split | ΔEER per seed (pp) | mean | direction | ΔAUC per seed (pp) |',
              '|---|---|---|---:|---|---|']
    for condition, reference in COMPARISONS:
        for split in ('clean_test', 'replay_test'):
            get = lambda metric: [d['delta_pp'] for d in deltas if (d['condition'], d['reference'], d['split'],
                                                                    d['metric']) == (condition, reference, split, metric)]
            eer, auc = get('eer'), get('roc_auc')
            lines.append(f"| {condition} − {reference} | {split} | {', '.join(f'{v:+.1f}' for v in eer)} | "
                         f"{np.mean(eer):+.1f} | {direction(eer)} | {', '.join(f'{v:+.1f}' for v in auc)} |")
    return '\n'.join(lines) + '\n'


def figure(deltas, seeds, out):
    short = {'synthetic_room': 'synthetic room', 'full_without_noise': 'full w/o noise',
             'noise_lowpass': 'noise 7k LP'}
    labels = [f'{short.get(c, c)}\nvs {r}' for c, r in COMPARISONS]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.4), sharey=True)
    plotted = []
    for ax, split in zip(axes, ('clean_test', 'replay_test')):
        values = {}
        for (c, r), label in zip(COMPARISONS, labels):
            values[label] = [next(d['delta_pp'] for d in deltas if (d['condition'], d['reference'], d['split'],
                                                                     d['metric'], d['seed']) == (c, r, split, 'eer', s))
                             for s in seeds]
            plotted += [{'comparison': f'{c} - {r}', 'split': split, 'seed': s, 'delta_eer_pp': v}
                        for s, v in zip(seeds, values[label])]
        seed_strip(ax, values, seeds, labels)
        ax.axhline(0, color='#8c8c8c', linewidth=1)
        ax.set_title(SPLIT_NAMES[split], fontsize=11, loc='left')
        ax.tick_params(axis='x', labelsize=8)
    axes[0].set_ylabel('ΔEER (pp, negative = better)')
    axes[1].legend(frameon=False, fontsize=9, loc='best')
    fig.suptitle('Exploratory conditions (post hoc): paired per-seed ΔEER', fontsize=11, x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(out / 'delta_eer.png', dpi=200)
    plt.close(fig)
    write_csv(out / 'delta_eer.csv', plotted)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--exploratory-runs', type=Path, default=Path('runs/exploratory'))
    parser.add_argument('--seeds', type=int, nargs='+', default=CONFIG['training']['seeds'])
    parser.add_argument('--output', type=Path, default=Path('reports/exploratory/results'))
    args = parser.parse_args()
    verification = json.loads(Path('reports/exploratory/score_verification.json').read_text())
    if not verification.get('all_passed'):
        raise SystemExit('reports/exploratory/score_verification.json did not pass')
    rows = load(args.runs, args.exploratory_runs, args.seeds)
    deltas = paired(rows, args.seeds)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'metrics_long.csv', rows)
    write_csv(args.output / 'paired_deltas.csv', deltas)
    (args.output / 'results.md').write_text(tables(rows, deltas, args.seeds))
    figure(deltas, args.seeds, args.output)
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
