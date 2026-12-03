"""Train every condition and seed at the protocol freeze, skipping finished runs.

Each run is a separate `python -m acoustic_deepfake_robustness.train` process, so
runs share nothing in memory. Before starting, the freeze tag is checked against
HEAD and every existing run folder is classified:

- complete: all epochs, both checkpoints, trained at this freeze tag -> skipped;
- incomplete (e.g. interrupted) or trained at another tag -> the script stops and
  names the folder. It never deletes or overwrites runs; move the folder aside
  yourself (e.g. into archive/) and start again.

After training, scripts/verify_runs.py checks all runs (disable with --no-verify).
Never reads held-out audio.

Post-hoc exploratory controls use their own freeze record and runs folder, e.g.
  --freeze-record reports/exploratory/protocol_freeze.json --runs runs/exploratory
  --conditions synthetic_room full_without_noise
Their verification also checks each seed's gates against the main baseline logs.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

from acoustic_deepfake_robustness.augmentations import EXPLORATORY_CONDITIONS, MAIN_CONDITIONS
from acoustic_deepfake_robustness.config import CONFIG
from acoustic_deepfake_robustness.train import verify_freeze

CONDITIONS = MAIN_CONDITIONS
FRONT_END_CONDITIONS = ('baseline_fmax7k', 'baseline_level_norm')
MAIN_RUNS = Path('runs')


def run_status(run: Path, freeze_tag: str, epochs: int) -> str:
    """'missing', 'complete', 'incomplete' or 'other_freeze' for one run folder."""
    if not run.exists():
        return 'missing'
    try:
        env = json.loads((run / 'environment.json').read_text())
        history = json.loads((run / 'history.json').read_text())
        last = torch.load(run / 'last_checkpoint.pt', weights_only=True)
    except (OSError, ValueError, RuntimeError):
        return 'incomplete'
    if env.get('freeze_tag') != freeze_tag:
        return 'other_freeze'
    finished = (len(history) == epochs and last.get('epoch') == epochs
                and (run / 'checkpoint.pt').exists())
    return 'complete' if finished else 'incomplete'


def plan(runs_dir, seeds, conditions, freeze_tag, epochs):
    todo, done, blocked = [], [], []
    for seed in seeds:
        for condition in conditions:
            run = runs_dir / f'{condition}_seed{seed}'
            status = run_status(run, freeze_tag, epochs)
            if status == 'missing':
                todo.append((seed, condition, run))
            elif status == 'complete':
                done.append(run)
            else:
                blocked.append((run, status))
    return todo, done, blocked


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--freeze-tag', default=None,
                        help='Defaults to the current tag in --freeze-record')
    parser.add_argument('--freeze-record', type=Path, default=Path('reports/pipeline/protocol_freeze.json'))
    parser.add_argument('--seeds', type=int, nargs='+', default=CONFIG['training']['seeds'])
    parser.add_argument('--conditions', nargs='+', choices=[*MAIN_CONDITIONS, *EXPLORATORY_CONDITIONS],
                        default=list(CONDITIONS))
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--cache', type=Path, default=Path('data/codec_cache'))
    parser.add_argument('--normalization', type=Path, default=Path('runs/normalization_v3.json'))
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--wandb-project', help='Opt-in W&B logging, passed to every run')
    parser.add_argument('--dry-run', action='store_true', help='Only show what would run')
    parser.add_argument('--no-verify', action='store_true', help='Skip scripts/verify_runs.py at the end')
    parser.add_argument('--verification-output', type=Path,
                        help='Run verification report (default: the main or exploratory report path)')
    args = parser.parse_args()

    exploratory = set(args.conditions) & set(EXPLORATORY_CONDITIONS)
    if exploratory and (set(args.conditions) & set(MAIN_CONDITIONS) or args.runs.resolve() == MAIN_RUNS.resolve()):
        parser.error('exploratory conditions run alone, into their own --runs folder (e.g. runs/exploratory)')
    tag = args.freeze_tag or json.loads(args.freeze_record.read_text())['current']['tag']
    verify_freeze(tag)  # fail fast instead of at the first run
    epochs = CONFIG['training']['epochs']
    todo, done, blocked = plan(args.runs, args.seeds, args.conditions, tag, epochs)
    print(f'Freeze {tag}: {len(done)} complete, {len(todo)} to run, {len(blocked)} blocked')
    for run in done:
        print(f'  skip     {run}')
    for _, _, run in todo:
        print(f'  pending  {run}')
    if blocked:
        for run, status in blocked:
            print(f'  BLOCKED  {run} ({status}): move it aside, e.g. into archive/, then rerun')
        sys.exit(1)
    if args.dry_run:
        return

    for index, (seed, condition, run) in enumerate(todo, 1):
        print(f'[{index}/{len(todo)}] {condition} seed {seed} -> {run}', flush=True)
        # Follow-up baselines with their own input front end use their own normalization file,
        # fitted beforehand with `train fit-normalization --condition ...` into the runs folder.
        normalization = (args.runs / f'normalization_{condition}.json' if condition in FRONT_END_CONDITIONS
                         else args.normalization)
        command = [sys.executable, '-m', 'acoustic_deepfake_robustness.train', 'train',
                   '--data-root', str(args.data_root), '--normalization', str(normalization),
                   '--condition', condition, '--seed', str(seed), '--output', str(run),
                   '--freeze-tag', tag]
        if condition == 'codec':
            command += ['--cache', str(args.cache)]
        if args.wandb_project:
            command += ['--wandb-project', args.wandb_project]
        start = time.perf_counter()
        result = subprocess.run(command)
        if result.returncode != 0:
            sys.exit(f'Training failed for {run} (exit {result.returncode}); its folder is incomplete. '
                     'Move it aside before rerunning.')
        if run_status(run, tag, epochs) != 'complete':
            sys.exit(f'{run} finished but is not complete; stopping.')
        print(f'  done in {(time.perf_counter() - start) / 60:.1f} min', flush=True)

    if not args.no_verify:
        command = [sys.executable, 'scripts/verify_runs.py', '--runs', str(args.runs),
                   '--data-root', str(args.data_root), '--freeze-record', str(args.freeze_record)]
        if exploratory:
            command += ['--reference-runs', str(MAIN_RUNS), '--output',
                        str(args.verification_output or 'reports/exploratory/run_verification.json')]
        elif args.verification_output:
            command += ['--output', str(args.verification_output)]
        verified = subprocess.run(command)
        if verified.returncode != 0:
            sys.exit('Run verification failed; see the run verification report')


if __name__ == '__main__':
    main()
