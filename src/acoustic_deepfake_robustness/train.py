"""Train one condition; held-out scoring is intentionally a separate operation."""
import argparse
from contextlib import ExitStack
import csv
import hashlib
import json
import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np
import scipy
import soundfile
import torch
from torch import nn
from tqdm import tqdm

from .assets import load_asset_pools
from .augmentations import (EXPLORATORY_CONDITIONS, MAIN_CONDITIONS, STAGES, augment_from_pools,
                            epoch_gates, parameter_rng)
from .codec_cache import codec_loader, ffmpeg_build
from .config import AUDIO, CONFIG, CONFIG_PATH, config_digest, feature_config_digest
from .data import prepare_audio
from .evaluate import metrics, validation_cutoff
from .features import LogMel, fit_normalization
from .model import SpeechCNN


def read_manifest(path):
    with Path(path).open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(row['label'] not in ('0', '1') for row in rows):
        raise ValueError(f'Invalid manifest: {path}')
    if len({row['path'] for row in rows}) != len(rows):
        raise ValueError(f'Duplicate paths in {path}')
    return rows


def check_overlap(*manifests):
    """Reject known path or decoded-content overlap across supplied splits."""
    for field in ('path', 'audio_sha256'):
        seen = set()
        for rows in manifests:
            current = {row[field] for row in rows}
            if '' in current or seen.intersection(current):
                raise ValueError(f'Manifest overlap or missing identity: {field}')
            seen.update(current)


def epoch_examples(rows, root, condition, seed, epoch, rirs=(), noises=(), cache=None, build=None, front=None):
    """Yield ordered clips, preserving labels and a shared per-position gate.

    front: optional input front end of a follow-up baseline (per-clip level normalization),
    applied after augmentation, exactly as at validation and test time."""
    order = np.random.default_rng(np.random.SeedSequence([seed, epoch, 0x4f524445])).permutation(len(rows))
    gates = epoch_gates(seed, epoch, len(rows))
    rng = parameter_rng(seed, epoch)
    for position, idx in enumerate(order):
        row = rows[int(idx)]
        audio = prepare_audio(root / row['path'], expected_sha256=row['audio_sha256'])
        loader = codec_loader(cache, row['path'], build) if condition == 'codec' else None
        wave, info = augment_from_pools(audio.waveform, AUDIO['sample_rate_hz'], audio.valid_samples, condition,
                                         bool(gates[position]), rng, rirs=rirs, noises=noises,
                                         codec_loader=loader)
        if front:
            from .exploratory import apply_front_end
            wave = apply_front_end(wave, audio.valid_samples, front)
        yield row, wave, bool(gates[position]), info


def batches(examples, size):
    batch = []
    for example in examples:
        batch.append(example)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def model_inputs(rows, root, front=None):
    """Prepared waveforms of manifest rows, through the condition's front end (if any)."""
    waves = []
    for r in rows:
        audio = prepare_audio(root / r['path'], expected_sha256=r['audio_sha256'])
        wave = audio.waveform
        if front:
            from .exploratory import apply_front_end
            wave = apply_front_end(wave, audio.valid_samples, front)
        waves.append(wave)
    return np.stack(waves).astype('float32')


def feature_for(front=None):
    return LogMel(max_hz=(front or {}).get('max_hz'))


def clean_scores(model, feature, rows, root, norm, batch_size, front=None):
    model.eval()
    scores, labels = [], []
    with torch.no_grad():
        for chunk in batches(rows, batch_size):
            waves = torch.from_numpy(model_inputs(chunk, root, front))
            x = ((feature(waves) - norm['mean']) / norm['std']).unsqueeze(1)
            scores.extend(model(x).tolist())
            labels.extend(int(r['label']) for r in chunk)
    return labels, scores


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


REPO_ROOT = CONFIG_PATH.parents[1]


def _command(args):
    try:
        return subprocess.run(args, capture_output=True, text=True, check=True, cwd=REPO_ROOT).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def cpu_model():
    """Readable CPU name; platform.processor() only reports e.g. 'arm' on macOS."""
    if platform.system() == 'Darwin':
        name = _command(['sysctl', '-n', 'machdep.cpu.brand_string'])
        if name:
            return name
    cpuinfo = Path('/proc/cpuinfo')
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    return platform.processor() or 'unknown'


# Everything that can change what a training or scoring run computes. Changes
# elsewhere (docs, reports, run outputs, helper scripts, tests) are recorded but
# do not make a run "dirty": run outputs alone would otherwise always do so.
PROTOCOL_PATHS = ('src', 'configs', 'manifests', 'pyproject.toml', 'uv.lock')


def _git(args, root):
    try:
        return subprocess.run(['git', *args], capture_output=True, text=True, check=True, cwd=root).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def git_state(root=None):
    """Commit, tags at HEAD, and uncommitted changes split into protocol and other paths."""
    root = Path(root or REPO_ROOT)
    commit = _git(['rev-parse', 'HEAD'], root)
    if commit is None:
        return {'git_commit': None, 'git_tags_at_head': [], 'git_dirty': None,
                'git_protocol_changes': None, 'git_other_changes': None}
    # --untracked-files=all lists individual new files, including inside new folders.
    protocol = _git(['status', '--porcelain', '--untracked-files=all', '--', *PROTOCOL_PATHS], root).splitlines()
    every = _git(['status', '--porcelain', '--untracked-files=all'], root).splitlines()
    return {'git_commit': commit.strip(),
            'git_tags_at_head': _git(['tag', '--points-at', 'HEAD'], root).split(),
            'git_dirty': bool(protocol),
            'git_protocol_changes': [line[3:] for line in protocol],
            'git_other_changes': len(set(every) - set(protocol))}


def verify_freeze(tag, root=None):
    """Raise unless `tag` points at HEAD and no protocol file differs from it."""
    root = Path(root or REPO_ROOT)
    tagged = _git(['rev-list', '-n', '1', tag], root)
    if tagged is None:
        raise RuntimeError(f'Freeze tag not found: {tag}')
    state = git_state(root)
    problems = []
    if tagged.strip() != state['git_commit']:
        problems.append(f'{tag} points at {tagged.strip()[:12]}, HEAD is {str(state["git_commit"])[:12]}')
    if state['git_dirty']:
        problems.append('uncommitted protocol changes: ' + ', '.join(state['git_protocol_changes']))
    if problems:
        raise RuntimeError('Not at the frozen protocol: ' + '; '.join(problems))
    return {'freeze_tag': tag, 'freeze_commit': tagged.strip()}


def environment_info():
    """Software, hardware and code-revision identity for a run or measurement.

    git_dirty is True only when a protocol path (PROTOCOL_PATHS) has uncommitted or
    untracked changes; the number of other changed paths is recorded separately.
    """
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'cpu': cpu_model(), 'torch': torch.__version__, 'numpy': np.__version__,
            'scipy': scipy.__version__, 'soundfile': soundfile.__version__,
            'torch_threads': torch.get_num_threads(), **git_state(),
            'uv_lock_sha256': sha256(REPO_ROOT / 'uv.lock')}


def prepare_normalization(root, train_manifest, output, condition=None):
    """Fit once on clean training audio, then reuse the saved scalar moments.

    condition is given only for a follow-up baseline with its own input front end; its
    moments are fitted on clean training clips through that front end."""
    front = None
    if condition is not None:
        from .exploratory import front_end
        front = front_end(condition)
        if front is None:
            raise ValueError('Only conditions with their own front end need their own normalization')
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError('Normalization artifact already exists')
    rows = read_manifest(train_manifest)
    if any(row.get('source_split') != 'train' for row in rows):
        raise ValueError('Normalization requires an official training-split manifest')
    def clean_training_clips():
        for row in rows:
            audio = prepare_audio(root / row['path'], expected_sha256=row['audio_sha256'])
            wave = audio.waveform
            if front:
                from .exploratory import apply_front_end
                wave = apply_front_end(wave, audio.valid_samples, front)
            yield wave, audio.valid_samples
    artifact = {'normalization': fit_normalization(clean_training_clips(), feature_for(front)),
                'train_manifest_sha256': sha256(train_manifest),
                'config_sha256': sha256(CONFIG_PATH),
                'feature_config_sha256': feature_config_digest(),
                'verified_audio_manifest': True}
    if front:
        artifact.update(condition=condition, front_end=front)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        json.dump(artifact, stream, indent=2)
    return artifact


def train(root, cache, output, condition, seed, normalization_path, manifest_dir=Path('manifests'),
          *, wandb_project=None, wandb_entity=None, freeze_tag=None):
    """Train one condition. With freeze_tag, refuse to start unless that tag is HEAD
    and no protocol file differs from it; the tag is recorded in environment.json."""
    if condition not in STAGES:
        raise ValueError('Unknown condition')
    freeze = verify_freeze(freeze_tag) if freeze_tag is not None else {'freeze_tag': None, 'freeze_commit': None}
    root, output, manifest_dir = Path(root), Path(output), Path(manifest_dir)
    if output.exists():
        raise FileExistsError('Choose a new output directory; existing runs are never overwritten')
    train_rows = read_manifest(manifest_dir / 'train.csv')
    val_rows = read_manifest(manifest_dir / 'validation.csv')
    if any(row.get('source_split') != 'train' for row in train_rows) or any(
            row.get('source_split') != 'validation' for row in val_rows):
        raise ValueError('Expected official train and validation source splits')
    check_overlap(train_rows, val_rows)
    normalization_path = Path(normalization_path)
    artifact = json.loads(normalization_path.read_text())
    if (artifact['train_manifest_sha256'] != sha256(manifest_dir / 'train.csv') or
            artifact['config_sha256'] != sha256(CONFIG_PATH) or
            artifact.get('feature_config_sha256') != feature_config_digest() or
            artifact.get('verified_audio_manifest') is not True):
        raise ValueError('Normalization does not match the training manifest and configuration')
    front = None
    if condition in EXPLORATORY_CONDITIONS:
        from .exploratory import front_end
        front = front_end(condition)
    if artifact.get('front_end') != front:
        raise ValueError('Normalization was fitted for a different input front end')
    norm = artifact['normalization']
    if not np.isfinite(norm['mean']) or not np.isfinite(norm['std']) or norm['std'] <= 0:
        raise ValueError('Invalid normalization moments')
    rirs, noises = (load_asset_pools(manifest_dir / 'augmentation_assets.csv', root)
                    if STAGES[condition] & {'room', 'noise'} else ((), ()))
    exploratory = {}
    if condition in EXPLORATORY_CONDITIONS:
        # Imported here so main-study runs do not depend on the exploratory config file.
        from .exploratory import EXPLORATORY_CONFIG_PATH, lowpass_noise_pool, pool_digest, synthetic_rir_pool
        if condition == 'synthetic_room':
            rirs, _ = synthetic_rir_pool(rirs)
        if condition == 'noise_lowpass':
            noises = lowpass_noise_pool(noises)
        exploratory = {'exploratory_config_sha256': sha256(EXPLORATORY_CONFIG_PATH),
                       'rir_pool_sha256': pool_digest(rirs) if rirs else None,
                       'noise_pool_sha256': pool_digest(noises) if noises else None}
    build = ffmpeg_build() if condition == 'codec' else None
    if condition == 'codec' and cache is None:
        raise ValueError('Codec-only training requires the precomputed cache')
    cache = Path(cache) if cache is not None else None
    output.mkdir(parents=True)
    shutil.copyfile(CONFIG_PATH, output / 'config.yaml')
    (output / 'resolved_config.json').write_text(json.dumps(CONFIG, indent=2, sort_keys=True))
    shutil.copyfile(normalization_path, output / 'normalization.json')
    identities = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in sorted(manifest_dir.glob('*.csv'))}
    saved_manifests = output / 'manifests'
    saved_manifests.mkdir()
    for path in sorted(manifest_dir.glob('*.csv')):
        shutil.copyfile(path, saved_manifests / path.name)
    config_hash = hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()
    environment = {**environment_info(), **freeze,
                   'ffmpeg': ffmpeg_build(), 'manifest_sha256': identities,
                   'seed': seed, 'condition': condition,
                   'config_sha256': config_hash,
                   'resolved_config_sha256': config_digest(CONFIG),
                   'normalization_sha256': sha256(normalization_path), **exploratory}
    (output / 'environment.json').write_text(json.dumps(environment, indent=2))
    torch.manual_seed(seed)
    model, feature = SpeechCNN(), feature_for(front)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['training']['learning_rate'])
    loss_fn = nn.BCEWithLogitsLoss()
    batch_size = CONFIG['training']['batch_size']
    history, best = [], float('inf')
    with ExitStack() as stack:
        run = None
        if wandb_project is not None:
            import wandb
            run = stack.enter_context(wandb.init(
                project=wandb_project, entity=wandb_entity,
                name=f'{condition}-seed-{seed}',
                config={'condition': condition, 'seed': seed, 'experiment': CONFIG,
                        'manifest_sha256': identities, 'config_sha256': config_hash},
                settings=wandb.Settings(console='off')))
            environment['wandb_run_id'] = run.id
            environment['wandb_project'] = wandb_project
            (output / 'environment.json').write_text(json.dumps(environment, indent=2))
        for epoch in range(CONFIG['training']['epochs']):
            model.train()
            loss_sum, count = 0., 0
            examples = epoch_examples(train_rows, root, condition, seed, epoch, rirs, noises, cache, build, front)
            log_path = output / f'augmentation_epoch_{epoch + 1:02d}.jsonl'
            progress = tqdm(batches(examples, batch_size), total=(len(train_rows) + batch_size - 1) // batch_size,
                            desc=f"{condition} seed {seed} epoch {epoch + 1}/{CONFIG['training']['epochs']}",
                            unit='batch', dynamic_ncols=True)
            for chunk in progress:
                with log_path.open('a') as log:
                    for row, _, gate, info in chunk:
                        log.write(json.dumps({'path': row['path'], 'label': int(row['label']),
                                              'gate': gate, **info}) + '\n')
                waves = torch.from_numpy(np.stack([entry[1] for entry in chunk]).astype('float32'))
                labels = torch.tensor([int(entry[0]['label']) for entry in chunk], dtype=torch.float32)
                x = ((feature(waves) - norm['mean']) / norm['std']).unsqueeze(1)
                optimizer.zero_grad()
                loss = loss_fn(model(x), labels)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(chunk)
                count += len(chunk)
                progress.set_postfix(loss=f'{loss_sum / count:.4f}')
            labels, scores = clean_scores(model, feature, val_rows, root, norm, batch_size, front=front)
            val_loss = loss_fn(torch.tensor(scores), torch.tensor(labels, dtype=torch.float32)).item()
            history.append({'epoch': epoch + 1, 'train_loss': loss_sum / count, 'validation_loss': val_loss})
            (output / 'history.json').write_text(json.dumps(history, indent=2))
            if run is not None:
                run.log({'epoch': epoch + 1, 'train_loss': loss_sum / count,
                         'validation_loss': val_loss}, step=epoch + 1)
            cutoff = validation_cutoff(labels, scores)
            state = {'model': model.state_dict(), 'normalization': norm, 'epoch': epoch + 1,
                     'validation_cutoff': cutoff, 'config_sha256': config_hash,
                     'resolved_config_sha256': config_digest(CONFIG),
                     'manifest_sha256': identities, 'front_end': front}
            # The last epoch is kept only as a descriptive side note (e.g. replay result
            # without clean-validation selection); it is never used to select anything.
            torch.save({**state, 'role': 'last_epoch_descriptive_only'}, output / 'last_checkpoint.pt')
            if val_loss < best:
                best = val_loss
                torch.save({**state, 'role': 'selected_lowest_clean_validation_loss'}, output / 'checkpoint.pt')
                (output / 'validation_metrics.json').write_text(
                    json.dumps(metrics(labels, scores, cutoff), indent=2, allow_nan=False))
                with (output / 'validation_scores.csv').open('w', newline='') as f:
                    writer = csv.writer(f); writer.writerow(['path', 'label', 'score'])
                    writer.writerows((r['path'], label, score) for r, label, score in zip(val_rows, labels, scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['fit-normalization', 'train'])
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--normalization', type=Path)
    parser.add_argument('--manifest-dir', type=Path, default=Path('manifests'))
    parser.add_argument('--condition', choices=[*MAIN_CONDITIONS, *EXPLORATORY_CONDITIONS])
    parser.add_argument('--seed', type=int)
    # fit-normalization takes --condition only for a follow-up baseline with its own front end.
    parser.add_argument('--wandb-project', help='Enable W&B logging to this project (default: disabled)')
    parser.add_argument('--wandb-entity', help='Optional W&B team or username')
    parser.add_argument('--freeze-tag', help='Protocol freeze tag that must point at HEAD (required for experiment runs)')
    parser.add_argument('--allow-unfrozen', action='store_true',
                        help='Train without a freeze tag (smoke or debugging only; recorded as freeze_tag null)')
    args = parser.parse_args()
    if args.action == 'fit-normalization':
        prepare_normalization(args.data_root, args.manifest_dir / 'train.csv', args.output, args.condition)
    else:
        if args.condition is None or args.seed is None or args.normalization is None:
            parser.error('train requires --condition, --seed and --normalization')
        if args.wandb_entity and not args.wandb_project:
            parser.error('--wandb-entity requires --wandb-project')
        if (args.freeze_tag is None) == (not args.allow_unfrozen):
            parser.error('give exactly one of --freeze-tag TAG or --allow-unfrozen')
        train(args.data_root, args.cache, args.output, args.condition, args.seed,
              args.normalization, args.manifest_dir, wandb_project=args.wandb_project,
              wandb_entity=args.wandb_entity, freeze_tag=args.freeze_tag)


if __name__ == '__main__':
    main()
