"""Select balanced clean examples from a completed inventory, without test scores."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

SEED = 20261127
FIELDS = ['path', 'label', 'source_split', 'audio_sha256']


def main(inventory: Path, output: Path):
    with inventory.open(newline='') as f:
        rows = list(csv.DictReader(f))
    if any(r['error'] for r in rows):
        raise ValueError('Resolve unreadable files before selecting manifests')
    for r in rows:
        if r['label'] not in ('real', 'fake') or r['split'] not in ('train', 'validation', 'clean_test', 'replay_test'):
            raise ValueError('Unexpected label or split in inventory')
    hashes = [r['audio_sha256'] for r in rows]
    if not all(hashes) or len(set(hashes)) != len(hashes):
        raise ValueError('Resolve all exact duplicate groups and document exclusions before manifest selection')
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    digests = {}
    for split, per_class in [('train', 2000), ('validation', 500), ('clean_test', None), ('replay_test', None)]:
        selected = []
        for label in ('real', 'fake'):
            candidates = sorted((r for r in rows if r['split'] == split and r['label'] == label), key=lambda r: r['path'])
            if per_class is not None:
                if len(candidates) < per_class:
                    raise ValueError(f'Insufficient {split}/{label} samples')
                candidates = rng.sample(candidates, per_class)
            selected.extend(candidates)
        selected.sort(key=lambda r: r['path'])
        path = output / f'{split}.csv'
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator='\n')
            writer.writeheader()
            writer.writerows({'path': r['path'], 'label': int(r['label'] == 'fake'), 'source_split': split,
                              'audio_sha256': r['audio_sha256']} for r in selected)
        digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (output / 'selection.json').write_text(json.dumps({'seed': SEED, 'algorithm': 'Python random.Random.sample over lexically sorted paths, in train/validation order and real/fake order; output sorted by path', 'fake_label': 1, 'inventory_sha256': hashlib.sha256(inventory.read_bytes()).hexdigest(), 'manifest_sha256': digests, 'exclusions': 'None: inventory found no identical decoded audio; underlying source overlap remains unknown.'}, indent=2) + '\n')
    (output / 'exclusions.csv').write_text('path,reason\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory', type=Path, default=Path('reports/inventory/inventory.csv'))
    p.add_argument('--output', type=Path, default=Path('manifests'))
    args = p.parse_args()
    main(args.inventory, args.output)
