import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def test_saved_manifests_have_expected_counts_and_disjoint_audio():
    root = Path(__file__).parents[1] / 'manifests'
    metadata = json.loads((root / 'selection.json').read_text())
    seen = set()
    for split, per_label in [('train', 2000), ('validation', 500), ('clean_test', 544), ('replay_test', 408)]:
        path = root / f'{split}.csv'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata['manifest_sha256'][path.name]
        with path.open(newline='') as f:
            rows = list(csv.DictReader(f))
        assert Counter(row['label'] for row in rows) == {'0': per_label, '1': per_label}
        assert all(row['source_split'] == split for row in rows)
        for row in rows:
            assert row['audio_sha256'] not in seen
            seen.add(row['audio_sha256'])
