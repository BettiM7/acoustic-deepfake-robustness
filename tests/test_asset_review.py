import csv
import hashlib
from pathlib import Path

import pytest

from scripts.finalize_augmentation_assets import prepare_rows


def test_manifest_requires_completed_review_and_unchanged_assets(tmp_path):
    root = tmp_path / 'data'
    root.mkdir()
    rows = []
    for kind, count in [('rir', 16), ('noise', 37)]:
        for i in range(count):
            name = f'{kind}-{i}.wav'
            content = name.encode()
            (root / name).write_bytes(content)
            rows.append({'kind': kind, 'path': name, 'sha256': hashlib.sha256(content).hexdigest(), 'review': 'provisional'})
    candidates = tmp_path / 'assets.csv'
    with candidates.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    checklist = tmp_path / 'review.md'
    checklist.write_text(''.join(f'- [ ] `data/noise-{i}.wav`\n' for i in range(37)))
    with pytest.raises(ValueError, match='listened to'):
        prepare_rows(candidates, checklist, root)
    checklist.write_text(checklist.read_text().replace('[ ]', '[x]'))
    approved = prepare_rows(candidates, checklist, root)
    assert sum(r['review'] == 'speech-free (listener review)' for r in approved) == 37
    (root / 'noise-0.wav').write_bytes(b'changed')
    with pytest.raises(ValueError, match='differs'):
        prepare_rows(candidates, checklist, root)
