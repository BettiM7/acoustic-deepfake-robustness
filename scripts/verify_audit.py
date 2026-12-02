"""Verify saved inventory, manifest and shortcut-audit summaries without rereading raw audio."""
import csv
import hashlib
import json
from pathlib import Path

from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ('train', 'validation', 'clean_test', 'replay_test')


def read_csv(path):
    with path.open(newline='') as file:
        return list(csv.DictReader(file))


def main():
    reports, manifests = ROOT / 'reports', ROOT / 'manifests'
    if (reports / 'AUDIT_RERUN_REQUIRED.md').exists():
        raise RuntimeError('Audit outputs are stale; rerun scripts/audit_dataset.py first.')
    selection = json.loads((manifests / 'selection.json').read_text())
    inventory_path = reports / 'inventory' / 'inventory.csv'
    assert hashlib.sha256(inventory_path.read_bytes()).hexdigest() == selection['inventory_sha256']
    inventory = read_csv(inventory_path)
    assert not any(row['error'] for row in inventory)
    assert all(row['audio_sha256'] for row in inventory)
    assert len({r['audio_sha256'] for r in inventory}) == len(inventory)
    inventory_keys = {(r['split'], '1' if r['label'] == 'fake' else '0', r['path'], r['audio_sha256']) for r in inventory}
    manifest_keys = set()
    for split in SPLITS:
        path = manifests / f'{split}.csv'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == selection['manifest_sha256'][path.name]
        for row in read_csv(path):
            assert row['source_split'] == split
            key = (split, row['label'], row['path'], row['audio_sha256'])
            assert key in inventory_keys and key not in manifest_keys
            manifest_keys.add(key)
    rows = read_csv(reports / 'audit' / 'shortcut_per_clip.csv')
    audit_keys = [(r['split'], r['label'], r['path']) for r in rows]
    assert len(audit_keys) == len(set(audit_keys))
    assert set(audit_keys) == {(split, label, path) for split, label, path, _ in manifest_keys}
    summary = json.loads((reports / 'audit' / 'preprocessing_summary.json').read_text())
    for group, expected in summary.items():
        split, label = group.split('/')
        group_rows = [r for r in rows if r['split'] == split and r['label'] == label]
        attenuation = [float(r['ceiling_gain_db']) for r in group_rows if int(r['attenuated'])]
        actual = {'clips': len(group_rows), 'padded_clips': sum(int(r['padded_samples']) > 0 for r in group_rows),
                  'padded_samples': sum(int(r['padded_samples']) for r in group_rows),
                  'attenuated_clips': sum(int(r['attenuated']) for r in group_rows),
                  'max_attenuation_db': round(-min(attenuation), 4) if attenuation else 0.0,
                  'clips_with_rail_samples': sum(int(r['rail_samples']) > 0 for r in group_rows),
                  'clips_with_clipping': sum(int(r['clipped_samples']) > 0 for r in group_rows)}
        assert actual == expected, (group, actual, expected)
    auc_rows = read_csv(reports / 'audit' / 'shortcut_auc.csv')
    for auc in auc_rows:
        subset = [r for r in rows if r['split'] == auc['split']]
        value = roc_auc_score([int(r['label']) for r in subset], [float(r[auc['measure']]) for r in subset])
        assert abs(value - float(auc['auc_fake_positive'])) < 1e-12
        assert (value > .7 or value < .3) == (auc['possible_shortcut'] == 'True')
        assert ((.6 <= value <= .7) or (.3 <= value <= .4)) == (auc['near_threshold'] == 'True')
        assert (len({r[auc['measure']] for r in subset}) == 1) == (auc['constant'] == 'True')
    print(f'Verified {len(inventory)} inventory entries, {len(rows)} manifest/audit rows, '
          f'{len(summary)} preprocessing groups, and {len(auc_rows)} AUC values.')
    print('This checks saved records, not raw-audio hashes or DSP computations.')


if __name__ == '__main__':
    main()
