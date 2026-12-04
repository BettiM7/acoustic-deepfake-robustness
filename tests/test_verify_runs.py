import csv
import hashlib
import json

import numpy as np
import soundfile as sf
import torch

from acoustic_deepfake_robustness import train as training
from acoustic_deepfake_robustness.config import CONFIG_PATH
from scripts.verify_runs import verify_run
from tests.test_model_pipeline import audio_digest

DATA_CHECKS = ('all_epochs', 'selected_is_lowest_validation_loss', 'last_is_final_epoch',
               'order_labels_gates_match_seeded_streams', 'applied_exactly_on_gated_clips',
               'condition_parameters_logged', 'codec_backend', 'validation_rows_match_manifest',
               'cutoff_rule', 'validation_metrics_recomputed', 'reload_reproduces_validation_scores')


def test_verifier_passes_matched_runs_and_catches_a_changed_gate(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    root = tmp_path / 'audio'; root.mkdir()
    manifests = tmp_path / 'manifests'; manifests.mkdir()
    rng = np.random.default_rng(5)
    for split, count in [('train', 8), ('validation', 4)]:
        rows = []
        for i in range(count):
            name = f'{split}_{i}.wav'
            sf.write(root / name, rng.normal(0, .1, 32000).astype('float32'), 16000)
            rows.append({'path': name, 'label': str(i % 2), 'audio_sha256': audio_digest(root / name), 'source_split': split})
        with (manifests / f'{split}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    monkeypatch.setitem(training.CONFIG['training'], 'epochs', 2)
    monkeypatch.setitem(training.CONFIG['training'], 'batch_size', 4)
    pools = ([('rir', np.r_[1., np.zeros(99), .3])], [('noise', rng.normal(0, .1, 40000))])
    monkeypatch.setattr(training, 'load_asset_pools', lambda manifest, root: pools)
    # Synthetic fixture: identity codec, so the test needs no FFmpeg round trip.
    monkeypatch.setattr('acoustic_deepfake_robustness.augmentations.opus_roundtrip', lambda x, rate, bitrate: x)
    norm = tmp_path / 'normalization.json'
    training.prepare_normalization(root, manifests / 'train.csv', norm)
    train_rows = training.read_manifest(manifests / 'train.csv')
    val_rows = training.read_manifest(manifests / 'validation.csv')
    digests = {}
    for condition in ('baseline', 'full'):
        run = tmp_path / condition
        training.train(root, None, run, condition, 0, norm, manifests)
        env = json.loads((run / 'environment.json').read_text())
        freeze = {'tag': None, 'config_sha256': hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest(),
                  'normalization': {'sha256': env['normalization_sha256']},
                  'manifest_sha256': env['manifest_sha256'], 'uv_lock_sha256': env['uv_lock_sha256']}
        summary, digests[condition] = verify_run(run, freeze, env['git_commit'], train_rows, val_rows, root, True)
        assert all(summary['checks'][name] for name in DATA_CHECKS), summary['checks']
    assert digests['baseline'] == digests['full']
    log = tmp_path / 'full' / 'augmentation_epoch_01.jsonl'
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    rows[0]['gate'] = not rows[0]['gate']
    log.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    summary, changed = verify_run(tmp_path / 'full', freeze, env['git_commit'], train_rows, val_rows, root, False)
    assert not summary['checks']['order_labels_gates_match_seeded_streams'] and changed != digests['baseline']


def test_missing_local_files_lists_files_git_does_not_carry(tmp_path):
    from scripts.verify_runs import LOCAL_ONLY, missing_local_files
    assert missing_local_files(tmp_path) == list(LOCAL_ONLY)
    for name in LOCAL_ONLY:
        (tmp_path / name).write_text('')
    assert missing_local_files(tmp_path) == []
