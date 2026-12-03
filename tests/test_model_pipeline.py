import numpy as np
import pytest
import torch

from acoustic_deepfake_robustness.evaluate import metrics, validation_cutoff
from acoustic_deepfake_robustness.features import LogMel, fit_normalization
from acoustic_deepfake_robustness.model import SpeechCNN
from acoustic_deepfake_robustness.train import check_overlap, epoch_examples


def audio_digest(path):
    import hashlib
    import soundfile as sf
    audio, rate = sf.read(path, dtype='float32', always_2d=True)
    digest = hashlib.sha256(f'{rate}:{audio.shape[1]}:{len(audio)}:'.encode())
    digest.update(audio.astype('<f4', copy=False).tobytes())
    return digest.hexdigest()


def test_features_and_clean_only_normalization():
    torch.set_num_threads(1)
    feature = LogMel()
    assert feature(torch.zeros(32000)).shape == (80, 197)
    assert torch.all(feature.bank.sum(dim=1) > 0)
    rng = np.random.default_rng(5)
    x = rng.normal(size=32000).astype('float32')
    altered_padding = x.copy(); altered_padding[20000:] = 100
    a = fit_normalization([(x, 20000)], feature)
    b = fit_normalization([(altered_padding, 20000)], feature)
    assert a == b


def test_model_forward_and_reload(tmp_path):
    model = SpeechCNN().eval()
    x = torch.randn(2, 1, 80, 197)
    expected = model(x)
    path = tmp_path / 'checkpoint.pt'
    torch.save(model.state_dict(), path)
    restored = SpeechCNN().eval()
    restored.load_state_dict(torch.load(path, weights_only=True))
    assert expected.shape == (2,)
    torch.testing.assert_close(expected, restored(x))


def test_metrics_direction_and_ties():
    labels = [0, 0, 1, 1]
    scores = [0., 1., 1., 2.]
    cutoff = validation_cutoff(labels, scores)
    assert cutoff == 2.0  # thresholds 1 and 2 have equally distant error rates
    result = metrics(labels, scores, cutoff)
    assert result['roc_auc'] == .875
    assert result['eer'] == .25
    assert result['fake_as_real'] == .5 and result['real_as_fake'] == 0
    assert metrics(labels, [-s for s in scores], 0)['roc_auc'] == .125
    with pytest.raises(ValueError):
        metrics([1, 1], [0, 1], 0)


def test_tied_validation_scores_give_an_observed_finite_cutoff():
    import json
    labels, scores = [0, 0, 1, 1], [.3, .3, .3, .3]
    cutoff = validation_cutoff(labels, scores)
    assert cutoff == .3  # the artificial +inf threshold is never chosen
    json.dumps(metrics(labels, scores, cutoff), allow_nan=False)


def test_overlap():
    a = [{'path': 'a', 'audio_sha256': 'one'}]
    with pytest.raises(ValueError):
        check_overlap(a, [{'path': 'b', 'audio_sha256': 'one'}])


def test_actual_epoch_order_gates_labels(monkeypatch, tmp_path):
    from acoustic_deepfake_robustness.data import PreparedAudio
    monkeypatch.setattr('acoustic_deepfake_robustness.train.prepare_audio',
                        lambda path, **kwargs: PreparedAudio(np.ones(32000, dtype='float32') * .1, 32000, 0, False))
    rows = [{'path': str(i), 'label': str(i % 2), 'audio_sha256': str(i)} for i in range(20)]
    baseline = list(epoch_examples(rows, tmp_path, 'baseline', 42, 1))
    device = list(epoch_examples(rows, tmp_path, 'device', 42, 1))
    assert [(x[0], x[2]) for x in baseline] == [(x[0], x[2]) for x in device]
    assert all(not x[3]['applied'] for x in baseline)
    assert all(x[2] == x[3]['applied'] for x in device)
    assert any(x[2] for x in device) and any(not x[2] for x in device)


def test_small_fixture_training_artifacts(tmp_path, monkeypatch):
    import csv
    import json
    import soundfile as sf
    from acoustic_deepfake_robustness import train as training
    torch.set_num_threads(1)
    root = tmp_path / 'audio'; root.mkdir()
    manifests = tmp_path / 'manifests'; manifests.mkdir()
    rng = np.random.default_rng(9)
    for split, count in [('train', 4), ('validation', 2)]:
        rows = []
        for i in range(count):
            name = f'{split}_{i}.wav'
            sf.write(root / name, rng.normal(0, .1, 32000).astype('float32'), 16000)
            rows.append({'path': name, 'label': str(i % 2), 'audio_sha256': audio_digest(root / name), 'source_split': split})
        with (manifests / f'{split}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['path', 'label', 'audio_sha256', 'source_split'])
            writer.writeheader(); writer.writerows(rows)
    monkeypatch.setitem(training.CONFIG['training'], 'epochs', 1)
    monkeypatch.setitem(training.CONFIG['training'], 'batch_size', 2)
    out = tmp_path / 'run'
    norm = tmp_path / 'normalization.json'
    training.prepare_normalization(root, manifests / 'train.csv', norm)
    initial_states = []
    def record_initial_model():
        model = SpeechCNN()
        initial_states.append({key: value.clone() for key, value in model.state_dict().items()})
        return model
    monkeypatch.setattr(training, 'SpeechCNN', record_initial_model)
    training.train(root, None, out, 'baseline', 0, norm, manifests)
    other = tmp_path / 'device_run'
    training.train(root, None, other, 'device', 0, norm, manifests)
    for key in initial_states[0]:
        torch.testing.assert_close(initial_states[0][key], initial_states[1][key])
    records = []
    for directory in (out, other):
        entries = [json.loads(line) for line in (directory / 'augmentation_epoch_01.jsonl').read_text().splitlines()]
        records.append([(entry['path'], entry['label'], entry['gate']) for entry in entries])
    assert records[0] == records[1]
    assert (out / 'normalization.json').read_bytes() == (other / 'normalization.json').read_bytes()
    import sys
    from types import SimpleNamespace
    events = []
    class FakeRun:
        id = 'fixture-run'
        def __enter__(self):
            return self
        def __exit__(self, *args):
            events.append(('finish',))
        def log(self, data, step):
            events.append(('log', data, step))
    def fake_init(**kwargs):
        events.append(('init', kwargs))
        return FakeRun()
    monkeypatch.setitem(sys.modules, 'wandb', SimpleNamespace(init=fake_init, Settings=lambda **kwargs: kwargs))
    logged = tmp_path / 'logged_run'
    training.train(root, None, logged, 'baseline', 0, norm, manifests,
                   wandb_project='fixture-project')
    assert [event[0] for event in events] == ['init', 'log', 'finish']
    assert events[0][1]['project'] == 'fixture-project'
    assert events[1][1] == json.loads((logged / 'history.json').read_text())[0]
    assert json.loads((logged / 'environment.json').read_text())['wandb_run_id'] == 'fixture-run'
    checkpoint = torch.load(out / 'checkpoint.pt', weights_only=True)
    assert checkpoint['epoch'] == 1
    assert len((out / 'augmentation_epoch_01.jsonl').read_text().splitlines()) == 4
    assert len(json.loads((out / 'history.json').read_text())) == 1
    assert len(list(csv.DictReader((out / 'validation_scores.csv').open()))) == 2
    from acoustic_deepfake_robustness.evaluate import score_checkpoint
    scored = score_checkpoint(out / 'checkpoint.pt', manifests / 'validation.csv', root, tmp_path / 'scores')
    assert scored == json.loads((out / 'validation_metrics.json').read_text())
    assert (tmp_path / 'scores' / 'provenance.json').exists()
    assert json.loads((out / 'resolved_config.json').read_text())['training']['epochs'] == 1
    monkeypatch.setitem(training.CONFIG['training'], 'batch_size', 3)
    with pytest.raises(ValueError, match='Effective configuration'):
        score_checkpoint(out / 'checkpoint.pt', manifests / 'validation.csv', root, tmp_path / 'changed_config')
    monkeypatch.setitem(training.CONFIG['training'], 'batch_size', 2)
    old_floor = training.CONFIG['features']['log_floor']
    monkeypatch.setitem(training.CONFIG['features'], 'log_floor', 1e-8)
    with pytest.raises(ValueError, match='Normalization does not match'):
        training.train(root, None, tmp_path / 'wrong_features', 'baseline', 0, norm, manifests)
    monkeypatch.setitem(training.CONFIG['features'], 'log_floor', old_floor)
    with (manifests / 'validation.csv').open('a') as stream:
        stream.write('\n')
    with pytest.raises(ValueError, match='manifest differs'):
        score_checkpoint(out / 'checkpoint.pt', manifests / 'validation.csv', root, tmp_path / 'changed')
    with pytest.raises(ValueError, match='training-split'):
        training.prepare_normalization(root, manifests / 'validation.csv', tmp_path / 'bad_norm.json')
    sf.write(root / 'train_0.wav', np.zeros(32000, dtype='float32'), 16000)
    with pytest.raises(ValueError, match='Decoded audio does not match'):
        training.prepare_normalization(root, manifests / 'train.csv', tmp_path / 'bad_audio.json')
    with (manifests / 'train.csv').open('a') as stream:
        stream.write('\n')
    with pytest.raises(ValueError, match='Normalization does not match'):
        training.train(root, None, tmp_path / 'wrong', 'baseline', 0, norm, manifests)


def test_best_checkpoint_survives_later_worse_validation(tmp_path, monkeypatch):
    import csv
    import json
    import soundfile as sf
    from acoustic_deepfake_robustness import train as training
    torch.set_num_threads(1)
    root = tmp_path / 'audio'; root.mkdir()
    manifests = tmp_path / 'manifests'; manifests.mkdir()
    rng = np.random.default_rng(10)
    for split in ('train', 'validation'):
        rows = []
        for i in range(2):
            name = f'{split}_{i}.wav'
            sf.write(root / name, rng.normal(0, .1, 32000).astype('float32'), 16000)
            rows.append({'path': name, 'label': str(i), 'audio_sha256': audio_digest(root / name), 'source_split': split})
        with (manifests / f'{split}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['path', 'label', 'audio_sha256', 'source_split'])
            writer.writeheader(); writer.writerows(rows)
    monkeypatch.setitem(training.CONFIG['training'], 'epochs', 3)
    monkeypatch.setitem(training.CONFIG['training'], 'batch_size', 2)
    validation_scores = iter(([-3., 3.], [-1., 1.], [1., -1.]))
    monkeypatch.setattr(training, 'clean_scores', lambda *args, **kwargs: ([0, 1], next(validation_scores)))
    out = tmp_path / 'run'
    norm = tmp_path / 'normalization.json'
    training.prepare_normalization(root, manifests / 'train.csv', norm)
    training.train(root, None, out, 'baseline', 0, norm, manifests)
    checkpoint = torch.load(out / 'checkpoint.pt', weights_only=True)
    history = json.loads((out / 'history.json').read_text())
    assert checkpoint['epoch'] == 1
    assert history[0]['validation_loss'] < history[1]['validation_loss'] < history[2]['validation_loss']
    with (out / 'validation_scores.csv').open() as stream:
        assert [float(row['score']) for row in csv.DictReader(stream)] == [-3., 3.]
    assert checkpoint['role'] == 'selected_lowest_clean_validation_loss'
    last = torch.load(out / 'last_checkpoint.pt', weights_only=True)
    assert last['epoch'] == 3 and last['role'] == 'last_epoch_descriptive_only'
    assert last['validation_cutoff'] == 1.0  # its own clean-validation cutoff, not the selected one
    environment = json.loads((out / 'environment.json').read_text())
    assert environment['cpu'] and environment['cpu'] != 'unknown'
    assert {'git_commit', 'git_dirty', 'uv_lock_sha256'} <= environment.keys()


def test_all_conditions_use_same_epoch_gates_and_cached_codec(monkeypatch, tmp_path):
    from acoustic_deepfake_robustness.data import PreparedAudio
    monkeypatch.setattr('acoustic_deepfake_robustness.train.prepare_audio',
                        lambda path, **kwargs: PreparedAudio(np.ones(32000, dtype='float32') * .1, 32000, 0, False))
    calls = []
    def bind(cache, source_id, build):
        def load(wave, rate, bitrate):
            calls.append((source_id, bitrate))
            return wave
        return load
    monkeypatch.setattr('acoustic_deepfake_robustness.train.codec_loader', bind)
    monkeypatch.setattr('acoustic_deepfake_robustness.augmentations.opus_roundtrip',
                        lambda x, rate, bitrate: x)
    rows = [{'path': str(i), 'label': str(i % 2), 'audio_sha256': str(i)} for i in range(8)]
    rirs = [('rir', np.array([1.]))]
    noises = [('noise', np.full(32000, .1))]
    results = {condition: list(epoch_examples(rows, tmp_path, condition, 3, 2, rirs, noises,
                                             tmp_path, 'fixture'))
               for condition in ('baseline', 'room', 'noise', 'device', 'codec', 'full')}
    reference = [(x[0], x[2]) for x in results['baseline']]
    for condition, examples in results.items():
        assert [(x[0], x[2]) for x in examples] == reference
        assert all(x[3]['applied'] == (x[2] and condition != 'baseline') for x in examples)
    assert len(calls) == sum(x[2] for x in results['codec'])
    assert all(x[3].get('codec_backend') == 'online' for x in results['full'] if x[2])
