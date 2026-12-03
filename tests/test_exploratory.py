"""Post-hoc exploratory controls, on synthetic fixtures (no dataset audio)."""
import json

import numpy as np
import pytest
from scipy import signal

from acoustic_deepfake_robustness import augmentations as aug
from acoustic_deepfake_robustness.exploratory import (
    direct_to_reverberant_db, frame_energy_ratio_db, input_variant, lowpass, lowpass_noise_pool,
    lowpass_sos, pool_digest, rms, synthetic_rir, synthetic_rir_pool, t60_from_t30,
)

RATE = 16000


def measured_like_rir(t60=0.5, length=16000, seed=0):
    """Fixture standing in for a measured RIR: short onset ramp, peak, decaying coloured tail."""
    rng = np.random.default_rng(seed)
    n = np.arange(length)
    tail = rng.standard_normal(length) * 10 ** (-3 * n / (t60 * RATE)) * .03
    tail = signal.lfilter([1, .5], [1], tail)
    tail[:30] = 0
    tail[30] = 1.
    tail[:30] = np.linspace(0, .02, 30)
    return tail


def test_synthetic_rir_matches_decay_drr_and_starts_at_sample_zero():
    for t60, drr in ((0.3, 3.), (0.8, -5.), (1.2, 8.)):
        h = synthetic_rir(16000, t60, drr, np.random.default_rng(1))
        assert len(h) == 16000 and np.argmax(np.abs(h)) == 0 and h[0] == 1
        assert t60_from_t30(h) == pytest.approx(t60, rel=.05)
        assert direct_to_reverberant_db(h) == pytest.approx(drr, abs=1e-9)
    with pytest.raises(ValueError):
        synthetic_rir(16000, .5, -60., np.random.default_rng(1))


def test_synthetic_pool_is_matched_ordered_and_reproducible():
    rirs = [('a', measured_like_rir(.4, seed=1)), ('b', measured_like_rir(.9, seed=2))]
    pool, table = synthetic_rir_pool(rirs, seed=7)
    again, _ = synthetic_rir_pool(rirs, seed=7)
    other, _ = synthetic_rir_pool(rirs, seed=8)
    assert [name for name, _ in pool] == ['synthetic/a', 'synthetic/b']
    assert pool_digest(pool) == pool_digest(again) != pool_digest(other)
    for row in table:
        assert row['synthetic_length'] == row['measured_length']
        assert row['synthetic_t60_s'] == pytest.approx(row['measured_t60_s'], rel=.05)
        assert row['synthetic_drr_db'] == pytest.approx(row['measured_drr_db'], abs=1e-6)
    # prepare_rir leaves the synthetic RIR untouched apart from unit energy.
    h = pool[0][1].astype(float)
    assert np.allclose(aug.prepare_rir(h), h / np.linalg.norm(h))


def test_lowpass_empties_the_top_band_and_is_causal():
    w, response = signal.sosfreqz(lowpass_sos(), worN=[6000, 7500, 7900], fs=RATE)
    db = 20 * np.log10(np.abs(response))
    assert db[0] > -0.2 and db[1] < -60 and db[2] < -60
    impulse = np.zeros(200); impulse[50] = 1
    y = lowpass(impulse)
    assert len(y) == len(impulse) and np.allclose(y[:50], 0)


def test_lowpass_noise_pool_keeps_ids_length_and_target_snr():
    rng = np.random.default_rng(3)
    noises = [('n1', rng.standard_normal(40000))]
    pool = lowpass_noise_pool(noises)
    name, filtered = pool[0]
    assert name == 'lowpass/n1' and len(filtered) == 40000
    f, p = signal.welch(filtered[1000:], RATE, nperseg=1024)
    assert 10 * np.log10(p[f >= 7500].mean() / p[f <= 6000].mean()) < -60
    x = rng.normal(0, .1, 32000)
    mixed, meta = aug.noise_mix(x, filtered, 15., 32000, np.random.default_rng(0))
    assert 10 * np.log10(np.mean(x ** 2) / np.mean((mixed - x) ** 2)) == pytest.approx(15.)


def test_exploratory_conditions_use_the_right_stages_and_shared_gate(monkeypatch):
    monkeypatch.setattr(aug, 'opus_roundtrip', lambda x, rate, bitrate: x)
    calls = []
    monkeypatch.setattr(aug, 'room', lambda x, rir: calls.append('room') or x)
    monkeypatch.setattr(aug, 'noise_mix', lambda x, n, snr, valid, rng: (calls.append('noise') or x, {}))
    monkeypatch.setattr(aug, 'device_filter', lambda x, rate, hp, lp: calls.append('device') or x)
    x = np.full(64, .1)
    expected = {'synthetic_room': ['room'], 'noise_lowpass': ['noise'],
                'full_without_noise': ['device', 'room', 'device']}
    for condition, stages in expected.items():
        calls.clear()
        _, info = aug.augment(x, RATE, 64, condition, True, aug.parameter_rng(0, 0), rir=[1], noise=[1])
        assert calls == stages and info['applied']
        if condition == 'full_without_noise':
            assert info['codec_backend'] == 'online' and 'bitrate_kbps' in info
        calls.clear()
        _, info = aug.augment(x, RATE, 64, condition, False, aug.parameter_rng(0, 0), rir=[1], noise=[1])
        assert calls == [] and not info['applied']


def test_synthetic_room_draws_the_same_rir_index_as_room():
    x = np.full(1000, .1)
    measured = [(f'r{i}', np.r_[1., np.zeros(i + 1), .2]) for i in range(5)]
    synthetic = [(f'synthetic/r{i}', np.r_[1., np.zeros(i + 2), .1]) for i in range(5)]
    for epoch in range(3):
        a, b = aug.parameter_rng(9, epoch), aug.parameter_rng(9, epoch)
        for _ in range(20):
            _, ra = aug.augment_from_pools(x, RATE, len(x), 'room', True, a, rirs=measured)
            _, rb = aug.augment_from_pools(x, RATE, len(x), 'synthetic_room', True, b, rirs=synthetic)
            assert rb['rir_id'] == 'synthetic/' + ra['rir_id']


def test_main_conditions_unchanged_by_stage_table():
    """Outputs and parameters of every main condition, pinned against a hand-written copy of
    the pre-change chain (same draws, same order)."""
    rng = np.random.default_rng(4)
    x = rng.normal(0, .05, 32000)
    noise, rir = rng.normal(size=5000), [1, .3, .1]

    def reference(condition, r):
        y = x.copy()
        if condition in ('device', 'full'):
            y = aug.device_filter(y, RATE, r.uniform(100, 300), r.uniform(3500, 7000))
        if condition in ('room', 'full'):
            y = aug.room(y, rir)
        if condition in ('noise', 'full'):
            y, _ = aug.noise_mix(y, noise, r.uniform(10, 30), 32000, r)
        if condition in ('device', 'full'):
            y = aug.device_filter(y, RATE, r.uniform(50, 150), r.uniform(5000, 7800))
        y, _ = aug.peak_ceiling(y)
        return aug.peak_ceiling(y)[0]

    # The full chain needs Opus; its stage order is covered in test_augmentations and its
    # draws are checked against the real main-run logs separately.
    for condition in ('room', 'noise', 'device'):
        got, _ = aug.augment(x, RATE, 32000, condition, True, aug.parameter_rng(7, 1), rir=rir, noise=noise)
        assert np.array_equal(got, reference(condition, aug.parameter_rng(7, 1)))


def test_input_variants():
    x = np.r_[np.full(1000, .1), np.full(600, .5)].astype(np.float32)
    assert np.array_equal(input_variant(x, 1000, 'none'), x)
    zero = input_variant(x, 1000, 'zero_padding')
    assert np.array_equal(zero[:1000], x[:1000]) and not zero[1000:].any()
    level = input_variant(x, 1000, 'level', target_rms=.05)
    assert rms(level[:1000]) == pytest.approx(.05, rel=1e-5)
    loud = input_variant(x, 1000, 'level', target_rms=.4)
    assert np.max(np.abs(loud)) <= .990001
    low = input_variant(np.random.default_rng(0).standard_normal(1600).astype(np.float32), 1600, 'lowpass_7k')
    assert len(low) == 1600 and np.isfinite(low).all()
    with pytest.raises(ValueError):
        input_variant(x, 1000, 'level')
    with pytest.raises(ValueError):
        input_variant(x, 1000, 'unknown')


def test_frame_energy_ratio_ignores_padding_and_measures_known_ratio():
    quiet, loud = np.full(8000, .01), np.full(8000, .1)
    x = np.r_[quiet, loud, np.full(16000, 5.)]
    assert frame_energy_ratio_db(x, 16000) == pytest.approx(20., abs=.01)


def test_verifier_accepts_exploratory_run_and_checks_reference_gates(tmp_path, monkeypatch):
    """Train fixture runs for baseline and synthetic_room, then verify against a reference baseline."""
    import csv
    import hashlib
    import soundfile as sf
    import torch
    from acoustic_deepfake_robustness import train as training
    from acoustic_deepfake_robustness.config import CONFIG_PATH
    from scripts.verify_runs import log_digests, verify_run
    from tests.test_model_pipeline import audio_digest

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
    pools = ([('rir', measured_like_rir(.4, length=4000))], [('noise', rng.normal(0, .1, 40000))])
    monkeypatch.setattr(training, 'load_asset_pools', lambda manifest, root: pools)
    norm = tmp_path / 'normalization.json'
    training.prepare_normalization(root, manifests / 'train.csv', norm)
    train_rows, val_rows = training.read_manifest(manifests / 'train.csv'), training.read_manifest(manifests / 'validation.csv')
    for condition in ('baseline', 'synthetic_room', 'noise_lowpass'):
        training.train(root, None, tmp_path / condition, condition, 0, norm, manifests)
    for condition in ('synthetic_room', 'noise_lowpass'):
        run = tmp_path / condition
        env = json.loads((run / 'environment.json').read_text())
        assert env['exploratory_config_sha256'] and (env['rir_pool_sha256'] or env['noise_pool_sha256'])
        freeze = {'tag': None, 'config_sha256': hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest(),
                  'normalization': {'sha256': env['normalization_sha256']},
                  'manifest_sha256': env['manifest_sha256'], 'uv_lock_sha256': env['uv_lock_sha256']}
        summary, digests = verify_run(run, freeze, env['git_commit'], train_rows, val_rows, root, False)
        checks = summary['checks']
        assert checks['exploratory_assets'] and checks['condition_parameters_logged'], checks
        assert digests == log_digests(tmp_path / 'baseline', 2)


def test_front_ends_only_for_followup_baselines():
    from acoustic_deepfake_robustness.exploratory import apply_front_end, front_end
    assert front_end('baseline') is None and front_end('room_device') is None
    assert front_end('baseline_fmax7k') == {'max_hz': 7000.0}
    level = front_end('baseline_level_norm')
    x = np.r_[np.full(16000, .5), np.full(16000, .9)]  # padding must not affect the measured level
    y = apply_front_end(x, 16000, level)
    assert rms(y[:16000]) == pytest.approx(level['level_rms'], rel=1e-5)
    assert apply_front_end(x, 16000, front_end('baseline_fmax7k')) is x


def test_baselines_without_stages_are_never_augmented():
    # A clip just above the peak ceiling would be attenuated if it reached the ceiling stage.
    x = np.full(32000, 0.99 * (1 + 1e-8), dtype=np.float32)
    for condition in ('baseline', 'baseline_fmax7k', 'baseline_level_norm'):
        y, info = aug.augment(x, 16000, 32000, condition, True, np.random.default_rng(0))
        assert info == {'condition': condition, 'applied': False}
        assert np.array_equal(y, x)


def test_logmel_fmax_override_keeps_shape_and_ignores_the_top_band():
    import torch
    from acoustic_deepfake_robustness.features import LogMel
    t = np.arange(32000) / RATE
    tone = torch.tensor(np.sin(2 * np.pi * 7600 * t), dtype=torch.float32)
    full, cut = LogMel()(tone), LogMel(max_hz=7000)(tone)
    assert full.shape == cut.shape == (80, 197)
    assert cut.max() < full.max() - 10  # a 7.6 kHz tone falls outside every 0-7 kHz filter


def test_followup_stages_and_front_end_training(tmp_path, monkeypatch):
    """room_device / room_codec apply the right stages; a front-end baseline needs its own normalization."""
    import csv
    import soundfile as sf
    import torch
    from acoustic_deepfake_robustness import train as training
    from tests.test_model_pipeline import audio_digest

    assert aug.STAGES['room_device'] == {'room', 'device'} and aug.STAGES['room_codec'] == {'room', 'codec'}
    assert not aug.STAGES['baseline_fmax7k'] and not aug.STAGES['baseline_level_norm']
    torch.set_num_threads(1)
    root = tmp_path / 'audio'; root.mkdir()
    manifests = tmp_path / 'manifests'; manifests.mkdir()
    rng = np.random.default_rng(9)
    for split, count in [('train', 8), ('validation', 4)]:
        rows = []
        for i in range(count):
            name = f'{split}_{i}.wav'
            sf.write(root / name, rng.normal(0, .05 * (1 + i % 3), 32000).astype('float32'), 16000)
            rows.append({'path': name, 'label': str(i % 2), 'audio_sha256': audio_digest(root / name), 'source_split': split})
        with (manifests / f'{split}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    monkeypatch.setitem(training.CONFIG['training'], 'epochs', 1)
    monkeypatch.setitem(training.CONFIG['training'], 'batch_size', 4)
    pools = ([('rir', measured_like_rir(.4, length=4000))], [])
    monkeypatch.setattr(training, 'load_asset_pools', lambda manifest, root: pools)
    plain = tmp_path / 'normalization.json'
    training.prepare_normalization(root, manifests / 'train.csv', plain)
    with pytest.raises(ValueError):
        training.prepare_normalization(root, manifests / 'train.csv', tmp_path / 'x.json', 'room')
    level_norm = tmp_path / 'normalization_level.json'
    training.prepare_normalization(root, manifests / 'train.csv', level_norm, 'baseline_level_norm')
    assert json.loads(level_norm.read_text())['front_end'] == {'level_rms': pytest.approx(.1593, rel=1e-3)}
    with pytest.raises(ValueError):
        training.train(root, None, tmp_path / 'wrong', 'baseline_level_norm', 0, plain, manifests)
    with pytest.raises(ValueError):
        training.train(root, None, tmp_path / 'wrong2', 'baseline', 0, level_norm, manifests)
    training.train(root, None, tmp_path / 'level', 'baseline_level_norm', 0, level_norm, manifests)
    checkpoint = torch.load(tmp_path / 'level' / 'checkpoint.pt', weights_only=True)
    assert checkpoint['front_end'] == {'level_rms': pytest.approx(.1593, rel=1e-3)}
    training.train(root, None, tmp_path / 'rd', 'room_device', 0, plain, manifests)
    logged = [json.loads(line) for line in (tmp_path / 'rd' / 'augmentation_epoch_01.jsonl').read_text().splitlines()]
    applied = [r for r in logged if r['applied']]
    assert applied and all({'rir_id', 'speaker_hp_hz', 'mic_lp_hz'} <= r.keys() and 'snr_db' not in r for r in applied)
