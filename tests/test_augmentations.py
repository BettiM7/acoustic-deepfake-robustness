import numpy as np
import pytest
from scipy import signal
from acoustic_deepfake_robustness.augmentations import (
    augment, augment_from_pools, device_filter, epoch_gates, gate_rng, noise_mix, opus_roundtrip,
    parameter_rng, peak_ceiling, prepare_rir, room,
)


def test_causal_room_and_trim():
    x = np.array([1., 0., 0., 0.])
    assert np.allclose(room(x, [1]), x)
    assert np.allclose(room(x, [0, 1, .5]), np.array([1, .5, 0, 0]) / np.sqrt(1.25))
    assert np.allclose(prepare_rir([0, .001, 1]), [1])
    with pytest.raises(ValueError):
        prepare_rir([0, 0])


def test_noise_snr_and_padding():
    rng = np.random.default_rng(1)
    x = np.r_[np.ones(1000), np.full(1000, 100.)]
    mixed, meta = noise_mix(x, np.ones(20), 20, 1000, rng)
    assert np.isclose(10*np.log10(np.mean(x[:1000]**2)/np.mean((mixed-x)[:1000]**2)), 20)
    assert meta['noise_scale'] == pytest.approx(.1)
    with pytest.raises(ValueError):
        noise_mix(np.zeros(10), np.ones(10), 20, 10, rng)


def test_noise_crop_is_contiguous_unless_recording_is_short():
    x = np.ones(10)
    for length in (4, 10, 30):
        n = np.arange(1, length + 1, dtype=float)
        y, meta = noise_mix(x, n, 20, len(x), np.random.default_rng(9))
        start = meta['noise_offset']
        if length >= len(x):
            assert start <= length - len(x)
            expected = n[start:start + len(x)]
        else:
            expected = n[(start + np.arange(len(x))) % length]
        assert np.allclose(y - x, expected * meta['noise_scale'])


def test_filter_ceiling_and_validation():
    x = np.ones(32000)
    y = device_filter(x, 16000, 200, 5000)
    assert np.max(np.abs(y[-1000:])) < 1e-8
    assert peak_ceiling([.5])[1] == 1
    assert peak_ceiling([2])[1] == pytest.approx(.495)
    with pytest.raises(ValueError):
        device_filter(x, 16000, 100, 8000)


def test_device_filter_rejects_out_of_band_tones():
    t = np.arange(16000) / 16000
    rms = lambda x: np.sqrt(np.mean(x[2000:] ** 2))
    low = rms(device_filter(np.sin(2*np.pi*20*t), 16000, 200, 5000))
    middle = rms(device_filter(np.sin(2*np.pi*1000*t), 16000, 200, 5000))
    high = rms(device_filter(np.sin(2*np.pi*7900*t), 16000, 200, 5000))
    assert low < middle / 20 and high < middle / 20


def test_gate_off_preserves_waveform_and_input():
    x = np.linspace(-.2, .2, 100)
    before = x.copy()
    for condition in ['baseline', 'room', 'noise', 'device', 'codec', 'full']:
        y, metadata = augment(x, 16000, 100, condition, False, parameter_rng(1, 0))
        assert np.array_equal(y, before) and not metadata['applied']
        assert np.array_equal(x, before)


def test_gate_stream_is_shared_and_independent():
    decisions = [gate_rng(42, 3).random(100) < .5 for _ in range(5)]
    assert all(np.array_equal(decisions[0], d) for d in decisions)
    r = parameter_rng(42, 3); r.random(1000)
    assert np.array_equal(decisions[0], gate_rng(42, 3).random(100) < .5)
    assert not np.array_equal(decisions[0], gate_rng(42, 4).random(100) < .5)


def test_epoch_gates_apply_same_clips_in_every_active_condition(monkeypatch):
    # Avoid process startup; codec DSP/alignment is tested separately.
    monkeypatch.setattr('acoustic_deepfake_robustness.augmentations.opus_roundtrip',
                        lambda x, rate, bitrate: x)
    x = np.full(32, .1)
    expected = epoch_gates(42, 3, 20)
    assert expected.any() and (~expected).any()
    for condition in ['room', 'noise', 'device', 'codec', 'full']:
        gates = epoch_gates(42, 3, 20)
        rng = parameter_rng(42, 3)
        applied = []
        for gate in gates:
            _, info = augment(x, 16000, len(x), condition, bool(gate), rng, rir=[1], noise=[1])
            applied.append(info['applied'])
        assert np.array_equal(applied, expected)
    for gate in expected:
        _, baseline = augment(x, 16000, len(x), 'baseline', bool(gate), parameter_rng(42, 3))
        assert not baseline['applied']
    with pytest.raises(ValueError):
        epoch_gates(42, 3, -1)


def test_full_chain_order_and_shared_gate(monkeypatch):
    import acoustic_deepfake_robustness.augmentations as module
    calls = []
    def device(x, rate, hp, lp):
        calls.append('speaker' if len(calls) == 0 else 'microphone')
        return x
    def room_step(x, rir):
        calls.append('room'); return x
    def noise_step(x, noise, snr, valid, rng):
        calls.append('noise'); return x, {}
    def codec_step(x, rate, bitrate):
        calls.append('codec'); return x
    monkeypatch.setattr(module, 'device_filter', device)
    monkeypatch.setattr(module, 'room', room_step)
    monkeypatch.setattr(module, 'noise_mix', noise_step)
    monkeypatch.setattr(module, 'opus_roundtrip', codec_step)
    x = np.full(32, .1)
    augment(x, 16000, 32, 'full', False, parameter_rng(1, 0), rir=[1], noise=[1])
    assert calls == []
    augment(x, 16000, 32, 'full', True, parameter_rng(1, 0), rir=[1], noise=[1])
    assert calls == ['speaker', 'room', 'noise', 'microphone', 'codec']
    calls.clear()
    augment(x, 16000, 32, 'device', True, parameter_rng(1, 0))
    assert calls == ['speaker', 'microphone']


def test_named_asset_selection_is_reproducible_and_gated():
    x = np.full(1000, .1)
    rirs = [('room-a', np.array([1., .2])), ('room-b', np.array([1., .1]))]
    noises = [('noise-a', np.ones(100)), ('noise-b', np.linspace(.2, 1, 100))]
    first, info = augment_from_pools(x, 16000, len(x), 'full', True, parameter_rng(4, 2), rirs=rirs, noises=noises)
    second, info2 = augment_from_pools(x, 16000, len(x), 'full', True, parameter_rng(4, 2), rirs=rirs, noises=noises)
    assert np.array_equal(first, second) and info == info2
    assert info['rir_id'] in {'room-a', 'room-b'} and info['noise_id'] in {'noise-a', 'noise-b'}
    _, disabled = augment_from_pools(x, 16000, len(x), 'full', False, parameter_rng(4, 2))
    assert not disabled['applied'] and 'rir_id' not in disabled and 'noise_id' not in disabled
    with pytest.raises(ValueError, match='RIR pool'):
        augment_from_pools(x, 16000, len(x), 'room', True, parameter_rng(4, 2))


@pytest.mark.parametrize('bitrate', [12, 24, 48])
def test_codec_roundtrip_length_and_alignment(bitrate):
    rng = np.random.default_rng(4)
    x = rng.normal(0, .05, 32000)
    y = opus_roundtrip(x, 16000, bitrate)
    assert len(y) == len(x) and np.isfinite(y).all()
    lag = signal.correlation_lags(len(y), len(x))[np.argmax(signal.correlate(y, x, method='fft'))]
    assert lag == 0


def test_condition_reproducibility():
    rng = np.random.default_rng(4)
    x = rng.normal(0, .05, 32000)
    for condition in ['baseline', 'room', 'noise', 'device', 'codec', 'full']:
        kwargs = dict(rir=[1, .1], noise=rng.normal(size=5000))
        a, meta = augment(x, 16000, 32000, condition, True, parameter_rng(7, 1), **kwargs)
        b, meta2 = augment(x, 16000, 32000, condition, True, parameter_rng(7, 1), **kwargs)
        assert len(a) == len(x) and np.isfinite(a).all() and np.max(np.abs(a)) <= .990001
        assert np.array_equal(a, b) and meta == meta2
        assert meta['applied'] == (condition != 'baseline')


def test_codec_reports_subprocess_failure(monkeypatch):
    import subprocess
    import acoustic_deepfake_robustness.augmentations as module
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, 'ffmpeg', stderr=b'fixture codec error')
    monkeypatch.setattr(module.subprocess, 'run', fail)
    with pytest.raises(RuntimeError, match='fixture codec error'):
        opus_roundtrip(np.ones(32000), 16000, 24)


def test_near_silent_noise_crop_is_redrawn_and_logged():
    # Fixture: half the recording is PCM16-level dither (~-96 dBFS), half is audible noise.
    rng = np.random.default_rng(3)
    quiet = rng.standard_normal(5000) * 10 ** (-96 / 20)
    loud = rng.standard_normal(5000) * .1
    noise = np.r_[quiet, loud]
    x = np.ones(100)
    redraws = []
    for seed in range(50):
        y, meta = noise_mix(x, noise, 20, len(x), np.random.default_rng(seed))
        crop = noise[meta['noise_offset']:meta['noise_offset'] + len(x)]
        assert 10 * np.log10(np.mean(crop ** 2)) >= -60
        assert np.isclose(10 * np.log10(np.mean(x ** 2) / np.mean((y - x) ** 2)), 20)
        redraws.append(meta['noise_redraws'])
    assert max(redraws) > 0  # some draws hit the quiet half and were redrawn


def test_all_silent_noise_raises_instead_of_amplifying():
    dither = np.random.default_rng(4).standard_normal(1000) * 10 ** (-96 / 20)
    with pytest.raises(ValueError, match='No noise crop'):
        noise_mix(np.ones(100), dither, 20, 100, np.random.default_rng(0))
