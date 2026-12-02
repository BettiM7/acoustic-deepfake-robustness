import csv
import importlib.util
from pathlib import Path

import numpy as np
import soundfile as sf

from acoustic_deepfake_robustness.data import prepare_audio

spec = importlib.util.spec_from_file_location('audit_dataset', Path(__file__).parents[1] / 'scripts/audit_dataset.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_repeat_padding_peak_and_length(tmp_path):
    path = tmp_path / 'fixture.wav'
    sf.write(path, np.array([.4, -.2], dtype='float32'), 16000, subtype='FLOAT')
    clip = prepare_audio(path, length=5)
    np.testing.assert_allclose(clip.waveform, [.4, -.2, .4, -.2, .4])
    assert clip.valid_samples == 2 and clip.padded_samples == 3 and not clip.attenuated
    sf.write(path, np.array([1.2, -.3], dtype='float32'), 16000, subtype='FLOAT')
    clip = prepare_audio(path, length=2)
    assert clip.attenuated and np.isclose(clip.waveform.max(), .99)
    assert np.isclose(clip.gain, .99 / 1.2) and np.isclose(clip.waveform.max() / clip.gain, 1.2)
    assert np.isclose(clip.waveform[1] / clip.waveform[0], -.25)


def test_mel_weights_and_shortcut_metrics():
    freqs = np.fft.rfftfreq(1024, 1/16000)
    _, weights = audit.mel_bank(freqs)
    assert np.all(weights.sum(axis=1) > 0)
    x = np.sin(2 * np.pi * 1000 * np.arange(32000) / 16000).astype('float32')
    m = audit.measures(x, 32000, 1.0, 0, 0)
    assert m['energy_above_4khz'] < 1e-6
    assert 990 < m['bandwidth99_hz'] < 1030
    assert m['padded_fraction'] == 0


def test_audit_end_to_end_on_synthetic_fixtures(tmp_path):
    data = tmp_path / 'data'; manifests = tmp_path / 'manifests'; data.mkdir(); manifests.mkdir()
    for split in audit.SPLITS:
        with (manifests / f'{split}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['path', 'label']); writer.writeheader()
            for label in (0, 1):
                name = f'{split}_{label}.wav'
                t = np.arange(16000 + label * 1000) / 16000
                sf.write(data / name, .2 * np.sin(2 * np.pi * (400 + 300 * label) * t), 16000)
                writer.writerow({'path': name, 'label': label})
    audit.run(data, manifests, tmp_path / 'reports')
    with (tmp_path / 'reports/audit/shortcut_auc.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(audit.MEASURES) * 2
    assert (tmp_path / 'reports/eda/window_comparison.png').is_file()


def test_integer_pcm_positive_and_negative_rails():
    pcm16 = np.array([-1.0, -0.5, 0.5, 1 - 2**-15], dtype=np.float64)
    pcm32 = np.array([-1.0, 0.0, 1 - 2**-31], dtype=np.float64)
    assert audit.source_clipped_count(pcm16, 'PCM_16') == 2
    assert audit.source_clipped_count(pcm32, 'PCM_32') == 2
    assert audit.source_clipped_count(np.array([-.999, .999, 1.1]), 'FLOAT') == 1


def test_clipping_ignores_peak_normalization_but_not_alternating_rails():
    rail = 1 - 2**-15
    normalized = np.array([0, rail, 0, -.5], dtype=np.float64)
    assert audit.source_clipped_count(normalized, 'PCM_16') == 1 and audit.clipped_count(normalized, 'PCM_16') == 0
    alternating = np.array([-1, -.9, -1, -.9, -1, 0, rail], dtype=np.float64)  # non-contiguous, as in replay clips
    assert audit.clipped_count(alternating, 'PCM_16') == 4


def test_measures_use_unpadded_pre_ceiling_source():
    rate = 16000
    tone = .5 * np.sin(2 * np.pi * 300 * np.arange(rate) / rate)
    # 1 s of tone then 1 s of exact silence: trailing silence ~1000 ms, no leading silence.
    x = np.r_[tone, np.zeros(rate)]
    m = audit.measures(x, 32000, 1.0, 0, 0)
    assert m['leading_silence_ms'] == 0 and 980 <= m['trailing_silence_ms'] <= 1000
    # A clip ending in sound has zero trailing silence (no partial-frame floor).
    assert audit.measures(np.r_[np.zeros(rate), tone], 32000, 1.0, 0, 0)['trailing_silence_ms'] == 0
    # Peak is reported before the ceiling: waveform scaled by gain .5 reports the original 0.5 peak.
    m = audit.measures(.5 * tone, rate, .5, 0, 0)
    assert np.isclose(m['peak_dbfs'], 20 * np.log10(.5), atol=1e-3)
    # Repeat-padded samples are excluded: only the first `valid` samples are measured.
    padded = np.r_[tone[:8000], tone[:8000]]
    assert np.isclose(audit.measures(padded, 8000, 1.0, 0, 0)['padded_fraction'], 1 - 8000 / 32000)


def test_energy_above_7500_hz():
    t = np.arange(32000) / 16000
    low = np.sin(2 * np.pi * 1000 * t)
    high = low + np.sin(2 * np.pi * 7800 * t)
    assert audit.measures(low, 32000, 1.0, 0, 0)['energy_above_7500hz_db'] < -60
    assert audit.measures(high, 32000, 1.0, 0, 0)['energy_above_7500hz_db'] > -4
