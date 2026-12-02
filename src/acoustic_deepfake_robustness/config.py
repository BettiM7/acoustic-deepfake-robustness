"""Load the single project configuration for audio and augmentation."""
from pathlib import Path
import hashlib
import json
import math

import yaml


CONFIG_PATH = Path(__file__).resolve().parents[2] / 'configs' / 'experiment.yaml'
with CONFIG_PATH.open() as stream:
    CONFIG = yaml.safe_load(stream)

AUDIO = CONFIG['audio']
AUGMENTATION = CONFIG['augmentation']
OPUS = AUGMENTATION['opus']


def config_digest(config):
    """Hash effective settings, independent of YAML formatting."""
    encoded = json.dumps(config, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def feature_config_digest():
    return config_digest({'audio': CONFIG['audio'], 'features': CONFIG['features']})

if (not isinstance(AUDIO['sample_rate_hz'], int) or not isinstance(AUDIO['samples'], int) or
        AUDIO['sample_rate_hz'] <= 0 or AUDIO['samples'] <= 0 or
        not 0 < AUDIO['peak_ceiling'] <= 1):
    raise ValueError('Invalid audio configuration')
if (not 0 <= AUGMENTATION['gate_probability'] <= 1 or
        not 0 < AUGMENTATION['rir_onset_peak_fraction'] <= 1):
    raise ValueError('Invalid augmentation gate or RIR onset fraction')
if (not -120 < AUGMENTATION['noise_min_power_dbfs'] < 0 or
        not isinstance(AUGMENTATION['noise_max_redraws'], int) or AUGMENTATION['noise_max_redraws'] < 0):
    raise ValueError('Invalid noise power floor or redraw limit')
for name in ('noise_snr_db', 'speaker_highpass_hz', 'speaker_lowpass_hz',
             'microphone_highpass_hz', 'microphone_lowpass_hz'):
    values = AUGMENTATION[name]
    if len(values) != 2 or not all(math.isfinite(v) for v in values) or values[0] > values[1]:
        raise ValueError(f'Invalid configured range: {name}')
for device in ('speaker', 'microphone'):
    hp = AUGMENTATION[f'{device}_highpass_hz']
    lp = AUGMENTATION[f'{device}_lowpass_hz']
    if not 0 < hp[0] <= hp[1] < lp[0] <= lp[1] < AUDIO['sample_rate_hz'] / 2:
        raise ValueError(f'Invalid configured {device} filter cutoffs')
if not OPUS['bitrates_kbps'] or any(rate <= 0 for rate in OPUS['bitrates_kbps']):
    raise ValueError('Invalid configured Opus bitrates')

