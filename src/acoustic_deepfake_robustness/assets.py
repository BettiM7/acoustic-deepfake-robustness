"""Load reviewed augmentation assets into deterministic, named pools."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import AUDIO


def load_asset_pools(manifest: Path, data_root: Path):
    """Load the 16 RIRs and 37 listener-approved noises in manifest order.

    Review status records a human attestation; loading does not detect speech.
    Relative paths and file hashes bind the manifest to the audited inputs.
    """
    with manifest.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if (len(rows) != 53 or sum(r['kind'] == 'rir' for r in rows) != 16 or
            sum(r['kind'] == 'noise' for r in rows) != 37):
        raise ValueError('Expected 16 RIRs and 37 noises in the asset manifest')
    if len({r['path'] for r in rows}) != len(rows):
        raise ValueError('Duplicate asset path in manifest')
    if any(r['review'] != 'speech-free (listener review)' for r in rows if r['kind'] == 'noise'):
        raise ValueError('Noise assets require completed speech-free listening review')
    if any(r['review'] != 'basic file audit' for r in rows if r['kind'] == 'rir'):
        raise ValueError('RIR assets require the completed basic file audit')
    root = data_root.resolve()
    pools = {'rir': [], 'noise': []}
    for row in rows:
        relative = Path(row['path'])
        path = (root / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(root):
            raise ValueError(f'Asset path must stay within the data root: {relative}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f'Asset hash mismatch: {relative}')
        audio, rate = sf.read(path, dtype='float32')
        if (rate != AUDIO['sample_rate_hz'] or audio.ndim != 1 or not len(audio) or
                not np.isfinite(audio).all() or not np.any(audio)):
            raise ValueError(f'Expected finite non-silent mono audio at the configured sample rate: {relative}')
        pools[row['kind']].append((relative.as_posix(), audio))
    return pools['rir'], pools['noise']
