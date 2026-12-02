import csv
import hashlib

import numpy as np
import pytest
import soundfile as sf

from acoustic_deepfake_robustness.assets import load_asset_pools


def test_asset_loader_requires_review_and_matches_hashes(tmp_path):
    root = tmp_path / 'audio'; root.mkdir()
    rows = []
    for kind, count in [('rir', 16), ('noise', 37)]:
        for index in range(count):
            name = f'{kind}-{index}.wav'
            sf.write(root / name, np.ones(64) * .1, 16000)
            rows.append({'kind': kind, 'path': name,
                         'sha256': hashlib.sha256((root / name).read_bytes()).hexdigest(),
                         'review': 'basic file audit' if kind == 'rir' else 'speech-free (listener review)'})
    manifest = tmp_path / 'assets.csv'
    def write_rows():
        with manifest.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader(); writer.writerows(rows)
    write_rows()
    rirs, noises = load_asset_pools(manifest, root)
    assert len(rirs) == 16 and len(noises) == 37 and noises[0][0] == 'noise-0.wav'
    rows[-1]['review'] = 'pending_listening'; write_rows()
    with pytest.raises(ValueError, match='listening review'):
        load_asset_pools(manifest, root)
    rows[-1]['review'] = 'speech-free (listener review)'; write_rows()
    (root / 'noise-0.wav').write_bytes(b'changed')
    with pytest.raises(ValueError, match='hash mismatch'):
        load_asset_pools(manifest, root)
