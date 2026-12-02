"""Make a provisional, deterministic asset inventory; does not certify listening.

The 16 RIRs are selected round-robin by sorted room and speaker placement from
the available S-tagged, microphone-01, version-00, 16 kHz files. Excluding the
two rooms with caveats in the local BUT readme is a documented quality choice,
not a choice based on FoR evaluation data. Noise candidates remain pending.
"""
from __future__ import annotations

import csv
import argparse
import hashlib
from pathlib import Path
import re

import numpy as np
import soundfile as sf

EXCLUDED = {'Hotel_SkalskyDvur_ConferenceRoom2', 'VUT_FIT_L227'}
RIR_NAME = 'IR_sweep_15s_45Hzto22kHz_FS16kHz.v00.wav'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    root = parser.parse_args().data_root
    pools = []
    base = root / 'BUT_ReverbDB'
    for room in sorted(p for p in base.iterdir() if p.is_dir() and p.name not in EXCLUDED):
        candidates = sorted(room.glob(f'MicID01/*_S/01/RIR/{RIR_NAME}'))
        if candidates:
            pools.append((room.name, candidates))
    chosen = []
    for index in range(max(len(pool) for _, pool in pools)):
        for room, pool in pools:
            if index < len(pool) and len(chosen) < 16:
                chosen.append(('rir', room, pool[index]))
    if len(chosen) != 16:
        raise RuntimeError('Fewer than 16 suitable RIR candidates')
    text = Path('reports/dsp/noise_listening_candidates.md').read_text()
    noise = re.findall(r'`(data/musan/noise/free-sound/[^`]+\.wav)`', text)
    if len(noise) != 37 or len(set(noise)) != 37:
        raise RuntimeError('Expected 37 unique provisional noise candidates')
    chosen.extend(('noise', '', root / Path(path).relative_to('data')) for path in noise)
    rows = []
    for kind, room, path in chosen:
        samples, rate = sf.read(path, dtype='float64', always_2d=True)
        if not samples.size or not np.isfinite(samples).all():
            raise ValueError(f'Empty or non-finite asset: {path}')
        peak = float(np.max(np.abs(samples)))
        if peak == 0:
            raise ValueError(f'Silent asset: {path}')
        info = sf.info(path)
        # 16-bit PCM has asymmetric normalized rails (+32767/32768, -1).
        if info.subtype == 'PCM_16':
            rails = int(np.count_nonzero((samples <= -1) | (samples >= 32767 / 32768)))
        else:
            raise ValueError(f'Unsupported subtype for rail audit: {info.subtype}: {path}')
        rows.append(dict(kind=kind, path=path.relative_to(root).as_posix(), room=room,
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         sample_rate_hz=rate, channels=samples.shape[1],
                         frames=len(samples), peak=peak,
                         rail_samples=rails,
                         review='pending_listening' if kind == 'noise' else 'provisional',
                         license='FreeSound public-domain marking per MUSAN' if kind == 'noise' else 'CC BY 4.0 per BUT readme'))
    output = Path('reports/dsp/asset_candidates.csv')
    with output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} provisional entries to {output}')


if __name__ == '__main__':
    main()
