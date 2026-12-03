"""Write the synthetic-RIR pool table used by the post-hoc `synthetic_room` control.

One row per measured BUT RIR (asset-manifest order): its decay time (T60 extrapolated from
T30) and DRR after the training-time trim and normalization, the matched synthetic RIR's
measures, the generator seed and the synthetic waveform's SHA-256. Reads training-side
assets only. Writes reports/exploratory/synthetic_rirs.csv and synthetic_rirs.json.
"""
import argparse
import csv
import json
from pathlib import Path

from acoustic_deepfake_robustness.assets import load_asset_pools
from acoustic_deepfake_robustness.exploratory import EXPLORATORY, pool_digest, synthetic_rir_pool


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('reports/exploratory'))
    args = parser.parse_args()
    rirs, _ = load_asset_pools(Path('manifests/augmentation_assets.csv'), args.data_root)
    pool, table = synthetic_rir_pool(rirs)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'synthetic_rirs.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    (args.output / 'synthetic_rirs.json').write_text(json.dumps({
        'generator_seed': EXPLORATORY['synthetic_room']['generator_seed'],
        'direct_window_ms': EXPLORATORY['synthetic_room']['direct_window_ms'],
        't30_fit_db': EXPLORATORY['synthetic_room']['t30_fit_db'],
        'pool_sha256': pool_digest(pool), 'count': len(pool),
        'max_abs_t60_error_s': max(abs(r['synthetic_t60_s'] - r['measured_t60_s']) for r in table),
        'max_abs_drr_error_db': max(abs(r['synthetic_drr_db'] - r['measured_drr_db']) for r in table),
    }, indent=2) + '\n')
    print(f'{len(table)} synthetic RIRs -> {args.output / "synthetic_rirs.csv"}')


if __name__ == '__main__':
    main()
