"""Create the asset manifest only after the complete noise listening review."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import re


def prepare_rows(candidates: Path, checklist: Path, data_root: Path) -> list[dict]:
    with candidates.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    noise = [row for row in rows if row['kind'] == 'noise']
    rir = [row for row in rows if row['kind'] == 'rir']
    if len(rir) != 16 or len(noise) != 37 or len(rows) != 53:
        raise ValueError('Expected exactly 16 RIRs and 37 noise candidates')
    text = checklist.read_text()
    checks = re.findall(r'^- \[([ xX])\] `data/([^`]+)`', text, re.MULTILINE)
    review = dict((path, mark.lower() == 'x') for mark, path in checks)
    if len(checks) != 37 or len(review) != 37 or set(review) != {r['path'] for r in noise}:
        raise ValueError('Checklist and noise candidate paths must match exactly')
    if not all(review.values()):
        raise ValueError('Every noise candidate must be listened to and accepted first')
    if len({r['path'] for r in rows}) != 53:
        raise ValueError('Duplicate asset path')
    for row in rows:
        path = data_root / row['path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f'Asset differs from audited candidate: {row["path"]}')
        # This records the listener's attestation, not automated speech detection.
        row['review'] = 'speech-free (listener review)' if row['kind'] == 'noise' else 'basic file audit'
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, default=Path('reports/dsp/asset_candidates.csv'))
    parser.add_argument('--checklist', type=Path, default=Path('reports/dsp/noise_listening_candidates.md'))
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('manifests/augmentation_assets.csv'))
    args = parser.parse_args()
    rows = prepare_rows(args.candidates, args.checklist, args.data_root)
    # Do not replace an existing manifest silently, even on a repeat invocation.
    with args.output.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} reviewed asset entries to {args.output}')


if __name__ == '__main__':
    main()
