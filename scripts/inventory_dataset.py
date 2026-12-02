"""Inventory decoded FoR audio. Run from the repository root.

This is a first-pass inventory, not a frozen manifest or a leakage certification.
Hashes use decoded float32 samples at the original rate and channel layout, so
identical samples in different containers match without equating resampled audio.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

SPLITS = {
    "train": "for-2seconds/training",
    "validation": "for-2seconds/validation",
    "clean_test": "for-2seconds/testing",
    "replay_test": "for-rerecorded/testing",
}


def inventory(root: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    grouped = defaultdict(list)
    for split, subdir in SPLITS.items():
        for label in ("real", "fake"):
            folder = root / subdir / label
            if not folder.is_dir():
                raise FileNotFoundError(folder)
            for path in sorted(p for p in folder.rglob("*") if p.is_file() and not p.name.startswith(".")):
                row = {"split": split, "label": label, "path": path.relative_to(root).as_posix()}
                try:
                    audio, rate = sf.read(path, dtype="float32", always_2d=True)
                    if not np.isfinite(audio).all():
                        raise ValueError("non-finite samples")
                    digest = hashlib.sha256()
                    digest.update(f"{rate}:{audio.shape[1]}:{audio.shape[0]}:".encode())
                    digest.update(audio.astype("<f4", copy=False).tobytes())
                    row.update(sample_rate=rate, channels=audio.shape[1], frames=audio.shape[0],
                               duration_seconds=audio.shape[0] / rate, audio_sha256=digest.hexdigest(), error="")
                    grouped[digest.hexdigest()].append(row)
                except (RuntimeError, ValueError, OSError) as exc:
                    row.update(sample_rate="", channels="", frames="", duration_seconds="", audio_sha256="", error=str(exc))
                rows.append(row)
    columns = ["split", "label", "path", "sample_rate", "channels", "frames", "duration_seconds", "audio_sha256", "error"]
    with (output / "inventory.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    with (output / "duplicates.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["audio_sha256", "split", "label", "path"])
        writer.writeheader()
        for digest, group in sorted(grouped.items()):
            if len(group) > 1:
                writer.writerows({"audio_sha256": digest, "split": r["split"], "label": r["label"], "path": r["path"]} for r in group)
    summary = {"counts": dict(sorted(Counter(f'{r["split"]}/{r["label"]}' for r in rows).items())),
               "unreadable": sum(bool(r["error"]) for r in rows),
               "duplicate_groups": sum(len(g) > 1 for g in grouped.values()),
               "sample_rates": dict(sorted(Counter(f'{r["split"]}/{r["sample_rate"]}' for r in rows if not r["error"]).items())),
               "limitations": "Decoded exact sample equality only; identity, provenance and official split completeness are not established."}
    (output / "inventory_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("reports/inventory"))
    args = parser.parse_args()
    inventory(args.data_root, args.output)
