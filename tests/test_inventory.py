import csv
import importlib.util
from pathlib import Path

import numpy as np
import soundfile as sf

spec = importlib.util.spec_from_file_location("inventory_dataset", Path(__file__).parents[1] / "scripts/inventory_dataset.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_inventory_finds_cross_split_decoded_duplicates(tmp_path):
    root = tmp_path / "data"
    for subdir in module.SPLITS.values():
        for label in ("real", "fake"):
            (root / subdir / label).mkdir(parents=True)
    samples = np.array([0, 0.25, -0.25], dtype=np.float32)
    sf.write(root / module.SPLITS["train"] / "real" / "a.wav", samples, 16000)
    sf.write(root / module.SPLITS["clean_test"] / "real" / "b.wav", samples, 16000)
    output = tmp_path / "report"
    module.inventory(root, output)
    with (output / "duplicates.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert {row["split"] for row in rows} == {"train", "clean_test"}
    assert len({row["audio_sha256"] for row in rows}) == 1
