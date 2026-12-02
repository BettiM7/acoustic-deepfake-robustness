"""Measure the CNN's size and CPU inference time; writes reports/pipeline/model_measurement.json.

Synthetic input, batch 1, one thread. Model-only and feature-only timings are
reported separately; audio loading is excluded.
"""
import argparse
import io
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from acoustic_deepfake_robustness.config import AUDIO, config_digest, CONFIG
from acoustic_deepfake_robustness.features import LogMel
from acoustic_deepfake_robustness.model import SpeechCNN
from acoustic_deepfake_robustness.train import environment_info


def timed(function, argument, repeats, warmup=5):
    with torch.no_grad():
        for _ in range(warmup):
            function(argument)
        times = []
        for _ in range(repeats):
            start = perf_counter()
            function(argument)
            times.append((perf_counter() - start) * 1000)
    return times


def main(output: Path, repeats: int):
    if output.exists():
        raise FileExistsError(f'{output} exists; choose a new path or remove it deliberately')
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model, feature = SpeechCNN().eval(), LogMel()
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    waveform = torch.randn(1, AUDIO['samples']) * .1
    features = feature(waveform).unsqueeze(1)
    model_ms = timed(model, features, repeats)
    feature_ms = timed(feature, waveform, repeats)
    result = {'parameter_count': sum(p.numel() for p in model.parameters()),
              'state_dict_bytes': buffer.getbuffer().nbytes,
              'input_shape': list(features.shape),
              'median_model_only_ms_per_clip': median(model_ms),
              'median_features_only_ms_per_clip': median(feature_ms),
              'model_measurements_ms': model_ms, 'feature_measurements_ms': feature_ms,
              'resolved_config_sha256': config_digest(CONFIG),
              'environment': environment_info(),
              'note': 'Synthetic input, batch 1, one thread, after 5 warm-up calls; '
                      'excludes audio loading. Untrained weights; timing does not depend on them.'}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if not k.endswith('measurements_ms')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('reports/pipeline/model_measurement.json'))
    parser.add_argument('--repeats', type=int, default=30)
    args = parser.parse_args()
    main(args.output, args.repeats)
