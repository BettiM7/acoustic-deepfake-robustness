# Augmentation timing

Measured on an Apple M4 Pro with `perf_counter` on 40 preloaded two-second training
clips (20 real, 20 fake). Each stage had two untimed warm-up calls and augmentation was
forced on. The medians describe this local measurement, not end-to-end training speed.
They were refreshed on 2026-12-03 with `python scripts/benchmark.py`
(default 20 clips per class), replacing an earlier 12-clip sample.

| Operation | Median ms per 2 s clip | Interquartile range (ms) |
|---|---:|---:|
| Speaker filter | 0.37 | 0.37–0.38 |
| RIR convolution | 0.59 | 0.59–0.60 |
| Noise mix | 0.24 | 0.23–0.24 |
| Microphone filter | 0.37 | 0.37–0.38 |
| Speaker and microphone filters | 0.75 | 0.75–0.76 |
| Opus round trip, 24 kbps (online FFmpeg) | 55.38 | 55.04–55.80 |
| Opus 24 kbps, load cached variant | 0.65 | 0.56–0.73 |
| Full chain, online Opus | 59.03 | 58.55–59.62 |

The Opus round trip accounts for almost all of the full chain's time. The run includes
FFmpeg process startup and pipe I/O, which likely dominate for a 2 s clip; this was not
measured separately. That is why codec-only training reads precomputed variants
(the cache-load row: read from disk plus a SHA-256 integrity check). The full chain
cannot use the cache, because its codec input is the freshly augmented signal. It
encodes online after the acoustic stages.

The individual stage calls use fixed filter midpoints, a 20 dB mix-point SNR, one
selected RIR and one reviewed noise file. The full chain samples its parameters with
seed 42. Its 40 calls used 12, 24 and 48 kbps 13, 17 and 10 times. Six full-chain
signals were attenuated by the 0.99 peak ceiling before the codec and three after it.
These counts cover only the timing sample. This is not a systematic runtime study
across assets.

Clip and asset loading and feature computation are excluded. For comparison, the
log-mel feature takes a median 0.15 ms and the model forward pass 1.06 ms per clip
(`reports/pipeline/model_measurement.json`). Raw records are in
`augmentation_timing_samples.csv`, and metadata (CPU, FFmpeg build, configuration and
manifest hashes) and medians are in `augmentation_timing.json`. Repeated runs will vary
with system load.
