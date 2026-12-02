# Augmentation timing

On this Apple M4 Pro, the median times below were measured with `perf_counter`
on 12 preloaded two-second training clips (six real, six fake), with two
untimed warm-up clips per stage and augmentation forced on. They describe this
small local measurement, not expected end-to-end training speed.

| Operation | Median ms per 2 s clip |
|---|---:|
| Speaker filter | 0.38 |
| RIR convolution | 0.58 |
| Noise mix | 0.23 |
| Microphone filter | 0.38 |
| Speaker and microphone filters | 0.75 |
| Opus round trip, 24 kbps | 58.31 |
| Full chain, online Opus | 61.18 |

The individual stage calls use fixed filter midpoints, a 20 dB mix-point SNR,
one selected RIR and one reviewed noise file. The full chain samples its
parameters with seed 42, including 12, 24 and 48 kbps; its 12 measured calls
used these bitrates 6, 4 and 2 times respectively. One full-chain output was
attenuated before the codec and none after it. These counts cover only the
timing sample. The results are not a systematic runtime study across assets.

Clip and asset loading and feature computation are excluded. Opus includes
FFmpeg process startup and pipe I/O. The full chain performs Opus online after
the acoustic stages; the separate codec-only condition has cached variants,
whose loading time is not measured here. The raw timing records are in
`augmentation_timing_samples.csv` and metadata and medians are in
`augmentation_timing.json`. This measurement was refreshed after consolidating
the default settings into `configs/experiment.yaml`; its configuration hash is
recorded in the JSON. The recorded medians were recomputed from the CSV,
and all 12 clips were checked against the training manifest. Run
`python scripts/benchmark.py` from the project root to reproduce the procedure;
new timing values will vary with system load.
