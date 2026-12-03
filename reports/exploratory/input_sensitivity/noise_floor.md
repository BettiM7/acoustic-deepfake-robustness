# Rough noise-floor estimate (post hoc, descriptive)

Per clip: ratio of the 90th to the 10th percentile of 25 ms frame energy over the non-padded part, in dB.
FoR clips are silence-trimmed, so the low percentile is often still speech: this is a rough
lower bound on SNR, not a measured SNR. Training noise was mixed at 10–30 dB SNR.

| Split | Label | n | median (dB) | IQR (dB) |
|---|---|---:|---:|---|
| train | real | 2000 | 23.6 | 19.7–29.4 |
| train | fake | 2000 | 25.7 | 19.7–35.5 |
| clean_test | real | 544 | 23.3 | 19.5–27.8 |
| clean_test | fake | 544 | 21.6 | 18.4–25.6 |
| replay_test | real | 408 | 25.0 | 20.9–28.3 |
| replay_test | fake | 408 | 23.6 | 20.9–26.2 |
