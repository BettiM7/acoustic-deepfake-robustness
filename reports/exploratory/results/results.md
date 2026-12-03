# Exploratory training conditions (post hoc)

Selected checkpoint (lowest clean-validation loss). Fake is the positive class. Δ is the paired
per-seed difference in percentage points; *consistent* only if all three seeds agree in sign.
No significance is claimed. These runs were designed after the held-out sets had been scored.

## Mean over seeds

| Condition | Clean val. EER | Clean test EER | Clean test AUC | Replay EER | Replay AUC | Replay bal. acc. | Replay fake-as-real | Replay real-as-fake |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.0 | 34.5 | 70.7 | 26.1 | 81.4 | 50.0 | 100.0 | 0.0 |
| room | 0.1 | 6.4 | 98.2 | 15.1 | 91.4 | 51.6 | 96.3 | 0.5 |
| noise | 0.2 | 46.8 | 54.4 | 44.3 | 58.6 | 50.0 | 99.6 | 0.3 |
| full | 0.5 | 29.1 | 77.2 | 28.8 | 78.7 | 57.3 | 83.0 | 2.5 |
| synthetic_room (exploratory) | 0.2 | 5.3 | 98.6 | 16.1 | 91.2 | 50.6 | 98.8 | 0.1 |
| full_without_noise (exploratory) | 0.5 | 25.9 | 81.6 | 33.7 | 71.3 | 52.0 | 94.0 | 2.0 |
| noise_lowpass (exploratory) | 0.2 | 46.6 | 54.7 | 39.1 | 66.4 | 50.9 | 98.1 | 0.2 |

## Per-seed EER (%)

| Condition | Split | seed 0 | seed 42 | seed 1234 |
|---|---|---:|---:|---:|
| baseline | validation | 0.0 | 0.0 | 0.0 |
| baseline | clean_test | 34.7 | 39.9 | 28.9 |
| baseline | replay_test | 33.8 | 26.7 | 17.9 |
| room | validation | 0.2 | 0.0 | 0.2 |
| room | clean_test | 7.4 | 8.1 | 3.9 |
| room | replay_test | 20.3 | 15.0 | 10.0 |
| noise | validation | 0.2 | 0.2 | 0.2 |
| noise | clean_test | 43.0 | 49.4 | 47.8 |
| noise | replay_test | 40.7 | 45.8 | 46.3 |
| full | validation | 0.4 | 0.6 | 0.6 |
| full | clean_test | 26.5 | 32.4 | 28.5 |
| full | replay_test | 27.0 | 35.3 | 24.3 |
| synthetic_room | validation | 0.2 | 0.2 | 0.2 |
| synthetic_room | clean_test | 7.0 | 5.3 | 3.7 |
| synthetic_room | replay_test | 23.3 | 14.0 | 11.0 |
| full_without_noise | validation | 0.4 | 0.6 | 0.4 |
| full_without_noise | clean_test | 24.3 | 28.1 | 25.4 |
| full_without_noise | replay_test | 32.6 | 36.3 | 32.1 |
| noise_lowpass | validation | 0.2 | 0.2 | 0.2 |
| noise_lowpass | clean_test | 37.7 | 58.3 | 43.9 |
| noise_lowpass | replay_test | 37.7 | 48.3 | 31.4 |

## Predeclared paired comparisons

| Condition − reference | Split | ΔEER per seed (pp) | mean | direction | ΔAUC per seed (pp) |
|---|---|---|---:|---|---|
| synthetic_room − room | clean_test | -0.4, -2.8, -0.2 | -1.1 | consistent decrease | -0.4, +1.7, +0.1 |
| synthetic_room − room | replay_test | +2.9, -1.0, +1.0 | +1.0 | mixed | -1.7, +1.5, -0.5 |
| synthetic_room − baseline | clean_test | -27.8, -34.6, -25.2 | -29.2 | consistent decrease | +28.4, +35.1, +20.4 |
| synthetic_room − baseline | replay_test | -10.5, -12.7, -6.9 | -10.0 | consistent decrease | +11.4, +13.0, +5.1 |
| full_without_noise − full | clean_test | -2.2, -4.2, -3.1 | -3.2 | consistent decrease | +2.5, +5.3, +5.2 |
| full_without_noise − full | replay_test | +5.6, +1.0, +7.8 | +4.8 | consistent increase | -8.1, -1.7, -12.3 |
| full_without_noise − room | clean_test | +16.9, +20.0, +21.5 | +19.5 | consistent increase | -15.3, -17.2, -17.3 |
| full_without_noise − room | replay_test | +12.3, +21.3, +22.1 | +18.5 | consistent increase | -13.8, -23.9, -22.6 |
| full_without_noise − baseline | clean_test | -10.5, -11.8, -3.5 | -8.6 | consistent decrease | +13.4, +16.3, +3.0 |
| full_without_noise − baseline | replay_test | -1.2, +9.6, +14.2 | +7.5 | mixed | -0.8, -12.4, -17.1 |
| noise_lowpass − noise | clean_test | -5.3, +8.8, -3.9 | -0.1 | mixed | +8.3, -12.9, +5.6 |
| noise_lowpass − noise | replay_test | -2.9, +2.5, -15.0 | -5.1 | mixed | +4.8, -0.4, +19.2 |
| noise_lowpass − baseline | clean_test | +2.9, +18.4, +15.1 | +12.1 | consistent increase | -2.3, -25.9, -19.8 |
| noise_lowpass − baseline | replay_test | +3.9, +21.6, +13.5 | +13.0 | consistent increase | -6.4, -25.3, -13.4 |
