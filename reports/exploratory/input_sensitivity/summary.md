# Input sensitivity of the main runs (post hoc, exploratory)

Δ = metric(variant) − metric(unchanged inputs), same run and clips, in percentage points.
Selected checkpoints only. A direction is *consistent* only if all three seeds agree in sign.
These are sensitivity measurements on fixed models, not corrected results.

## level: clean_test (all clips)

| Condition | ΔEER per seed (pp) | mean ΔEER | ΔAUC per seed (pp) | direction |
|---|---|---:|---|---|
| baseline | -0.4, +0.9, +2.8 | +1.1 | +1.1, -1.1, -3.9 | mixed |
| room | -1.1, +0.9, +2.0 | +0.6 | +0.3, -0.7, -0.5 | mixed |
| noise | +3.3, +2.8, +2.8 | +2.9 | -3.7, -4.1, -4.2 | consistent increase |
| device | +0.0, +2.2, +3.1 | +1.8 | -0.4, -3.1, -2.4 | mixed |
| codec | -0.4, +1.1, +1.7 | +0.8 | +0.7, -0.8, -1.1 | mixed |
| full | +2.0, -0.0, +1.8 | +1.3 | -2.5, +0.8, -0.9 | mixed |

## level: replay_test (all clips)

| Condition | ΔEER per seed (pp) | mean ΔEER | ΔAUC per seed (pp) | direction |
|---|---|---:|---|---|
| baseline | +3.4, +9.8, +11.3 | +8.2 | -9.4, -11.8, -10.7 | consistent increase |
| room | +5.1, +12.7, +6.6 | +8.2 | -5.9, -11.7, -4.7 | consistent increase |
| noise | +8.3, +8.3, +3.4 | +6.7 | -12.1, -11.7, -8.4 | consistent increase |
| device | +5.9, +5.9, +7.6 | +6.5 | -8.3, -7.8, -6.8 | consistent increase |
| codec | +1.0, +4.4, +3.9 | +3.1 | -1.7, -4.0, -5.2 | consistent increase |
| full | +8.6, -0.5, +0.7 | +2.9 | -13.0, +0.1, -1.9 | mixed |

## level: replay_test (padded clips)

| Condition | ΔEER per seed (pp) | mean ΔEER | ΔAUC per seed (pp) | direction |
|---|---|---:|---|---|
| baseline | +3.4, +9.2, +10.8 | +7.8 | -9.5, -11.5, -10.6 | consistent increase |
| room | +4.5, +12.3, +6.8 | +7.9 | -5.1, -11.0, -4.5 | consistent increase |
| noise | +8.1, +8.3, +3.5 | +6.6 | -11.9, -11.5, -8.6 | consistent increase |
| device | +6.5, +5.4, +6.8 | +6.3 | -8.3, -7.5, -6.7 | consistent increase |
| codec | +1.0, +4.1, +4.5 | +3.2 | -1.9, -3.9, -5.4 | consistent increase |
| full | +8.2, -0.8, +0.7 | +2.7 | -12.7, +0.4, -1.8 | mixed |

## zero_padding: replay_test (all clips)

| Condition | ΔEER per seed (pp) | mean ΔEER | ΔAUC per seed (pp) | direction |
|---|---|---:|---|---|
| baseline | +1.0, +2.0, +0.7 | +1.2 | -1.7, -1.7, -0.9 | consistent increase |
| room | +2.2, +2.0, +2.5 | +2.2 | -1.8, -1.6, -0.9 | consistent increase |
| noise | -1.0, -2.7, -2.2 | -2.0 | -0.1, +0.7, +1.4 | consistent decrease |
| device | +1.5, +0.2, +2.2 | +1.3 | -1.1, -0.2, -1.2 | consistent increase |
| codec | -1.2, +1.5, -0.2 | +0.0 | +0.4, -0.2, -0.1 | mixed |
| full | +1.5, +2.0, +1.2 | +1.6 | -1.3, -0.7, -2.4 | consistent increase |

## zero_padding: replay_test (padded clips)

| Condition | ΔEER per seed (pp) | mean ΔEER | ΔAUC per seed (pp) | direction |
|---|---|---:|---|---|
| baseline | +1.2, +2.6, +0.5 | +1.4 | -2.0, -1.9, -0.9 | consistent increase |
| room | +2.3, +2.0, +2.5 | +2.3 | -2.0, -1.7, -0.9 | consistent increase |
| noise | -0.8, -2.0, -1.8 | -1.6 | -0.4, +0.3, +1.4 | consistent decrease |
| device | +2.0, +1.3, +2.8 | +2.0 | -1.6, -0.5, -1.5 | consistent increase |
| codec | -1.3, +1.3, +0.0 | +0.0 | +0.3, -0.3, -0.1 | mixed |
| full | +1.4, +2.3, +2.0 | +1.9 | -1.6, -1.1, -2.7 | consistent increase |

## lowpass_7k: clean_test (all clips)

| Condition | ΔEER per seed (pp) | mean ΔEER | ΔAUC per seed (pp) | direction |
|---|---|---:|---|---|
| baseline | +8.3, +1.7, +9.0 | +6.3 | -9.9, -3.4, -12.8 | consistent increase |
| room | +15.3, +16.5, +24.6 | +18.8 | -11.1, -13.7, -16.4 | consistent increase |
| noise | +5.1, +2.9, -1.8 | +2.1 | -6.1, -4.5, +2.6 | mixed |
| device | +9.4, +2.2, +7.5 | +6.4 | -10.6, -2.1, -8.9 | consistent increase |
| codec | +3.5, +0.7, +1.5 | +1.9 | -6.2, -0.9, -1.1 | consistent increase |
| full | +2.4, -2.9, -4.8 | -1.8 | -2.5, +5.9, +8.3 | mixed |

## lowpass_7k: replay_test (all clips)

| Condition | ΔEER per seed (pp) | mean ΔEER | ΔAUC per seed (pp) | direction |
|---|---|---:|---|---|
| baseline | -7.4, -1.5, -1.2 | -3.3 | +7.9, +3.0, +1.3 | consistent decrease |
| room | -2.7, +1.2, +1.0 | -0.2 | +2.3, -0.4, -0.2 | mixed |
| noise | -9.3, -13.0, -9.1 | -10.5 | +12.9, +17.2, +12.3 | consistent decrease |
| device | -3.9, -4.4, -2.5 | -3.6 | +5.3, +4.1, +3.2 | consistent decrease |
| codec | -6.9, -3.7, -7.1 | -5.9 | +8.1, +5.5, +5.9 | consistent decrease |
| full | -8.1, -14.7, -10.0 | -10.9 | +8.1, +18.5, +8.5 | consistent decrease |

## lowpass_7k: replay_test (padded clips)

| Condition | ΔEER per seed (pp) | mean ΔEER | ΔAUC per seed (pp) | direction |
|---|---|---:|---|---|
| baseline | -7.9, -1.3, -2.0 | -3.7 | +8.0, +3.0, +1.4 | consistent decrease |
| room | -2.7, +0.8, +1.1 | -0.3 | +2.3, -0.4, -0.2 | mixed |
| noise | -9.5, -12.9, -9.8 | -10.7 | +13.5, +17.5, +12.8 | consistent decrease |
| device | -3.0, -4.0, -2.0 | -3.0 | +5.3, +4.0, +3.2 | consistent decrease |
| codec | -7.0, -4.2, -7.1 | -6.1 | +8.4, +5.7, +6.2 | consistent decrease |
| full | -8.4, -15.0, -10.0 | -11.1 | +8.4, +18.8, +8.5 | consistent decrease |
