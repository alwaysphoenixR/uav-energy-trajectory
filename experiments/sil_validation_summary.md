# Closed-Loop Impairment-Injection SIL Validation Summary (6 Jammers)

Injected SIL impairments: pos Gaussian noise (std=2.5 m) + random-walk drift (std=0.02 m/step), 10% packet drop (ZOH), 2-step control delay, 1st-order actuator lag (alpha=0.65, scale=0.92), horizon <= 1200 steps.

## (a) Nominal 6-Jammer Scenario (Seed 42)

| Method | Succ. (%) | Data (Mbit) | Energy (kJ) | EE (Mbit/kJ) | Steps | Pkt Loss (%) | Viols | Alt. Env (m) | Peak v / a | mean / max beta |
|---|---|---|---|---|---|---|---|---|---|---|
| Residual QiER (Seed 42) | 100.0% | 23.74 | 10.46 | 2.270 | 379 | 11.6% | 116 | [20.0, 55.3] | 15.00 / 4.58 | 0.117 / 0.336 |
| Residual QiER (5-Seed Mean) | 100.0% | 26.23 | 10.61 | 2.462 | 386 | 11.5% | 116.4 | [20.0, 55.3] | 15.00 / 4.60 | 0.120 / 0.845 |
| NMPC-only (v4) | 100.0% | 23.04 | 10.41 | 2.213 | 377 | 11.7% | 103 | [20.0, 50.1] | 15.00 / 4.54 | -- |
| Direct QiER (6j) | 100.0% | 7.85 | 11.41 | 0.688 | 421 | 11.6% | 137 | [20.0, 45.4] | 15.00 / 4.60 | -- |

## (b) 10-Map Unseen Randomized 6-Jammer Sweep (Seeds 500-509, Mean +- 95% CI)

| Method | Succ. (%) | Data (Mbit) | Energy (kJ) | EE (Mbit/kJ) | Steps | Pkt Loss (%) | Viols | Alt. Env (m) | Peak v / a | mean / max beta |
|---|---|---|---|---|---|---|---|---|---|---|
| Residual QiER (Seed 42) | 100.0 +- 0.0 | 28.92 +- 6.10 | 10.49 +- 0.03 | 2.757 +- 0.582 | 380.2 | 9.6% | 119.00 | [20.0, 52.4] | 15.00 / 4.59 | 0.114 / 0.464 |
| Residual QiER (5-Seed) | 100.0 +- 0.0 | 29.92 +- 6.30 | 10.55 +- 0.06 | 2.834 +- 0.601 | 383.1 | 9.7% | 117.00 | [20.0, 56.3] | 15.00 / 4.60 | 0.117 / 0.824 |
| NMPC-only (v4) | 100.0 +- 0.0 | 28.73 +- 5.78 | 10.44 +- 0.03 | 2.751 +- 0.554 | 378.2 | 9.7% | 106.30 | [20.0, 50.2] | 15.00 / 4.59 | -- |
| Direct QiER (6j) | 90.0 +- 22.6 | 22.33 +- 6.44 | 15.68 +- 4.38 | 1.471 +- 0.407 | 570.3 | 9.5% | 229.30 | [20.0, 88.9] | 15.00 / 4.60 | -- |
