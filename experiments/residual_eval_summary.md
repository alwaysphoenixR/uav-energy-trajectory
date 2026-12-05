# Phase 1 Residual QiER-SAC-NMPC Evaluation Summary

## (a) Nominal 4-Jammer Seed-42 Comparison (Projected NMPC Parity)

| Method | Succ. (%) | Data (Mbit) | Energy (kJ) | EE (Mbit/kJ) | Time (s) | RMS Jerk | Viols | CPU (ms) |
|---|---|---|---|---|---|---|---|---|
| Residual QiER-SAC-NMPC | 100.0% | 33.78 | 10.39 | 3.252 | 75.2 | 3.21 | 0 | 1.70 |
| Residual Uniform-SAC-NMPC | 100.0% | 33.53 | 10.46 | 3.206 | 75.6 | 2.62 | 0 | 1.97 |
| Direct QiER-SAC-NMPC | 100.0% | 33.92 | 10.55 | 3.216 | 76.4 | 2.30 | 0 | 3.01 |
| Ablation (Energy-SAC-NMPC, Uniform) | 100.0% | 32.03 | 10.48 | 3.056 | 75.8 | 4.77 | 0 | 3.25 |
| Wang et al. Repro (PPO-NMPC) | 100.0% | 15.88 | 10.47 | 1.516 | 75.8 | 1.32 | 0 | 2.37 |
| NMPC-only | 100.0% | 27.10 | 10.35 | 2.619 | 74.8 | 1.16 | 0 | 0.98 |
| PSO | 100.0% | 21.57 | 10.34 | 2.087 | 74.8 | 4.42 | 0 | 16.26 |
| IBUR | 100.0% | 22.92 | 10.83 | 2.117 | 81.4 | 18.98 | 3 | 0.27 |
| SPOC | 100.0% | 23.07 | 10.95 | 2.108 | 83.0 | 20.85 | 0 | 0.35 |

## (b) 30 Paired Randomized 6-Jammer Scenarios (Mean +- 95% Student-t CI)

| Method | Succ. (%) | Data (Mbit) | Energy (kJ) | EE (Mbit/kJ) | Time (s) | Viols | p_Holm (EE) |
|---|---|---|---|---|---|---|---|
| Residual QiER-SAC-NMPC | 100.0 +- 0.0 | 30.90 +- 3.60 | 10.41 +- 0.02 | 2.968 +- 0.344 | 75.3 +- 0.2 | 0.00 +- 0.00 | -- |
| Residual Uniform-SAC-NMPC | 100.0 +- 0.0 | 32.96 +- 4.09 | 10.60 +- 0.17 | 3.100 +- 0.367 | 76.8 +- 1.1 | 0.00 +- 0.00 | 0.1679 |
| NMPC-only | 100.0 +- 0.0 | 29.45 +- 3.30 | 10.37 +- 0.02 | 2.839 +- 0.316 | 75.0 +- 0.2 | 0.00 +- 0.00 | 0.0073 |
| Direct QiER-SAC-NMPC | 86.7 +- 12.9 | 18.64 +- 3.17 | 12.37 +- 0.75 | 1.501 +- 0.252 | 89.7 +- 5.1 | 0.00 +- 0.00 | <1e-4 |
| Direct Uniform-SAC-NMPC | 93.3 +- 9.5 | 18.39 +- 2.85 | 12.08 +- 0.69 | 1.553 +- 0.257 | 87.8 +- 5.0 | 0.00 +- 0.00 | <1e-4 |
| Wang PPO-NMPC | 30.0 +- 17.4 | 17.71 +- 1.71 | 15.94 +- 0.98 | 1.145 +- 0.139 | 109.8 +- 6.0 | 0.00 +- 0.00 | <1e-4 |
| PSO | 100.0 +- 0.0 | 27.94 +- 2.82 | 10.35 +- 0.01 | 2.699 +- 0.272 | 74.9 +- 0.1 | 0.00 +- 0.00 | 0.0083 |
| IBUR | 100.0 +- 0.0 | 29.10 +- 3.05 | 10.87 +- 0.01 | 2.677 +- 0.281 | 81.7 +- 0.1 | 8.20 +- 1.87 | 0.0083 |
| SPOC | 100.0 +- 0.0 | 29.64 +- 3.05 | 10.97 +- 0.02 | 2.701 +- 0.278 | 83.1 +- 0.2 | 1.50 +- 0.61 | 0.0090 |

- **Residual QiER-SAC-NMPC > NMPC-only (EE):** 25/30 maps (ties=0, losses=5, median ΔEE=+0.129, max ΔEE=+0.573 on Seed 523)
- **Residual Uniform-SAC-NMPC > NMPC-only (EE):** 26/30 maps (ties=0, losses=4, median ΔEE=+0.276, max ΔEE=+1.212 on Seed 517)

## (c) Multi-Seed 6-Jammer Robustness Across Available Seeds (30 Scenarios Each)

| Method | Seeds | Succ. (%) | Data (Mbit) | EE (Mbit/kJ) | Viols/ep |
|---|---|---|---|---|---|
| Residual QiER-SAC-NMPC | [2032, 2033, 2034, 2035, 42] | 100.0 +- 0.0 | 31.69 +- 2.02 | 3.020 +- 0.165 | 0.000 |
| Residual Uniform-SAC-NMPC | [2032, 2033, 2034, 2035, 42] | 100.0 +- 0.0 | 32.15 +- 2.07 | 3.043 +- 0.177 | 0.000 |

## (d) Seed-Averaged (5 Seeds) 30-Scenario Paired Comparison (Mean +- 95% Student-t CI)

| Method | Succ. (%) | Data (Mbit) | Energy (kJ) | EE (Mbit/kJ) | Time (s) | Viols | p_Holm (EE) |
|---|---|---|---|---|---|---|---|
| Residual QiER-SAC-NMPC | 100.0 +- 0.0 | 31.69 +- 3.73 | 10.48 +- 0.04 | 3.020 +- 0.354 | 75.8 +- 0.3 | 0.00 +- 0.00 | -- |
| Residual Uniform-SAC-NMPC | 100.0 +- 0.0 | 32.15 +- 3.72 | 10.53 +- 0.06 | 3.043 +- 0.343 | 76.4 +- 0.5 | 0.00 +- 0.00 | 0.5648 |
| NMPC-only | 100.0 +- 0.0 | 29.45 +- 3.30 | 10.37 +- 0.02 | 2.839 +- 0.316 | 75.0 +- 0.2 | 0.00 +- 0.00 | <1e-4 |
| Direct QiER-SAC-NMPC | 86.7 +- 12.9 | 18.64 +- 3.17 | 12.37 +- 0.75 | 1.501 +- 0.252 | 89.7 +- 5.1 | 0.00 +- 0.00 | <1e-4 |
| Direct Uniform-SAC-NMPC | 93.3 +- 9.5 | 18.39 +- 2.85 | 12.08 +- 0.69 | 1.553 +- 0.257 | 87.8 +- 5.0 | 0.00 +- 0.00 | <1e-4 |
| Wang PPO-NMPC | 30.0 +- 17.4 | 17.71 +- 1.71 | 15.94 +- 0.98 | 1.145 +- 0.139 | 109.8 +- 6.0 | 0.00 +- 0.00 | <1e-4 |
| PSO | 100.0 +- 0.0 | 27.94 +- 2.82 | 10.35 +- 0.01 | 2.699 +- 0.272 | 74.9 +- 0.1 | 0.00 +- 0.00 | 4.85e-04 |
| IBUR | 100.0 +- 0.0 | 29.10 +- 3.05 | 10.87 +- 0.01 | 2.677 +- 0.281 | 81.7 +- 0.1 | 8.20 +- 1.87 | 4.85e-04 |
| SPOC | 100.0 +- 0.0 | 29.64 +- 3.05 | 10.97 +- 0.02 | 2.701 +- 0.278 | 83.1 +- 0.2 | 1.50 +- 0.61 | 6.14e-04 |

- **5-Seed Residual QiER-SAC-NMPC > NMPC-only (EE):** 27/30 maps (ties=0, losses=3, median ΔEE=+0.172, max ΔEE=+0.797 on Seed 517)
- **5-Seed Residual Uniform-SAC-NMPC > NMPC-only (EE):** 23/30 maps (ties=0, losses=7, median ΔEE=+0.201, max ΔEE=+0.778 on Seed 513)
- **15-Map Validation NMPC-only (v4) Mean EE:** 3.0434 Mbit/kJ

