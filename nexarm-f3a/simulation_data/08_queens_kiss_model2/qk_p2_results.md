# Queens Kiss model 2: results

Success rate on 200 fresh scenarios (eval seed 9100) per fixed King measurement error.

| | 0 mm / 0° | 5 mm / 10° | 5 mm / 25° | 10 mm / 35° |
|---|---|---|---|---|
| base without RL | 74.0 % | 72.0 % | 70.0 % | 59.0 % |
| residual SAC, trained with measurement error, final (5 seeds) | 81.9 % (80-85) | 81.0 % (78-86) | 75.9 % (74-79) | 64.0 % (62-66) |
| residual SAC, trained with measurement error, best (5 seeds) | 79.5 % (76-86) | 80.4 % (76-84) | 74.2 % (70-76) | 58.8 % (52-62) |
| residual SAC, trained without measurement error, final (3 seeds) | 87.5 % (86-88) | 80.0 % (77-82) | 73.2 % (68-78) | 59.7 % (58-62) |
| residual SAC, trained without measurement error, best (2 seeds) | 86.5 % (86-87) | 81.5 % (80-83) | 74.5 % (74-75) | 57.5 % (57-58) |

Brackets: range over seeds. 'best' = training checkpoint with the highest 50-scenario training eval.

## Learning curve (mean training-eval success per 250k-step window, all seeds)

| steps | trained with measurement error | trained without |
|---|---|---|
| 0.00-0.25 M | 62.8 % | 79.7 % |
| 0.25-0.50 M | 65.4 % | 82.0 % |
| 0.50-0.75 M | 68.2 % | 83.0 % |
| 0.75-1.00 M | 68.9 % | 84.2 % |
| 1.00-1.25 M | 70.3 % | 85.1 % |
| 1.25-1.50 M | 71.1 % | 85.2 % |
| 1.50-1.75 M | 70.7 % | 84.5 % |
| 1.75-2.00 M | 70.7 % | 84.8 % |
| 2.00-2.25 M | 71.2 % | 83.3 % |

Missing sweeps: qk_p2_residual_nonoise/seed2 best
