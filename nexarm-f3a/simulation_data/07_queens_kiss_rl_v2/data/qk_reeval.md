# Queens Kiss re-evaluation on 200 fresh scenarios per seed (eval seed 9000)

| method | checkpoint | seeds | success per seed | pooled | phase 1 (mean) | z vs BC | p |
|---|---|---|---|---|---|---|---|
| bc | final | 3 | 44 / 51 / 60 % | 310/600 = 51.7 % | 83 % | +nan | nan |
| sac | final | 3 | 65 / 72 / 60 % | 393/600 = 65.5 % | 86 % | +4.86 | 0.0000 |
| sac | best | 3 | 68 / 68 / 62 % | 394/600 = 65.7 % | 86 % | +4.92 | 0.0000 |
| residual | final | 7 | 56 / 54 / 66 / 62 / 66 / 59 / 62 % | 849/1400 = 60.6 % | 83 % | +3.73 | 0.0002 |
| residual | best | 7 | 56 / 52 / 74 / 64 / 59 / 59 / 62 % | 854/1400 = 61.0 % | 85 % | +3.88 | 0.0001 |

best = checkpoint with the highest success on the 50 training-eval scenarios (seed 7000); its fresh score shows how much that selection inflated the number.
