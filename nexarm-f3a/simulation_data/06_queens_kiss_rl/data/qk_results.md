# Queens Kiss - Vision-BC / Vision-SAC / Vision-Residual-SAC

Figure: `qk_learning_curves.png`. Success = all checks of QueensKissChecker (Queen upright on e5, King in the box, bystanders, no board penetration) on 50 fixed randomized evaluation episodes.

| method | seeds | start | final (mean +- std) | best | final return |
|---|---|---|---|---|---|
| Vision-BC -> Vision-SAC | 3 | 45 % | 41 +- 9 % | 75 % | 8.24 |
| Vision-Residual-SAC | 3 | 0 % | 61 +- 7 % | 79 % | 14.48 |
| Vision-BC | 3 | nan % | 44 +- 3 % | nan % | 7.59 |
