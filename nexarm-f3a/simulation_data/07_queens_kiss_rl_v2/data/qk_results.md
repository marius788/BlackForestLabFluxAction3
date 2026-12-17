# Queens Kiss - Vision-BC / Vision-SAC / Vision-Residual-SAC

Figure: `qk_learning_curves.png`. Success = all checks of QueensKissChecker (Queen upright on e5, King in the box, bystanders, no board penetration) on 50 fixed randomized evaluation episodes.

| method | seeds | start | final (mean +- std) | best | final return |
|---|---|---|---|---|---|
| Vision-BC -> Vision-SAC | 3 | 61 % | 71 +- 4 % | 75 % | 23.59 |
| Vision-Residual-SAC | 7 | 0 % | 64 +- 6 % | 71 % | 20.69 |
| Vision-BC | 3 | nan % | 61 +- 11 % | nan % | 16.80 |
