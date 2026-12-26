# Queens Kiss V2 policies

Trained vision policies of the Queens Kiss V2 run (2026-12-17, SZTU Slurm jobs 340-345, 354, 355; code 0694827 and a2e1f31),
copied byte-identical from the server `outputs/rl/`. Results and analysis: `simulation_data/Queens_Kiss_Training_V2.md`,
section 7, and `simulation_data/07_queens_kiss_rl_v2/`.

Every policy reads the scene and wrist camera (6 x 84 x 84) plus the measured joints and outputs joint deltas at 10 Hz. It needs the V2 task files in
this repo: `rl/qk_task.json` (horizon 334) and `rl/qk_tracks.npz` (75 tracks; the residual policies use them as their base controller).
`args.json` holds the training arguments.

Fresh = success on 200 new randomized scenarios per seed (eval seed 9000, never used for selection), phase 1 in brackets.
Robot test = slot in `simulation_data/Queens_Kiss_Robot_Test_Protocol.md`.

| method | seed | file | steps | fresh success (phase 1) | robot test |
|---|---|---|---|---|---|
| Vision-BC | 0 | `qk_bc/seed0/policy.pt` | BC | 43.5 % (82 %) |  |
| Vision-BC | 1 | `qk_bc/seed1/policy.pt` | BC | 51.0 % (86 %) |  |
| Vision-BC | 2 | `qk_bc/seed2/policy.pt` | BC | 60.5 % (81 %) | A |
| BC -> Vision-SAC, BC anchor 1.0 -> 0.1 | 0 | `qk_sac/seed0/policy.pt` | 300k | 65.0 % (90 %) |  |
| BC -> Vision-SAC, BC anchor 1.0 -> 0.1 | 1 | `qk_sac/seed1/policy.pt` | 300k | 72.0 % (83 %) | C (spare) |
| BC -> Vision-SAC, BC anchor 1.0 -> 0.1 | 2 | `qk_sac/seed2/policy.pt` | 300k | 59.5 % (86 %) |  |
| BC -> Vision-SAC, BC anchor 1.0 -> 0.5 (ablation) | 0 | `ablation_sac_anchor05/seed0/policy.pt` | 300k | 61.0 % (79 %) |  |
| BC -> Vision-SAC, BC anchor 1.0 -> 0.5 (ablation) | 1 | `ablation_sac_anchor05/seed1/policy.pt` | 300k | 86.0 % (92 %) | C |
| BC -> Vision-SAC, BC anchor 1.0 -> 0.5 (ablation) | 2 | `ablation_sac_anchor05/seed2/policy.pt` | 300k | 73.0 % (95 %) |  |
| Vision-Residual-SAC | 0 | `qk_residual/seed0/policy.pt` | 300k | 55.5 % (84 %) |  |
| Vision-Residual-SAC | 1 | `qk_residual/seed1/policy.pt` | 300k | 54.0 % (83 %) |  |
| Vision-Residual-SAC | 2 | `qk_residual/seed2/policy.pt` | 300k | 66.0 % (82 %) |  |
| Vision-Residual-SAC | 3 | `qk_residual/seed3/policy.pt` | 300k | 62.5 % (81 %) |  |
| Vision-Residual-SAC | 4 | `qk_residual/seed4/policy.pt` | 600k | 76.0 % (87 %) | B |
| Vision-Residual-SAC | 4 | `qk_residual/seed4/step_300000.pt` | 300k | 65.5 % (81 %) | |
| Vision-Residual-SAC | 5 | `qk_residual/seed5/policy.pt` | 600k | 68.5 % (83 %) |  |
| Vision-Residual-SAC | 5 | `qk_residual/seed5/step_300000.pt` | 300k | 59.0 % (83 %) | |
| Vision-Residual-SAC | 6 | `qk_residual/seed6/policy.pt` | 600k | 74.5 % (86 %) |  |
| Vision-Residual-SAC | 6 | `qk_residual/seed6/step_300000.pt` | 300k | 62.0 % (86 %) | |

The `step_300000.pt` files of the 600k residual seeds are their 300k checkpoints; they count in the 300k main comparison.

## Model 1 for the real arm (2026-12-24)

`qk_real_sharp/seed2/policy.pt`: Vision-Residual-SAC for phase 1 only, trained in the `real_sharp` scene (job 804, step 70000 of 100000, code 021f54f plus
local changes). Simulation: 45 of 50 on the selection scenarios, not evaluated on fresh ones. Real arm: 4 of 7 runs fully successful, see `docs/qk_sim2real.md`.

## Networks for free squares (2026-12-25 and 2026-12-26)

Phase 1 on any pair of squares: the King falls and the Queen stands on his square. One seed each, simulation only, **not tested on the real arm**.
Final test with 200 episodes per value, details in `docs/qk_goal.md`.

| file | how it drives | 5 test pairs | 200 pairs it has never seen |
|---|---|---|---|
| `qk_goal/seed0/policy.pt` | corrects the computed base track (job 889, step 35000 of 100000) | 92 % | not tested |
| `qk_goal_no_track/seed0/policy.pt` | drives alone, without a base track (job 922, after 1280 of 32000 tries) | 88 % | 74 % |
| no network, computed base track only | | 98 % | 93 % |

The computed track alone is still better than both networks. Check `qk_goal_no_track` on real camera images before it drives the arm.

    uv run --offline --project plugin --no-sync --with mujoco python rl/qk_goal_env.py eval --policy policies/queens_kiss_v2/qk_goal_no_track/seed0/policy.pt --what track expert --pairs new --episodes 200 --workers 8

## Use

Run these commands from `nexarm-f3a/`.

Watch a policy in the MuJoCo viewer (same scenarios as the evaluation):

    uv run --offline --project plugin --no-sync --with mujoco python rl/qk_view_policy.py --policy policies/queens_kiss_v2/qk_residual/seed4/policy.pt --episodes 3

Evaluate it again in the simulator:

    uv run --offline --project plugin --no-sync --with mujoco python rl/qk_evaluate.py eval --policy policies/queens_kiss_v2/qk_residual/seed4/policy.pt --episodes 50 --workers 8

Serve it to the real arm. See the robot test protocol for the client side:

    uv run --project plugin --with mujoco --with fastapi --with uvicorn --with opencv-python-headless python cloud/server.py --qk-policy policies/queens_kiss_v2/qk_residual/seed4/policy.pt

## King measurement

Multi48 nets that measure the King on the scene camera between model 1 and model 2 (`cloud/server.py --qk-vision-weights`), optimizer state removed.

- `vision/julius_b_e003.pt` (launcher default): fine-tuned 2026-12-22 on 20k synthetic plus 291 real images, 138 of them with a standing King.
  Held-out real images: standing 26/26, lying 23/23 recognised.
- `vision/mixed_b_e001.pt`: 2026-12-21, no standing King among its real images; takes standing for lying (1/26 right).

Camera calibration: `vision/configs/scene_20261222_julius_empty_2.json`.
