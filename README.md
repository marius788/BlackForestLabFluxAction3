# BlackForestLab — FLUX.3 Action × NexArm

> **Vision-Language-Action, kalibrierter MuJoCo-Zwilling & Residual-RL auf dem eigenen 6-DOF-Tischroboter.**
> Dieses Repository vereint die komplette Pipeline für den **Hiwonder NexArm (Leader/Follower)**: F3A-kompatible Datenerfassung, **FLUX.3 Action LoRA Fine-Tuning** im SO-101-Gelenkrahmen auf **AI Galaxy**, einen physikalisch und optisch kalibrierten **MuJoCo-Digital-Twin** (V1 & V2 inkl. synthetischem LeRobot-v3.0-Export) sowie eine **Residual-SAC Reinforcement-Learning-Pipeline**, die lokal auf der Laptop-CPU über denselben Inference-Stack läuft.

<p align="center">
  <img src="assets/training/hero_montage.jpg" width="100%" alt="NexArm Trainingsdaten — Scene + Wrist: links Schachbauer, rechts Stack Boxes">
  <br>
  <em>Trainingsdaten — jeweils links: Scene-Cam (Arbeitsraum), rechts: Wrist-Cam (Greifer-Nahsicht). Links: „Schachbauer greifen“, rechts: „kleine Box auf große Box stapeln“.</em>
</p>

---

## Inhaltsverzeichnis

- [1 — Projektübersicht & Architektur](#1--projektübersicht--architektur)
- [2 — FLUX.3 Action & SO-101-Gelenkrahmen](#2--flux3-action--so-101-gelenkrahmen)
- [3 — Systemübersicht](#3--systemübersicht)
- [4 — Repository-Struktur](#4--repository-struktur)
- [5 — Hardware, Teleop & Live-View](#5--hardware-teleop--live-view)
- [6 — Datensätze & Trainingsvideos](#6--datensätze--trainingsvideos)
- [7 — Kalibrierter MuJoCo-Zwilling (V1 & V2)](#7--kalibrierter-mujoco-zwilling-v1--v2)
- [8 — Residual Reinforcement Learning (SAC)](#8--residual-reinforcement-learning-sac)
- [9 — Cloud-GPU: LoRA-Training & Inferenz auf AI Galaxy](#9--cloud-gpu-lora-training--inferenz-auf-ai-galaxy)
- [10 — Pipeline: Kalibrieren → Teleop → Aufnehmen → Inferenz](#10--pipeline-kalibrieren--teleop--aufnehmen--inferenz)
- [11 — Installation & Tests (Windows 11)](#11--installation--tests-windows-11)
- [12 — Sicherheit, Guards & Troubleshooting](#12--sicherheit-guards--troubleshooting)
- [13 — Status & Roadmap](#13--status--roadmap)
- [14 — Quellen & Lizenz](#14--quellen--lizenz)

---

## 1 — Projektübersicht & Architektur

Das Projekt verfolgt drei eng verzahnte Stränge auf derselben Hardware- und Software-Schnittstelle:

| Strang | Was | Einstieg / Doku | Status |
|---|---|---|---|
| **A. Daten & Teleop** | Leader→Follower Teleop (30 Hz, 2× USB-Kameras 640×480 AV1), nicht-blockierender Browser-Live-View (`127.0.0.1:9890`), F3A-Validator | [`nexarm-f3a/README.md`](nexarm-f3a/README.md), `5-record.cmd` | ✅ produktiv |
| **B. MuJoCo-Zwilling (V1 & V2)** | Kalibrierte Optik/ISP, nicht-magnetische Physik (4-Körper-Greifergehäuse, optionale Detail-Figuren), 10-Punkte-Physikcheck (**66/71** V2-Replays bestanden), synthetischer LeRobot-v3.0-Export (`sim-50.cmd`) & Browser-Studio (`sim-web.cmd`) | [`simulation_data/V2.md`](nexarm-f3a/simulation_data/V2.md), [`simulation_data/README.md`](nexarm-f3a/simulation_data/README.md) | ✅ kalibriert & getestet |
| **C. FLUX.3 Action (VLA + LoRA)** | Cloud-GPU-Stack für **AI Galaxy** (`A800/A100 40 GB` / `RTX 5090 32 GB`), SO-101-Frame-Umrechnung (`joint_map.py`) am Server, Checkpoint gepinnt auf `e2584b26`, `bfloat16`, Warmup & optional `--compile` | [`TRAINING_nexarm_chess_v2_so101.md`](nexarm-f3a/TRAINING_nexarm_chess_v2_so101.md), [`cloud/README.md`](nexarm-f3a/cloud/README.md) | ✅ trainingsbereit (Plan B1) |
| **D. Residual-SAC (RL)** | Basis-Controller (`DemoTracker`, 64 geprüfte V2-Demos) + begrenztes Residual-SAC mit asymmetrischem Actor-Critic & Domain Randomization; lokales Deployment via `server.py --rl-policy` ohne GPU | [`rl/README.md`](nexarm-f3a/rl/README.md), [`rl/RL_Ideen_und_Erkenntnisse.md`](nexarm-f3a/rl/RL_Ideen_und_Erkenntnisse.md) | ✅ implementiert, V2-Läufe aktiv |
| **E. Sichere Inferenz** | `cloud/client.py` mit Jump-/Step-/Span-/Range-Guards, Frame-Mismatch-Sperre, sicherem `--home`-Anfahren, Fresh-State-Check, vollständiger Run-Aufzeichnung (`outputs/runs/`) & `review_run.py` | `7-inference-dryrun.cmd`, `8-inference-execute.cmd` | ✅ getestet |

**Ergebnis:** Sprachkommandos wie *„move the white pawn from e2 to e4“* (`d2→d4`, `e2→e4`, `f2→f4`) oder *„put the small box on top of the big box“* werden entweder über **FLUX.3 Action + LoRA** (Cloud-GPU) oder über die **Residual-SAC-Policy** (lokale CPU) direkt in 6-DOF-Gelenkkommandos übersetzt und durch mehrstufige Safety-Guards am Arm abgesichert.

---

## 2 — FLUX.3 Action & SO-101-Gelenkrahmen

**FLUX.3 Action** (Black Forest Labs) ist ein Vision-Language-Action-(VLA)-Modell:

- **Input:** 8 aufeinanderfolgende Ticks (`n_obs_steps=8`) — je Tick: `scene` + `wrist` Bild (256×256 JPEG), Gelenkzustand (6 Werte: 5× Grad + Gripper 0–100), `last_command` + englischer Task-String.
- **Output:** 32 absolute Gelenkkommandos (`n_action_steps=32`, ~1 s bei 30 Hz).
- **Backbone:** Action-DiT + gefrorener Text-Encoder + Video-VAE (~25 GB zusammen, in `bfloat16` geladen):
  - [`black-forest-labs/flux-3-action-so101`](https://huggingface.co/black-forest-labs/flux-3-action-so101) (**gepinnt auf Revision `e2584b26`**, „current LeRobot calibration“)
  - [`black-forest-labs/flux-3-action-base`](https://huggingface.co/black-forest-labs/flux-3-action-base)

### Warum der SO-101-Gelenkrahmen (`config/so101_mapping.json`) entscheidend ist

Beim Fine-Tuning normalisiert LeRobot mit den Quantilen des **Checkpoints**, nicht des Datensatzes. Deshalb übersetzt der V2-Datensatz (`Mario12355/nexarm_chess_v2_so101`) alle NexArm-Gelenke per linearer Abbildung `q_so101 = s · k · q_nexarm + o` in die SO-101-Konvention (u. a. gedrehtes Vorzeichen bei `shoulder_lift`, `elbow_flex` und `gripper`).

- **`setup_remote.sh` & `galaxy.py train`** prüfen automatisch, dass die Checkpoint-Statistiken (Revision `e2584b26`) exakt zu `meta/so101_mapping.json` passen — sonst bricht das Training vor dem Start ab.
- **`cloud/server.py` (`joint_map.py`)** konvertiert bei der Inferenz automatisch an der Server-Schnittstelle zwischen NexArm-Grad und SO-101-Frame.
- **`cloud/client.py`** bleibt immer in NexArm-Grad und sperrt `--execute`, falls `config/joint_limits.json` und der gemeldete Server-Frame nicht zusammenpassen.

---

## 3 — Systemübersicht

```
┌──────────────────────────────────────────────────────────────────────────────┐
│  Laptop (Windows 11 ARM / x64-Emulation, ohne CUDA)                          │
│                                                                              │
│  NexArm Leader ───USB──┐                                                     │
│                        │  30 Hz (Teleop / Record + tools/live_view.py :9890) │
│  NexArm Follower ─USB──┤  scene + wrist (640×480) + state (6 DOF)            │
│  2× USB-Kameras ───────┘                                                     │
│            │                                                                 │
│            │  8 History-Frames (JPEG 256×256) + State + Task                 │
│            ▼                                                                 │
│  cloud/client.py                                                             │
│    • --home (15 °/s Halbkosinus in Trainings-Startpose)                      │
│    • Safety-Guards (jump / step / span / range / frame-check / fresh-state)  │
│    • Run-Recorder (outputs/runs/<zeit>_<modus>/ → review_run.py)             │
│            │                                                                 │
│            ├──► SSH-Tunnel (127.0.0.1:8000) ──► AI Galaxy GPU                │
│            │                                    cloud/server.py (FLUX.3+LoRA)│
│            │                                    • joint_map.py (SO-101↔Arm)  │
│            │                                    • Warmup / --compile / bf16  │
│            │                                                                 │
│            ├──► Lokal (127.0.0.1:8000, CPU) ──► cloud/server.py --rl-policy  │
│            │                                    rl/runtime.py (Residual-SAC) │
│            │                                                                 │
│            └──► MuJoCo-Zwilling (ohne Hardware):                             │
│                 sim.py / sim_web.py (:8080) / rl/check_deployment.py         │
└──────────────────────────────────────────────────────────────────────────────┘
```

**Regelschleife:** `observe` → `POST /predict {task, frames[8]}` → `32 Kommandos` (bzw. 3 bei 10-Hz-RL) → **Safety-Checks über den gesamten Chunk** → `send_action` bei 30 Hz + `precise_sleep` → nächste Runde. Während der Server rechnet, hält der Arm seine Position.

---

## 4 — Repository-Struktur

```
BlackForestLabFluxAction3/               ← Repo-Root
├── README.md                            ← diese Datei
├── NEXARM-SETUP.md / NexArm-Handbuch.pdf
├── assets/training/                     ← Screenshots aus echten Trainingsvideos
├── Schach/                              ← ♟️ MuJoCo-Schachszene (64 Felder + 32 Figuren)
│   ├── chess_scene.xml                  ← Hauptszene (Arm, Workcell, Brett, Figuren)
│   ├── board.xml / pieces.xml
│
└── nexarm-f3a/                          ← ⭐ Hauptarbeitsverzeichnis (Upstream LeRobot + Plugin)
    ├── README.md                        ← Kurz-Anleitung für lokale Aufnahme & Kalibrierung
    ├── TRAINING_nexarm_chess_v2_so101.md ← Schritt-für-Schritt-Anleitung für LoRA-Training B1
    ├── _env.cmd / _viewer.cmd / setup.ps1 / shell.cmd
    ├── 0-show-raw-*.cmd                 ← Rohencoder live prüfen (ohne Torque)
    ├── 1-calibrate-*.cmd … 6-record-continue.cmd   ← Kalibrierung, Teleop & Aufnahme
    ├── 7-inference-dryrun.cmd / 8-inference-execute.cmd
    ├── check-cameras*.cmd / check-dataset.cmd
    ├── sim-web.cmd / sim-test.cmd / sim-record.cmd / sim-50.cmd
    │
    ├── calibration/follower|leader/     ← gemessene Nullpunkte + drive_mode
    ├── config/
    │   ├── record.yaml / inference.yaml / teleop*.yaml
    │   ├── so101_mapping.json           ← Gelenk-Umrechnung NexArm ↔ SO-101 (Rev. e2584b26)
    │   ├── joint_limits.json            ← q01..q99 + start_pose (Range Guard & --home)
    │   ├── joint_limits_rl.json         ← Robot-Frame-Limits für --rl-policy
    │   ├── sim_camera.json              ← Kalibrierte V1- & V2-Kamera-/ISP-/Brett-Profile
    │   └── sim_camera_detail.json       ← Optionales Detailmodell (Mehrkörper-Figuren)
    │
    ├── cloud/                           ← Cloud-, Inferenz- & MuJoCo-Simulations-Stack
    │   ├── README.md                    ← Cloud-Setup, AI Galaxy & Training B1
    │   ├── galaxy.py / setup_remote.sh  ← AI-Galaxy Orchestrierung (setup/up/train/logs/curves/fetch)
    │   ├── server.py / joint_map.py     ← FastAPI /predict (/health), FLUX.3 + LoRA + --rl-policy
    │   ├── client.py / review_run.py    ← Laptop-Client mit Guards, --home, Run-Recorder & Video-Review
    │   ├── make_joint_limits.py / replay_eval.py
    │   ├── sim.py / sim_web.py          ← MuJoCo-Follower & Browser-Studio (http://127.0.0.1:8080)
    │   ├── sim_scene.py / sim_camera.py / sim_lighting.py / sim_physics.py
    │   ├── sim_metrics.py / compare_sim_real.py / camera_stats.py
    │   ├── sim_record.py / sim_drive50.py / pawn_variants.py
    │   ├── check_pawn_replays.py / check_v2_cameras.py / check_board_alignment.py
    │   ├── calibrate_v2_motors.py / audit_v2_geometry.py
    │   └── .env.example
    │
    ├── rl/                              ← 🤖 Residual-SAC Reinforcement Learning im Zwilling
    │   ├── README.md / RL_Ideen_und_Erkenntnisse.md
    │   ├── pawn_env.py / residual_env.py / move_checker.py
    │   ├── base_policy.py / agents.py / replay.py / common.py
    │   ├── make_demos.py / collect_demos.py / train_bc.py / train_sac.py
    │   ├── evaluate.py / plot_results.py / runtime.py / check_deployment.py
    │   └── pawn_task.json / demo_tracks.npz
    │
    ├── simulation_data/                 ← Kalibrierungs-Artefakte, Scoreboards & Vergleichsvideos
    │   ├── README.md / V2.md / v2_camera_points.json
    │   └── 00_baseline/ … 05_matched/
    │
    ├── tools/                           ← live_view.py, check_f3a_dataset.py, show_raw.py, camera_exposure.py, ...
    └── tests/                           ← 14 pytest-Suites (Cloud, Server, Sim, Geometrie & RL)
```

> **Hinweis:** `finsh/`, `lerobot-nexarm/`, `nexarm-f3a/plugin/`, `nexarm-f3a/third_party/`, `outputs/` und `cloud/.env` sind **gitignored**. Datensätze liegen auf Google Drive unter `HF_LEROBOT_HOME\local\`.

---

## 5 — Hardware, Teleop & Live-View

| Komponente | Details |
|---|---|
| **Follower** | ESP32 + AT32F421 Co-Prozessor, 6× HX-30HM Bus-Servos (12-bit 0–4095, 1 Mbps) |
| **Leader** | ESP32, 6× HX-30HM, torque-frei zum Führen |
| **Gelenke (6 DOF)** | `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll` (Grad), `gripper` (1195–2833 raw → 0–100 %) |
| **Kameras** | 2× USB: `scene` (Index 0) + `wrist` (Index 2), 640×480 @ 30 FPS (AV1 / PyAV) |
| **Ports & Env** | Zentral in [`nexarm-f3a/_env.cmd`](nexarm-f3a/_env.cmd) (aktuell Follower `COM24`, Leader `COM25`) |
| **Live-View** | **Nicht-blockierender Browser-Live-View** (`tools/live_view.py`, `http://127.0.0.1:9890/`, `F3A_VIEWER=1`) — ersetzt LeRobots Rerun-Anzeige, die die 30-Hz-Regelschleife blockierte |

Für dunkle Szenen deaktivieren `tools/camera_exposure.py` bzw. `tools/camera_lowlight.ps1` die USB-Low-Light-Kompensation, damit beide Kameras stabil 30 FPS liefern.

---

## 6 — Datensätze & Trainingsvideos

Alle Datensätze liegen unter `HF_LEROBOT_HOME\local\` (`H:\Meine Ablage\01_STUDIUM_HKA\03_WS_26_27_Shenzhen\Reinforcement_Learning\FluxAction\lerobot\local\`):

| Datensatz | Umfang | Beschreibung |
|---|---|---|
| **`nexarm_chess_v2_so101`** ([HF](https://huggingface.co/datasets/Mario12355/nexarm_chess_v2_so101), Rev. `89341499`) | **90 Episoden**, 29 833 Frames, 30 Hz | Hauptdatensatz für Plan B1, V2-Sim & RL. 3 Befehle: `d2→d4` (30), `e2→e4` (27), `f2→f4` (33). Fester Split: **71 Train / 19 Eval** (Eval: 40–45, 70–75, 83–89). Im SO-101-Frame (`meta/so101_mapping.json`). |
| **`V1SchachBauer`** / `_clean` | 15 Episoden (9 dekodiert für Sim-Match) | Erster Schachbauer-Datensatz; Grundlage für die V1-Kamera-/ISP-Kalibrierung (`simulation_data/05_matched/`). |
| **`BauerV2`** | 20 Episoden, 6 305 Frames | Zwischenstand Schachbauer-Aufnahmen. |
| **`nexarm_f3a_stack_boxes_20261120_154729`** | 30 FPS, F3A-Format | Boxen stapeln (*„put the small box on top of the big box“*). |
| **Synthetische MuJoCo-Exporte** (`V1SchachBauer_sim_*`, `Schach_V2_Sim50_*`) | LeRobot v3.0, SVT-AV1 | Deterministisch aus dem kalibrierten Zwilling erzeugt inkl. `*_provenance.json` und Physik-Screening. |

### Screenshots aus echten Trainingsvideos (`assets/training/`)

#### Aufgabe A — Schachbauer greifen (`V1SchachBauer`)

| Phase 1 — Anfahrt | Phase 2 — Greifen | Phase 3 — Ablage |
|---|---|---|
| ![V1 Anfahrt](assets/training/v1_schachbauer_dual_15pct.jpg) | ![V1 Greifen](assets/training/v1_schachbauer_dual_50pct.jpg) | ![V1 Ablage](assets/training/v1_schachbauer_dual_85pct.jpg) |

<details>
<summary>Einzelansichten V1 & Aufgabe B — Boxen stapeln</summary>

| Phase | Scene | Wrist |
|---|---|---|
| V1 Anfahrt | ![s Anfahrt](assets/training/v1_schachbauer_scene_15pct.jpg) | ![w Anfahrt](assets/training/v1_schachbauer_wrist_15pct.jpg) |
| V1 Greifen | ![s Greifen](assets/training/v1_schachbauer_scene_50pct.jpg) | ![w Greifen](assets/training/v1_schachbauer_wrist_50pct.jpg) |
| V1 Ablage | ![s Ablage](assets/training/v1_schachbauer_scene_85pct.jpg) | ![w Ablage](assets/training/v1_schachbauer_wrist_85pct.jpg) |

| Box Anfahrt | Box Anheben | Box Absetzen |
|---|---|---|
| ![Box Anfahrt](assets/training/stack_boxes_20261120_dual_15pct.jpg) | ![Box Anheben](assets/training/stack_boxes_20261120_dual_50pct.jpg) | ![Box Absetzen](assets/training/stack_boxes_20261120_dual_85pct.jpg) |

</details>

---

## 7 — Kalibrierter MuJoCo-Zwilling (V1 & V2)

Der MuJoCo-Zwilling bildet den Arbeitsplatz mit Schachbrett (`Schach/chess_scene.xml`, 64 Felder + 32 prozedurale Staunton-Figuren) sowohl **optisch** als auch **physikalisch** nach:

- **Optik & ISP (`sim_camera.py`, `sim_lighting.py`, `sim_scene.py`):** Supersampling-Fischauge, kalibrierte Kameraposen & Sichtfelder, eigene V2-Szenen-Tonkurve + seitliches Licht, 2 Frames USB-Kamera-Latenz, AV1-Rauschmodell.
  - **V1 Holdout (`simulation_data/05_matched/scoreboard.json`):** Scene-Brettecken **1,00 px** (Ziel ≤ 3 px), **27/40** Holdout-Prüfungen bestanden (**32/41** auf Train).
  - **V2 Kameras (`check_v2_cameras.py`):** Median-Projektionsfehler von 60,11 px auf **3,98 px** (Übersicht) bzw. von 30,88 px auf **10,86 px** (Handkamera) reduziert.
- **Physik & Kontakte (`sim_physics.py`, `check_pawn_replays.py`, `calibrate_v2_motors.py`):**
  - Rein nicht-magnetische Physik (keine künstliche Zentrierung oder Greifer-Fixierung).
  - 4-Körper-Greifergehäuse nach STL-Abmessungen, zweiteiliger Bauern-Kollisionskörper, optionales Mehrkörper-Detailmodell (`config/sim_camera_detail.json`) und kalibrierte V2-Motordynamik (`--drive action`).
  - **Phase 2.6 Screening:** **66 von 71** V2-Trainingsfolgen (`d2`: 24/24, `e2`: 18/21, `f2`: 24/26; 22 424 Frames/Kamera, max. Bretteindringung 0,582 mm) bestehen alle 10 strengen Physikprüfungen (Greifen, Anheben ≥ 10 mm, Loslassen, Zielfeld, Höhe, Neigung ≤ 15°, keine Nebenfigur verschoben/berührt, keine Brettdurchdringung).

<p align="center">
  <img src="nexarm-f3a/simulation_data/05_matched/episode_000_contact_sheet.png" width="100%" alt="Real vs. MuJoCo Sim Kontaktabzug (Episode 0)">
  <br>
  <em>Real-vs-Sim-Abgleich (<code>simulation_data/05_matched/episode_000_contact_sheet.png</code>) — kalibrierte Scene- und Wrist-Kamera im Vergleich zu echten Aufnahmen.</em>
</p>

### Schnellstart Simulation (aus `nexarm-f3a/`)

```powershell
# 1. Arm-CAD-Modell einmalig holen (inkl. LFS-Assets)
git clone --depth 1 https://github.com/khanhthanhdev/lerobot-nexarm.git third_party\khanhthanhdev-lerobot-nexarm
git -C third_party\khanhthanhdev-lerobot-nexarm lfs pull --include "sim/assets/**"

# 2. Interaktives Live-Browser-Studio (http://127.0.0.1:8080) — V2-Profil mit eingebauter e2->e4-Demo
.\sim-web.cmd --backend demo_stack --profile v2

# 3. V2-Physikcheck über alle 71 Trainingsfolgen
uv run --project plugin --with mujoco python cloud\check_pawn_replays.py --source "<PFAD_ZU_nexarm_chess_v2_so101>" --episodes 0-39 46-69 76-82

# 4. 50 geprüfte V2-Geschwindigkeitsvarianten (90 % / 110 %) als LeRobot-v3.0-Datensatz auf Google Drive rendern
.\sim-50.cmd --render

# 5. Einzelne Varianten (fast, slow, pan_minus, pan_plus) testen
uv run --project plugin --with mujoco python cloud\pawn_variants.py --source "<PFAD_ZU_nexarm_chess_v2_so101>" --episodes 5 33 52 --out outputs\varianten --render
```

Alle Details zu Kamera-, Brett- und Physik-Checks stehen in [`nexarm-f3a/simulation_data/V2.md`](nexarm-f3a/simulation_data/V2.md) und [`nexarm-f3a/simulation_data/README.md`](nexarm-f3a/simulation_data/README.md).

---

## 8 — Residual Reinforcement Learning (SAC)

Im Ordner [`nexarm-f3a/rl/`](nexarm-f3a/rl/) entsteht eine reine Zustands-RL-Pipeline im kalibrierten V2-Zwilling für die drei weißen Bauernzüge (`d2-d4`, `e2-e4`, `f2-f4`):

1. **Basis-Controller (`base_policy.py` / `DemoTracker`):** Wählt für den befohlenen Zug die nächste der 64 bestandenen echten Demonstrationen (`demo_tracks.npz`) und fährt sie bei 10 Hz nach. Nach der `mj_setConst`-Physikkorrektur erreicht der reine Tracker **244/250 (97,6 %)** unter Domain Randomization (ein kleines BC-MLP liegt wegen Compounding Error bei **0 %**).
2. **Residual-SAC (`residual_env.py`, `train_sac.py`, `agents.py`):** Lernt eine begrenzte Gelenk-Korrektur (≤ 0,5 · `max_delta` Abweichung von der Referenzbahn) als **asymmetrischen Actor-Critic** (23D Actor-Beobachtung aus echten Gelenkwerten + 12D privilegierte Critic-Beobachtung aus der Sim) mit Critic-Burn-in, Lab-12-n-Step-Replay und Domain Randomization (Bauer/Brett ±3 mm, Reibung, Masse, Latenz 0–2 Frames, Rauschen 0,3°).
3. **Direktes CPU-Deployment am echten Arm (`rl/runtime.py`, `rl/check_deployment.py`):** Läuft lokal über `cloud/server.py --rl-policy` (~1 ms/Schritt, ohne GPU/Cloud/Tunnel) mit denselben Client-Guards und `config/joint_limits_rl.json`.

```powershell
# Training & Evaluation (aus nexarm-f3a/)
uv run --project plugin --with mujoco python rl/collect_demos.py
uv run --project plugin --with mujoco python rl/train_sac.py --seed 0
uv run --project plugin --with mujoco python rl/evaluate.py --policy base outputs/rl/sac_v2/residual_seed0/policy.pt

# Lokaler Server + Generalprobe im Zwilling (oder am echten Arm mit --execute)
uv run --project plugin --with mujoco --with fastapi --with uvicorn python cloud/server.py --rl-policy outputs/rl/sac_v2/residual_seed0/policy.pt
uv run --project plugin --with mujoco python rl/check_deployment.py --move e2-e4 --episodes 3
```

Vollständige Dokumentation und Experiment-Notizen: [`nexarm-f3a/rl/README.md`](nexarm-f3a/rl/README.md) und [`nexarm-f3a/rl/RL_Ideen_und_Erkenntnisse.md`](nexarm-f3a/rl/RL_Ideen_und_Erkenntnisse.md).

---

## 9 — Cloud-GPU: LoRA-Training & Inferenz auf AI Galaxy

Da der Entwicklungs-Laptop keine NVIDIA-GPU besitzt, laufen FLUX.3-Training und -Inferenz auf **AI Galaxy** (`gpu.ai-galaxy.com`), gesteuert über `nexarm-f3a/cloud/galaxy.py` (reine Python-Stdlib, Konfiguration in `cloud/.env`):

| Ressource | Empfehlung | Hinweis |
|---|---|---|
| **A800 / A100 (40 GB)** | Standard (`--batch-size 2`, 10 000 Microsteps) | Treiber muss CUDA **≥ 12.8** unterstützen (prüft `setup` automatisch) |
| **RTX 5090 (32 GB)** | Schnelle Inferenz; Training mit `--batch-size 1` (20 000 Microsteps) | Inferenz optional mit `--text-encoder-on-cpu` |
| **Platte** | **≥ 120 GB** (≥ 55 GB frei vor Trainingsstart) | Env + Gewichte ~45–60 GB, 20 Checkpoints à ~2,4 GB |

> **Kostenfalle:** Auf AI Galaxy beendet **nur `结束` (End/Release)** die Abrechnung — `关机` (Shut Down) läuft kostenpflichtig weiter!

### Typischer Ablauf (Plan B1 auf `nexarm_chess_v2_so101`, aus `nexarm-f3a/` via `shell.cmd`)

```powershell
# 1. SSH, GPU & Speicher prüfen
python cloud\galaxy.py status

# 2. Setup + Checkpoint Revision e2584b26 holen & Statistiken prüfen
python cloud\galaxy.py setup

# 3. LoRA-Training starten (prüft Checkpoint-Statistik gegen so101_mapping.json)
python cloud\galaxy.py train --dataset "H:\Meine Ablage\01_STUDIUM_HKA\03_WS_26_27_Shenzhen\Reinforcement_Learning\FluxAction\lerobot\local\nexarm_chess_v2_so101" --run chess_v2_b1 --max-eval-samples 600

# 4. Beobachten & Adapter + EMA-Adapter inkl. so101_mapping.json herunterladen
python cloud\galaxy.py logs
python cloud\galaxy.py curves --run chess_v2_b1
python cloud\galaxy.py fetch --run chess_v2_b1

# 5. Server mit Adapter starten (inkl. Warmup & SSH-Tunnel nach 127.0.0.1:8000)
python cloud\galaxy.py up --adapter-run chess_v2_b1
# (Zero-Shot Basis-Checkpoint im SO-101-Frame: python cloud\galaxy.py up --joint-map config\so101_mapping.json)

# 6. Offline-Auswertung auf Holdout-Episoden (Fenster 2)
python cloud\replay_eval.py --dataset "H:\...\local\nexarm_chess_v2_so101" --episodes 40 45 70 75 83 89
```

Ausführliche Trainingsanleitung inkl. Fehlerdiagnose und Sprachsteuerungs-Test (Startposen-Shortcut): [`nexarm-f3a/TRAINING_nexarm_chess_v2_so101.md`](nexarm-f3a/TRAINING_nexarm_chess_v2_so101.md) und [`nexarm-f3a/cloud/README.md`](nexarm-f3a/cloud/README.md).

---

## 10 — Pipeline: Kalibrieren → Teleop → Aufnehmen → Inferenz

Alle Doppelklick-Skripte liegen in `nexarm-f3a/` (immer nur ein Fenster gleichzeitig an den Armen):

| Skript | Zweck |
|---|---|
| `0-show-raw-follower.cmd` / `0-show-raw-leader.cmd` | Live-Rohencoder prüfen (Torque aus, Finden von Nullpunkt & 4095↔0-Übergängen) |
| `1-calibrate-follower.cmd` / `2-calibrate-leader.cmd` | Nullpunkt (SO-101-Mittelpose) & Gelenkbereiche messen → `calibration\` |
| `3-teleop-no-cameras.cmd` / `4-teleop.cmd` | Teleop ohne/mit Kameras & Browser-Live-View (`http://127.0.0.1:9890/`) |
| `5-record.cmd` / `6-record-continue.cmd` | Aufnahme (Standard 20 Episoden) bzw. Fortsetzung nach `HF_LEROBOT_HOME\local\` |
| `check-cameras.cmd` / `check-cameras-mjpg.cmd` / `check-dataset.cmd` | Kamera-Indizes/FPS und F3A-Datensatzvertrag prüfen (`OK` / `FAIL`) |
| `7-inference-dryrun.cmd` | Trockenlauf mit `--home`-Anzeige, Safety-Guards & Run-Aufzeichnung (keine Bewegung) |
| `8-inference-execute.cmd` | Echte Fahrt mit `JA`-Abfrage, `--home` (15 °/s), Guards & Run-Aufzeichnung |
| `sim-web.cmd` / `sim-test.cmd` / `sim-record.cmd` / `sim-50.cmd` | MuJoCo-Browser-Studio, CLI-Rollout, V1-Export & V2-50-Varianten-Export |

Jeder Inferenzlauf wird unter `outputs/runs/<Datum_Zeit>_<Modus>/` gespeichert (`run.json`, `ticks.jsonl`, `plans.jsonl`, `ticks/*.jpg`) und lässt sich mit `python cloud\review_run.py outputs\runs\<Ordner>` als Bericht + Video auswerten.

---

## 11 — Installation & Tests (Windows 11)

```powershell
Set-ExecutionPolicy -Scope Process Bypass
cd nexarm-f3a
.\setup.ps1
```

`setup.ps1` klont das Plugin nach `plugin/`, installiert Python 3.12 (x64) + Abhängigkeiten gemäß `uv.lock` und führt die Plugin-Tests aus. Danach öffnet `shell.cmd` eine Konsole mit aktiver Umgebung.

### Testsuite ausführen (`nexarm-f3a/tests/`, 14 Testmodule)

```powershell
cd nexarm-f3a
$env:PYTHONPATH = "cloud"
uv run --project plugin --with mujoco --with pytest --with fastapi --with httpx --with uvicorn python -m pytest tests -p no:cacheprovider -q
```

---

## 12 — Sicherheit, Guards & Troubleshooting

### Safety-Guards (`cloud/client.py`)

Vor dem Senden prüft der Client **den gesamten Chunk** sowie den Server-Status:

| Guard | Default | Zweck |
|---|---|---|
| `arm_jump` / `gripper_jump` | `15°` / `30 pp` | Erster Befehl zu weit vom gemessenen Zustand |
| `step_arm_jump` / `step_gripper_jump` | `10°` / `25 pp` | Sprung zwischen zwei aufeinanderfolgenden 30-Hz-Steps |
| `chunk_arm_span` / `chunk_gripper_span` | `45°` / `60 pp` | Maximale Abweichung im gesamten Chunk vom Ist-Zustand |
| `range_guard` (`--joint-limits`, `--range-margin`) | `config/joint_limits.json` `±5°` | Verhindert Wegdriften in ungesehene Kollisionsposen (q01..q99) |
| `frame_mismatch` | automatisch aktiv | Sperrt `--execute`, wenn Client-Limits & Server-Frame (SO-101 vs. Robot) nicht passen |
| `fresh_state` & `--home` | 15 °/s Arm / 30 %/s Greifer | Prüft frische Messwerte und fährt per Halbkosinus sicher in `start_pose` |

### Häufige Fehler

| Symptom | Ursache / Lösung |
|---|---|
| `Not executing: … comes from an SO-101-converted dataset …` | Server läuft im falschen Gelenkrahmen → `galaxy.py up` mit Adapter (`so101_mapping.json`) bzw. `--joint-map config\so101_mapping.json` starten; für RL `--joint-limits config\joint_limits_rl.json` nutzen. |
| `ERROR: shoulder_lift state.q01 is 84.814` | Mirror lieferte alte Checkpoint-Revision `c9e13b2a` statt `e2584b26` → Statistikdateien auf Instanz löschen und `galaxy.py setup` wiederholen (s. `TRAINING_nexarm_chess_v2_so101.md` §2.2). |
| `FAIL` bei `check-dataset.cmd` | Kalibrierbereich außerhalb 1195–2833 oder `drive_mode` gespiegelt → `calibration\follower\follower.json` prüfen. |
| Kamera schwarz / niedrige FPS | `check-cameras.cmd` prüfen, keine 2 Kameras am selben Hub-Zweig, ggf. `tools/camera_exposure.py` ausführen. |
| `TimeoutError: No position reply` | Leader-Firmware spamt Serial → Treiber retryt automatisch; dauerhaft `Serial.printf` im `lerobotMode`-Zweig deaktivieren. |
| Training OOM auf RTX 5090 (32 GB) | `--batch-size 1` nutzen (Accumulation 8, 20 000 Microsteps). |

---

## 13 — Status & Roadmap

- [x] F3A-kompatible Aufnahme (`use_degrees`, `scene`/`wrist`, AV1) & nicht-blockierender Browser-Live-View (`tools/live_view.py`)
- [x] Kalibrierter MuJoCo-Zwilling (V1 & V2): ISP/Optik, nicht-magnetische Physik, 4-Körper-Greifergehäuse, 66/71 V2-Replays bestanden, synthetischer LeRobot-v3.0-Export (`sim-50.cmd`) & Browser-Studio (`sim-web.cmd`)
- [x] Cloud-Stack (`galaxy.py`, `server.py`, `joint_map.py`, `setup_remote.sh`): SO-101-Frame-Umrechnung, Checkpoint-Revision `e2584b26`, `bfloat16`, Warmup & `--compile`
- [x] Sicherer Client (`client.py`, `review_run.py`): Range Guard, Frame-Check, `--home`, Fresh-State-Check & vollständige Run-Aufzeichnung
- [x] Residual-SAC-RL-Pipeline (`nexarm-f3a/rl/`) inkl. lokalem CPU-Server (`--rl-policy`) & Deployment-Generalprobe (`check_deployment.py`)
- [x] Automatisierte Testsuite (14 pytest-Module für Cloud, Sim, Geometrie & RL)
- [ ] **LoRA-Training B1 auf `nexarm_chess_v2_so101`** abschließen, Raw vs. EMA offline bewerten (`replay_eval.py`) und gegen synthetische Datenmischung (B2/B3) vergleichen
- [ ] **Residual-SAC V2-Läufe** (3 Seeds + Ablationen ohne DR / Burn-in) mit Basis-Tracker (`base`, 97,6 % in Sim) vergleichen
- [ ] **Real-Robot-Evaluation**: je 10 Versuche aus derselben `--home`-Pose für Basis-Tracker, Residual-SAC und FLUX.3-LoRA über alle 3 Befehle (`d2`, `e2`, `f2`)

---

## 14 — Quellen & Lizenz

- **LeRobot** (Hugging Face, Apache-2.0): https://github.com/huggingface/lerobot
- **FLUX.3 Action** (Black Forest Labs): SO-101 + Base Checkpoints (Gated-Weight-Lizenz auf Hugging Face)
- **NexArm** (Hiwonder): Hardware, ESP32/AT32-Firmware & HX-30HM Bus-Servos
- **Basis-Integrationen:** Bausteine aus `mariorch22/lerobot-nexarm` und `khanhthanhdev/lerobot-nexarm` (Apache-2.0), erweitert um AI-Galaxy-Orchestrierung, SO-101-Frame-Handling, Safety-Guards, V1/V2-MuJoCo-Kalibrierung und die Residual-SAC-Pipeline.

```bibtex
@misc{cadene2024lerobot,
  author       = {Cadene, Remi and Alibert, Simon and Soare, Alexander and others},
  title        = {LeRobot: State-of-the-art Machine Learning for Real-World Robotics in Pytorch},
  howpublished = {\url{https://github.com/huggingface/lerobot}},
  year         = {2024}
}
```

---

<p align="center">
  <sub>BlackForestLab — SZTU · NexArm · FLUX.3 Action · MuJoCo · Residual-SAC · 2026</sub>
</p>
