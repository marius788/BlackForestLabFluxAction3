# Simulation Data – Kamera-Kalibrierung & Real-vs-Sim-Vergleiche

Übersicht aller Referenzbilder, Messwerte, Vorher/Nachher-Standbilder und Vergleichsvideos (alle Videos in **H.264 / `yuv420p`**, direkt abspielbar in Windows Media Player, Browser, VLC und VS Code / Antigravity).

## Ordnerstruktur

```text
simulation_data/
├── 00_baseline/                    # Phase-0-Baseline (Episode 0 vor Swarm-Kalibrierung)
│   ├── episode_000_real_vs_sim.mp4
│   ├── episode_000_full_{0000,0140,0280,0420,0561}.png
│   └── scoreboard.json             # 8 passed, 28 failed (Replay-Baseline Ep 0)
├── 01_real_reference/              # Originalaufnahmen & Pixel-Statistiken aus V1SchachBauer_clean
│   ├── real_scene_frame0000.png
│   ├── real_wrist_frame0000.png
│   ├── real_scene_zoom4x.png
│   ├── real_wrist_zoom4x.png
│   ├── real_scene_calibration_grid.png
│   ├── real_wrist_calibration_grid.png
│   └── real_camera_stats.json
├── 02_before_calibration/          # Unkalibrierter MuJoCo-Stand (vor Kamera-/Brett-Anpassung)
│   ├── episode_000_real_vs_sim_raw.mp4
│   └── frames/
│       ├── frame_0000_start.png
│       ├── frame_0140_approach.png
│       ├── frame_0280_grasp.png
│       ├── frame_0420_placed.png
│       └── frame_0561_end.png
├── 03_calibrated_comparison/       # Früherer Kalibrierungsstand (Fischauge, Brett, WB, LUT, Rauschen)
│   ├── episode_000_real_vs_sim_calibrated.mp4
│   ├── fit_report.json
│   └── frames/
│       ├── frame_0000_start.png
│       ├── frame_0140_approach.png
│       ├── frame_0280_grasp.png
│       ├── frame_0420_placed.png
│       └── frame_0561_end.png
├── 04_rollouts/                    # Einzelne Simulations-Rollouts (sim-test.cmd)
│   └── sim_rollout.mp4
└── 05_matched/                     # Endstand nach Swarm-Kalibrierung (alle 9 dekodierten AV1-Episoden)
    ├── scoreboard.json             # §5A–§5D Auswertung: train_0_5 (26/41), holdout_6_8 (22/40), overall (26/41)
    ├── episode_000_contact_sheet.png
    ├── episode_000_overlay.png
    └── episode_000_real_vs_sim.mp4
```

## Erzeugter Sim-Datensatz (LeRobot v3.0, 9 Episoden / 4.683 Frames)

- **Datensatz:** `H:\Meine Ablage\02_ARBEIT_&_PROJEKTE\FluxAction\lerobot\local\V1SchachBauer_sim_20261202_225304`
- **Provenance (neben dem Datensatz, nicht in `meta/`):** `H:\Meine Ablage\02_ARBEIT_&_PROJEKTE\FluxAction\lerobot\local\V1SchachBauer_sim_20261202_225304_provenance.json`
- **Hinweis zur Hintergrundtextur (§9):** In `cloud/sim_scene.py` (`_LAB_BACKDROP_JPEG_B64`) wird für die linke Laborwand/Regale der `scene`-Kamera eine **statische** 256×192-Hintergrundtextur verwendet, die einmalig aus dem zeitlichen Median von 64 echten Frames der Trainings-Episoden 0–5 (mit ausmaskiertem/inpaintetem Arm und neutralisiertem Schachbrettbereich) erzeugt wurde. Es werden zu keinem Zeitpunkt echte Pixel pro Frame in die Simulationsausgabe kopiert; die Holdout-Episoden 6–8 wurden für Kalibrierung und Textur nicht verwendet (§5E).

## Reproduktionsbefehle (PowerShell 5.1, aus `nexarm-f3a`)

### 1. Sim-Datensatz exportieren (LeRobot v3.0, SVT-AV1 `crf 30`, deterministischer Seed)

```powershell
# Schnellstart (Standard-Ausgabe nach H:\...\local bzw. Fallback ..\local):
.\sim-record.cmd --seed 42

# Oder direkt über uv:
uv run --project plugin --with mujoco python cloud\sim_record.py `
  --dataset ..\local\V1SchachBauer_clean --scene ..\Schach\chess_scene.xml `
  --camera-config config\sim_camera.json --workers 2 --seed 42
```

### 2. Datensatz-Format prüfen (§5A)

```powershell
uv run --project plugin python tools\check_f3a_dataset.py `
  "H:\Meine Ablage\02_ARBEIT_&_PROJEKTE\FluxAction\lerobot\local\V1SchachBauer_sim_20261202_225304"
```

### 3. Scoreboard, Kontaktabzug & Real|Sim-Video erzeugen (`05_matched`)

```powershell
uv run --project plugin --with mujoco python cloud\sim_metrics.py `
  --real ..\local\V1SchachBauer_clean `
  --sim "H:\Meine Ablage\02_ARBEIT_&_PROJEKTE\FluxAction\lerobot\local\V1SchachBauer_sim_20261202_225304" `
  --every 4 --out simulation_data\05_matched
```

### 4. Einzelne Episode visuell vergleichen (`compare_sim_real.py`)

```powershell
uv run --project plugin --with mujoco python cloud\compare_sim_real.py `
  --dataset ..\local\V1SchachBauer_clean --episode 0 --scene ..\Schach\chess_scene.xml
```

### 5. Testsuite ausführen

```powershell
$env:PYTHONPATH = "cloud"
uv run --project plugin --with mujoco --with fastapi python -m pytest tests -p no:cacheprovider -q
```
