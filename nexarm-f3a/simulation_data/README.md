# Simulation Data – Kamera-Kalibrierung & Real-vs-Sim-Vergleiche

Für das aktuelle Schach-Dataset mit SO-101-Gelenkwerten siehe [V2 starten, prüfen und rendern](V2.md).
Die folgenden Messwerte und Befehle beziehen sich auf V1.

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
└── 05_matched/                     # Endstand nach Swarm-Kalibrierung + Wrist-Fix & ISP-Refit (alle 9 dekodierten AV1-Episoden)
    ├── scoreboard.json             # §5A–§5D Auswertung: train_0_5 (32/41), holdout_6_8 (27/40), overall (30/41)
    ├── episode_000_contact_sheet.png
    ├── episode_000_overlay.png
    └── episode_000_real_vs_sim.mp4
```

## Erzeugter Sim-Datensatz (LeRobot v3.0, 9 Episoden / 4.683 Frames)

- **Datensatz** `H:\Meine Ablage\01_STUDIUM_HKA\03_WS_26_27_Shenzhen\Reinforcement_Learning\FluxAction\lerobot\local\V1SchachBauer_sim_20261211_011341`
- **Provenance** `V1SchachBauer_sim_20261211_011341_provenance.json` liegt neben dem Datensatz.
- **Hinweis zur Hintergrundtextur (§9):** In `cloud/sim_scene.py` (`_LAB_BACKDROP_JPEG_B64`) wird für die linke Laborwand/Regale der `scene`-Kamera eine **statische** 256×192-Hintergrundtextur verwendet, die einmalig aus dem zeitlichen Median von 64 echten Frames der Trainings-Episoden 0–5 (mit ausmaskiertem/inpaintetem Arm und neutralisiertem Schachbrettbereich) erzeugt wurde. Es werden zu keinem Zeitpunkt echte Pixel pro Frame in die Simulationsausgabe kopiert; die Holdout-Episoden 6–8 wurden für Kalibrierung und Textur nicht verwendet (§5E).

## Abnahmestand auf Episoden 6–8

Das [Scoreboard](05_matched/scoreboard.json) verzeichnet nach der Wrist-Rekalibrierung (`3fd47ba`), dem Scene-Ecken-Fix und dem Wrist-ISP-Refit auf den Trainingsepisoden 0–5 **27 bestandene, 13 verfehlte und eine übersprungene Prüfung** im Holdout (`train_0_5`: **32/41**, `overall`: **30/41**). LeRobot-/AV1-Format, Frame-Anzahl, Timestamps und die Scene-Brettecken (**1,00 px** im Holdout, **0,85 px** auf Train, **0,99 px** Overall; Ziel ≤ 3 px) bestehen vollständig. Bei der Wrist-Kamera bestehen im Holdout nun 7 der 11 bewerteten ISP-Metriken (`mean_rgb` Δ 1,1, `p5_rgb`, `p95_rgb`, `white_ref_rgb`, `laplacian_var`, `hf_energy`, `av1_bitrate_mbps`; auf Train 0–5 bestehen 10/12 inkl. `p50_rgb`, `saturation_mean` und `temporal_noise_rgb`). Die mediane Arm-Silhouetten-IoU liegt im Holdout bei **0,709** (Scene) und **0,628** (Wrist; Train 0,682, Overall 0,667; Ziel 0,85), der Wrist-Bretteckenfehler bei **39,21 px** im Holdout bzw. **6,76 px** auf Train/Overall (Ziel ≤ 5 px).

Verbleibende offene Punkte sind die Arm-Silhouetten-IoU (Geometrie/Segmentierung), `spatial_noise_rgb` und `radial_lum` der Wrist-Kamera sowie die verbleibenden Scene-ISP-Abweichungen (`mean_rgb`, `white_ref_rgb`, `hf_energy`, `radial_lum`).

## Reproduktionsbefehle (PowerShell 5.1, aus `nexarm-f3a`)

```powershell
$driveLocal = 'H:\Meine Ablage\01_STUDIUM_HKA\03_WS_26_27_Shenzhen\Reinforcement_Learning\FluxAction\lerobot\local'
$realDataset = Join-Path $driveLocal 'V1SchachBauer_clean'
$simDataset = Join-Path $driveLocal 'V1SchachBauer_sim_20261211_011341'
```

### 1. Sim-Datensatz exportieren (LeRobot v3.0, SVT-AV1 `crf 30`, deterministischer Seed)

```powershell
# Schnellstart mit explizitem Ziel auf H:
.\sim-record.cmd --source "$realDataset" --out-dir "$driveLocal" --seed 42

# Oder direkt über uv:
uv run --project plugin --with mujoco python cloud\sim_record.py `
  --source "$realDataset" --scene ..\Schach\chess_scene.xml --out-dir "$driveLocal" `
  --camera-config config\sim_camera.json --workers 2 --seed 42
```

### 2. Datensatz-Format prüfen (§5A)

```powershell
uv run --project plugin python tools\check_f3a_dataset.py "$simDataset"
```

### 3. Scoreboard, Kontaktabzug & Real|Sim-Video erzeugen (`05_matched`)

```powershell
uv run --project plugin --with mujoco python cloud\sim_metrics.py `
  --real "$realDataset" --sim "$simDataset" `
  --every 4 --out simulation_data\05_matched
```

### 4. Einzelne Episode visuell vergleichen (`compare_sim_real.py`)

```powershell
uv run --project plugin --with mujoco python cloud\compare_sim_real.py `
  --dataset "$realDataset" --episode 0 --scene ..\Schach\chess_scene.xml
```

### 5. Testsuite ausführen

```powershell
$env:PYTHONPATH = "cloud"
uv run --project plugin --with mujoco --with fastapi python -m pytest tests -p no:cacheprovider -q
```
