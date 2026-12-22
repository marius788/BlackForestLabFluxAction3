# NexArm: Robot Learning mit FLUX.3 Action und Residual-RL

Lernbasierte Manipulation von Schachfiguren mit dem Hiwonder NexArm (fünf Armgelenke und Greifer). Das Repository enthält Datenaufnahme, einen kalibrierten MuJoCo-Zwilling, Training und die abgesicherte Ausführung am echten Arm.

<p align="center">
  <img src="assets/training/hero_montage.jpg" width="100%" alt="Trainingsaufnahmen: Schachbauer greifen und Boxen stapeln, jeweils Szenen- und Handkamera">
  <br>
  <em>Trainingsaufnahmen aus Szenen- und Handkamera</em>
</p>

## Aufgaben und Stand

Stand: 22.12.2026

| Aufgabe | Ansatz | Stand |
|---|---|---|
| **Queens Kiss**: Dame greifen, König umstoßen, Dame auf e5 abstellen, König in die Box werfen | Dreistufige Pipeline aus Residual-SAC und neuronaler Bildmessung | Läuft am echten Arm, noch nicht zuverlässig |
| **Bauernzüge** d2–d4, e2–e4, f2–f4 | Residual-SAC auf Gelenkzuständen | In der Simulation ausgewertet, Vergleich am echten Arm offen |
| **Bauernzüge per Sprachbefehl** | FLUX.3 Action mit LoRA | Pipeline fertig, Training auf dem 90-Episoden-Datensatz offen |

## Queens-Kiss-Pipeline

<p align="center">
  <img src="assets/queens_kiss_pipeline.jpg" width="100%" alt="Die drei Stufen am echten Arm: Dame greifen und König umstoßen, Lage des Königs messen, König greifen und in die Box werfen">
  <br>
  <em>Echter Lauf vom 21.12.2026. Zwischen Stufe 1 und 2 wurde der König von Hand verschoben.</em>
</p>

| Stufe | Eingabe | Verfahren | Ergebnis |
|---|---|---|---|
| **1: Modell 1** | Beide Kameras (84 × 84) und Gelenkwinkel | Aufgezeichnete Bahn mit gelernter Korrektur (Vision-Residual-SAC) | König liegt, Dame steht auf e5 |
| **2: Messung** | Brettkamera (640 × 480), Arm in Parkpose | Multi48-Netz mit Prüfung über mehrere Bilder | Griffpunkt und Längsachse des Königs, sonst Abbruch |
| **3: Modell 2** | Messung und Gelenkwinkel, keine Bilder | Geplanter Griff und Wurf mit gelernter Korrektur (Residual-SAC) | König liegt in der Box |

### Ergebnisse

| Auswertung | Erfolg |
|---|---|
| Simulation, gesamte Aufgabe nur mit Modell 1 (Seed 4, 200 neue Szenarien) | 76,0 % |
| Simulation, Modell 2 bei 5 mm / 10° Messfehler (5 Seeds, je 200 Szenarien) | 81,0 %, ohne RL 72,0 % |
| Echter Arm, gesamte Pipeline (21.12.2026) | 2 von 15 Läufen |

Bei einem der beiden erfolgreichen Läufe wurde der König vor der Messung von Hand verschoben, beim anderen fehlt ein Teil der Aufzeichnung. Ein lückenlos belegter autonomer Erfolg steht damit noch aus.

**Bekannte Schwächen:** Am echten Arm lag der König nach Modell 1 nur in 7 von 15 Läufen, vermutlich weil der Stoß zu hoch ansetzt. Das dabei eingesetzte Bildnetz hielt außerdem stehende Könige oft für liegende.

Details: [Pipeline und Modell 2](nexarm-f3a/simulation_data/Queens_Kiss_Pipeline_und_Modell2.md) · [Training V2](nexarm-f3a/simulation_data/Queens_Kiss_Training_V2.md) · [Bildmessung](nexarm-f3a/simulation_data/Queens_Kiss_Neural_Vision.md) · [Policies](nexarm-f3a/policies/queens_kiss_v2/README.md)

## Installation

Voraussetzungen: Windows 11, Git mit LFS und [uv](https://docs.astral.sh/uv/getting-started/installation/). FLUX.3 Action benötigt zusätzlich eine Cloud-GPU, die übrigen Policies laufen auf der CPU.

```powershell
cd nexarm-f3a
Set-ExecutionPolicy -Scope Process Bypass
.\setup.ps1

# Armmodell für Simulation und Queens Kiss
git clone --depth 1 https://github.com/khanhthanhdev/lerobot-nexarm.git third_party\khanhthanhdev-lerobot-nexarm
git -C third_party\khanhthanhdev-lerobot-nexarm lfs pull --include "sim/assets/**"
```

COM-Ports und Datensatzpfad stehen in [`_env.cmd`](nexarm-f3a/_env.cmd). Sie lassen sich mit `F3A_FOLLOWER_PORT`, `F3A_LEADER_PORT` und `HF_LEROBOT_HOME` überschreiben.

## Verwendung

Alle Befehle werden in `nexarm-f3a/` ausgeführt.

| Zweck | Befehl |
|---|---|
| Arme kalibrieren | `1-calibrate-follower.cmd`, `2-calibrate-leader.cmd` |
| Kameras prüfen | `check-cameras.cmd` |
| Teleoperation | `4-teleop.cmd` |
| Datensatz aufnehmen und prüfen | `5-record.cmd`, `check-dataset.cmd` |
| Simulation im Browser | `sim-web.cmd --backend demo_stack --profile v2` |
| Queens Kiss am Arm, Trockenlauf | `run-queens-kiss.cmd -DryRun` |
| Queens Kiss am Arm | `run-queens-kiss.cmd` |
| Andere Policy am Arm (Server muss laufen) | `7-inference-dryrun.cmd`, `8-inference-execute.cmd` |

Queens Kiss mit Modell 1 in der Simulation ansehen:

```powershell
uv run --project plugin --with mujoco python rl/qk_view_policy.py --policy policies/queens_kiss_v2/qk_residual/seed4/policy.pt --episodes 3
```

Tests:

```powershell
$env:PYTHONPATH = "cloud"
uv run --project plugin --with mujoco --with pytest --with fastapi --with httpx --with uvicorn python -m pytest tests -p no:cacheprovider -q
```

## Sicherheit

Vor jeder echten Fahrt einen Trockenlauf durchführen und den Arbeitsraum freihalten. Der Client prüft jeden Befehlsblock auf Sprünge, Spannweite und Gelenkgrenzen und bricht bei Verstößen oder Kameraausfall ab. Das ersetzt keine Aufsicht am Arm. Nach dem Umstellen der Brettkamera muss sie neu kalibriert werden.

## Datensätze

| Datensatz | Inhalt |
|---|---|
| [`ma2435/nexarm_queenskiss_v1`](https://huggingface.co/datasets/ma2435/nexarm_queenskiss_v1) | 95 Episoden Queens Kiss |
| [`Mario12355/nexarm_chess_v2_so101`](https://huggingface.co/datasets/Mario12355/nexarm_chess_v2_so101) | 90 Episoden Bauernzüge, Gelenkwerte im SO-101-Format |

## Repository

| Pfad | Inhalt |
|---|---|
| [`nexarm-f3a/`](nexarm-f3a/README.md) | Hauptverzeichnis mit Startskripten, Kalibrierung und Aufnahme |
| [`nexarm-f3a/cloud/`](nexarm-f3a/cloud/README.md) | Inferenzserver, Roboter-Client, Simulation und Cloud-GPU |
| [`nexarm-f3a/rl/`](nexarm-f3a/rl/README.md) | RL-Umgebungen, Training und Auswertung |
| [`nexarm-f3a/vision/`](nexarm-f3a/vision) | Bildmessung des Königs |
| [`nexarm-f3a/sim_v3/`](nexarm-f3a/sim_v3/README.md) | Vermessene Queens-Kiss-Szene |
| [`nexarm-f3a/simulation_data/`](nexarm-f3a/simulation_data/README.md) | Kalibrierdaten, Ergebnisse und Berichte |
| [`Schach/`](Schach) | MuJoCo-Modelle von Brett und Figuren |

Das LoRA-Training ist in der [Trainingsanleitung](nexarm-f3a/TRAINING_nexarm_chess_v2_so101.md) beschrieben.

## Grundlagen

Das Projekt baut auf [LeRobot](https://github.com/huggingface/lerobot), [FLUX.3 Action](https://huggingface.co/black-forest-labs/flux-3-action-so101) sowie den NexArm-Integrationen von [mariorch22](https://github.com/mariorch22/lerobot-nexarm) und [khanhthanhdev](https://github.com/khanhthanhdev/lerobot-nexarm) auf. Für Code und Modellgewichte gelten die jeweiligen Lizenzen.
