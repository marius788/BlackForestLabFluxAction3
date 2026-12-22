# NexArm: Aufnahme, Kalibrierung und Betrieb

Hauptverzeichnis für die Arbeit am echten Arm. Es verwendet LeRobot (Upstream) mit dem Plugin `lerobot_robot_nexarm`. Gelenkwerte werden in Grad gespeichert, der Greifer von 0 (geschlossen) bis 100 (offen). Einen Überblick über das Projekt gibt das [Haupt-README](../README.md).

## Einrichtung

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\setup.ps1
```

Das Skript klont das Plugin nach `plugin\`, installiert Python 3.12 und die Abhängigkeiten nach `uv.lock` und startet die Plugin-Tests. Hiwonders LeRobot-Fork darf nicht in diese Umgebung installiert werden. Simulation und Queens Kiss benötigen zusätzlich das [Armmodell](../README.md#installation).

| Einstellung | Ort |
|---|---|
| COM-Ports | `_env.cmd` (Follower `COM27`, Leader `COM26`) oder `F3A_FOLLOWER_PORT`, `F3A_LEADER_PORT` |
| Datensatzordner | `_env.cmd` oder `HF_LEROBOT_HOME`, der Ordner muss existieren |
| Datensatzname, Zielanzahl, Live-Ansicht | `_env.cmd` |
| Kameras (0 = `scene`, 2 = `wrist`) | `config\record.yaml`, `config\inference.yaml` |
| Aufgabentext und Episodenlänge der Aufnahme | `config\record.yaml` |

Windows vergibt die COM-Nummern nach USB-Buchse. Beide Arme deshalb immer an denselben Buchsen anschließen.

## Ablauf

Es darf immer nur ein Programm auf die Arme zugreifen.

| Schritt | Skript | Hinweis |
|---|---|---|
| 1 | `1-calibrate-follower.cmd` | Arm abstützen, das Drehmoment wird abgeschaltet |
| 2 | `2-calibrate-leader.cmd` | Gleicher Ablauf am Leader |
| 3 | `3-teleop-no-cameras.cmd` | Bewegungsrichtung jedes Gelenks prüfen |
| 4 | `check-cameras.cmd` | Bilder und Zuordnung beider Kameras prüfen |
| 5 | `4-teleop.cmd` | Teleoperation mit Live-Ansicht unter `http://127.0.0.1:9890/` |
| 6 | `5-record.cmd` | Neue Aufnahme, standardmäßig 20 Episoden |
| 7 | `check-dataset.cmd` | Muss `OK` melden, bei `FAIL` nicht weiter aufnehmen |
| 8 | `6-record-continue.cmd` | Unterbrochene Aufnahme fortsetzen |

`shell.cmd` öffnet eine Konsole mit aktiver Umgebung.

## Kalibrierung

- **Nullpunkt:** Die Pose beim ersten ENTER gilt für alle fünf Armgelenke als 0 Grad. Beide Arme dafür in dieselbe SO-101-Mittelpose bringen.
- **Richtung:** `drive_mode` in `calibration\follower\follower.json` legt das Vorzeichen fest (`0` = positiv, `1` = negativ). Der Leader übernimmt diese Werte. Nach einer Änderung beide Arme neu starten.
- **Greifer:** Der Messbereich des Followers muss innerhalb der Rohwerte 1195–2833 liegen.

Die mitgelieferten Dateien gelten nur für das Armpaar, an dem sie gemessen wurden. `check-dataset.cmd` vergleicht die aufgenommenen Gelenkbereiche mit denen des SO-101-Checkpoints. Große Abweichungen oder gespiegelte Werte deuten auf einen falschen Nullpunkt oder `drive_mode` hin.

## Queens Kiss

### Am Arm ausführen

```powershell
.\run-queens-kiss.cmd -DryRun
.\run-queens-kiss.cmd
```

Der erste Befehl ist ein Trockenlauf ohne Bewegung. Beide starten bei Bedarf den lokalen Server und speichern jeden Lauf unter `outputs\runs\`. Die echte Fahrt beginnt erst nach der Eingabe von `JA`.

- `-QkPushSteps "62,70"` setzt den Stoß gegen den König tiefer an. Die Option ist in der Simulation geprüft, am echten Arm noch nicht.
- Ein bereits laufender Server behält seine Einstellungen. Nach geänderten Serveroptionen das Serverfenster schließen und neu starten.
- Wurde die Brettkamera bewegt, das Brett leeren und sie neu kalibrieren. Den ausgegebenen Profilpfad mit `-QkCalibration` übergeben:

```powershell
plugin\.venv\Scripts\python.exe tools\qk_calibrate_board_camera.py --wait 600
```

### Demonstrationen aufnehmen

```powershell
.\record-queens-kiss.cmd            # neue Serie mit 70 Episoden
.\record-queens-kiss.cmd check      # Datenformat prüfen
.\record-queens-kiss.cmd continue   # Serie fortsetzen
.\train-queens-kiss.cmd             # ACT-Training (Behavior Cloning)
```

Eine Episode umfasst die gesamte Aufgabe und dauert höchstens 60 Sekunden, danach folgen 25 Sekunden Reset. **→** beendet eine Episode, **←** verwirft sie. **Esc** nur in der Reset-Pause drücken, sonst kann eine unvollständige Episode gespeichert werden.

`check`, `continue` und das Training verwenden die jüngste Serie. Ein anderer Ordner lässt sich als letztes Argument angeben. Der Check prüft nur das Datenformat, nicht den Erfolg der Aufgabe.

## Weiterführend

- [Inferenzserver, FLUX.3 und Cloud-GPU](cloud/README.md)
- [Reinforcement Learning](rl/README.md)
- [LoRA-Training](TRAINING_nexarm_chess_v2_so101.md)
- [Testprotokoll für den echten Arm](simulation_data/Queens_Kiss_Robot_Test_Protocol.md)
