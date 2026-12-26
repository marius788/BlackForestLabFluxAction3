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
.\run-queens-kiss.cmd -Live
```

Der erste Befehl ist ein Trockenlauf ohne Bewegung. Beide starten bei Bedarf den lokalen Server und speichern jeden Lauf unter `outputs\runs\`. Die echte Fahrt beginnt erst nach der Eingabe von `JA`.

`-Live` öffnet die [Live-Ansicht im Browser](http://127.0.0.1:8000/qk/live). Sie zeigt den aktuellen Schritt, beide Kameras und die Gelenkbewegung mit Basis und Policy-Ausgabe. In Phase 2 zeigt das Messbild die erkannten Punkte, eine vergrößerte Ansicht des Griffpunkts, die Modellkonfidenz und die Entscheidung der Stabilitätsprüfung. Nach der Messung bleibt der letzte ausgewertete Frame unter **Messbild** verfügbar. Die Konfidenz gehört zur Königserkennung. Die Bewegungs-Policies liefern Aktionen und Zielpositionen.

- Stand 23.12.2026, so lief es am Arm gut (Voreinstellung des Startskripts): `-QkPushSteps "62,70"` (tieferer Stoß) und `-QkPlaceShift "17,22"` (Dame um 28 mm versetzt abstellen). Beide Werte gleichen Abweichungen unseres Aufbaus aus; mit `"off"` abschalten.
- Die Königsprüfung ist dafür gelockert (Konfidenz 35 %, Sichtbarkeit 40 %, 18 mm / 30°). Bei unsicherer Erkennung kann der Greifer danebengreifen.
- Aufbau nachstellen: `plugin\.venv\Scripts\python.exe tools\align_setup.py` vergleicht beide Kameras live mit dem Referenzstand.
- Arm an einem anderen Port: vorher `$env:F3A_FOLLOWER_PORT = "COM28"` setzen.
- Training ohne diese Korrekturen (Simulation mit den gemessenen Farben, Kameras und Brettlage): Ursache, Messwerte und Stand in [docs/qk_sim2real.md](docs/qk_sim2real.md).
- Ein bereits laufender Server behält seine Einstellungen. Nach geänderten Serveroptionen das Serverfenster schließen und neu starten.
- Wurde die Brettkamera bewegt, das Brett leeren und sie neu kalibrieren. Den ausgegebenen Profilpfad mit `-QkCalibration` übergeben:

```powershell
plugin\.venv\Scripts\python.exe tools\qk_calibrate_board_camera.py --wait 600
```

### Bester Stand vom 24.12.2026

Neues Modell 1, ohne versetztes Abstellen der Dame. Nur der Stoß folgt noch der Demo-Bahn. Am Arm 2 von 2 Läufen komplett erfolgreich, mit reinem RL (`-QkPushSteps "off"`) 2 von 4. Einzelheiten in [docs/qk_sim2real.md](docs/qk_sim2real.md#test-am-arm-24122026).

```powershell
$env:F3A_FOLLOWER_PORT = "COM30"   # Port im Geräte-Manager prüfen
.\tools\run_queens_kiss.ps1 -QkPolicy "policies/queens_kiss_v2/qk_real_sharp/seed2/policy.pt" -QkCalibration "vision/configs/scene_20261224_live2.json" -QkPushSteps "62,70" -QkPlaceShift "off" -Duration 65 -Live
```

- Vorher alle alten Serverfenster schließen. Läuft auf Port 8000 noch ein Server, benutzt das Skript ihn mit dessen altem Modell.
- Die Kalibrierung gilt für die Kameralage vom 24.12.2026, 17:20 Uhr. Wurde die Kamera bewegt, neu kalibrieren.

### Andere Felder für Dame und König

Start- und Zielfeld sind frei wählbar, auch ohne eigene Demo. Das gilt für Phase 1 (König fällt, Dame steht auf seinem Feld) und ist bisher nur in der Simulation geprüft.

```powershell
.\tools\run_qk_goal.ps1 -Pair d4c5 -DryRun   # keine Bewegung
```

`-Pair` nennt erst das Feld der Dame, dann das Feld des Königs. Mögliche Feldpaare, Ergebnisse und Training: [docs/qk_goal.md](docs/qk_goal.md).

### Funktionierender Stand vom 23.12.2026

Der Stand, der am Arm gut lief (mit tieferem Stoß und versetztem Abstellen der Dame), ist als Git-Tag gesichert. So kommt man dorthin zurück:

```powershell
git fetch --tags
git switch --detach qk-real-working-2026-12-23
```

Zurück zum neuesten Stand:

```powershell
git switch main
```

- Eigene Änderungen vorher committen, sonst kann Git den Wechsel verweigern.
- Nach jedem Wechsel das Serverfenster schließen und neu starten. Ein laufender Server behält den alten Code.
- Der Tag sichert Code, Modelle und Kalibrierung, aber nicht den Aufbau. Wurden Kamera oder Brett bewegt, neu ausrichten und kalibrieren.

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
