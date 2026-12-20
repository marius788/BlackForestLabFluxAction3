# Queens Kiss – neuronale Brettkamera

## Stand und Ergebnisse

Die Pipeline liest die Brettkamera in 640 × 480 RGB und schätzt Fuß, Schaft und Krone. `KingPoseEstimate` liefert Lage, Sichtbarkeit, metrische Pose, Unsicherheit und Freigabestatus. `vision.handover` verwendet dieselbe Beobachtungsnormalisierung und denselben 38-dimensionalen Actor wie Modell 2. Die Bildverfahren lesen RGB und festgelegte Kamera- und Brettparameter. MuJoCo-Pose und Kontakte dienen der Erzeugung von Labels und der Auswertung.

### Synthetischer Pilot

| Verfahren | Median Position | P90 / P95 Position | Median quer / längs | Median / P95 Winkel | Freie liegende Könige | Kandidaten für zeitliche Prüfung |
|---|---:|---:|---:|---:|---:|---:|
| Tiny | 3,93 mm | 7,37 / 8,81 mm | 2,02 / 2,37 mm | 1,55° / 27,72° | 40/41 | 17/59 |
| Multi48 | 2,62 mm | 6,04 / 6,65 mm | 1,53 / 1,53 mm | 0,86° / 16,73° | 41/41 | 25/59 |
| OpenCV, größter Konturtreffer | 111,69 mm | 176,29 / 218,89 mm | 64,93 / 34,89 mm | 23,60° / 76,53° | keine semantische Klasse | Offline-Methode |
| OpenCV mit Freigabefiltern | 23,17 mm | 23,17 / 23,17 mm | 9,33 / 21,21 mm | 16,51° / 16,51° | 1/41 | 0/59 |

Die 59 Testbilder sind unabhängig von den 882 Trainings- und 59 Validierungsbildern. Die metrischen Auswertungen beruhen auf 48, 48, 45 bzw. einem Kandidaten mit Pose. Tiny und Multi48 erkannten beide 54/54 vorhandene Figuren und 5/5 fehlende Figuren. Multi48 klassifizierte alle fünf stehenden korrekt. Der mediane Pixelabstand für Fuß, Schaft und Krone beträgt bei Multi48 0,80 / 0,92 / 0,76 px. Die Auswertung liefert zusätzlich P90, P95, Untergruppen und Konfidenzkalibrierung. Bei einem einzelnen synthetischen Referenzbild erzeugt die klassische Hintergrunddifferenz viele Störkonturen aus Kamerajitter, Roboterstellung, Schatten und Materialvariation. Inferenzzeiten, Median auf L20, einschließlich Dekodierung und Geometrie: Tiny 6,31 ms, Multi48 10,14 ms, OpenCV mit Filtern 4,15 ms.

Die 18 negativen Einzelbilder erzeugten bei beiden Netzen null Kandidaten für die zeitliche Prüfung. Die Einzelbilder enthalten keine zusammenhängenden Sequenzen. Für einen zeitlichen Negativtest sind längere Clips mit bekanntem Zustand nötig. Bei acht verdeckten Fällen mit Pose lag Multi48 bei 3,66 mm Median, bei dunkler gerenderten Fällen bei 2,47 mm und bei heller gerenderten Fällen bei 4,14 mm. Die gezählten Fälle und Ausfälle stehen im JSON-Bericht.

### Übergabe an Modell 2

Gleiche Seeds, gleiche Phase 1 und gleicher Armzustand für alle Anbieter innerhalb eines Versuchs. Die Auswertung prüft QPOS und QVEL am Übergabepunkt auf Gleichheit. Ein abgelehnter Anbieter führt zum Abbruch vor der Greifplanung. Die Zeitfenster sind jeweils für sämtliche Anbieter gleich.

| Anbieter | Erfolg bei 20 Szenarien, 0,3 s Fenster | Erfolg bei denselben Szenarien mit späterem Fenster |
|---|---:|---:|
| MuJoCo-Pose | 16/20 | 15/20 |
| bisheriges Gaußrauschen | 10/20 | 10/20 |
| klassisches OpenCV | 0/20 | 0/20 |
| Multi48 | 0/20 | 0/20 |
| Bootstrap aus historischen FK-Greifdifferenzen | 14/20 | 13/20 |

Das kurze Fenster führte bei Multi48 zu 20 Ablehnungen, davon neun aufgrund von Bewegung. Das um neun Schritte spätere Fenster gab 1/20 frei. Diese Messung lag 1,01 mm und 0,36° von MuJoCo entfernt und hob den König an. Der Wurf verfehlte die Kiste. Die FK-Variante zieht Position und Winkel gemeinsam aus 30 früheren Episoden der Wurfserien und berücksichtigt zwei fehlende Werte. Der Referenzwert stammt aus späterer Greifer-FK und enthält die Griffwahl des Bedieners. `--empirical` akzeptiert Versuche mit unabhängig vermessener 3D-Referenz.

Auf zwölf zusätzlichen, vorher zurückgehaltenen Übergaben aus der zweiten Aufnahmesession stieg die Zahl der Freigaben nach Replay-Fine-Tuning von 6 auf 8, ebenso die Zahl der erfolgreichen Würfe. Derselbe Actor erreichte dort 8/12 mit wahrer Pose und 11/12 mit Gaußrauschen. Die Stichprobe ist klein. Das Replay-Fine-Tuning nutzte 64 Trainingsbilder und 16 Validierungsbilder. Auf 68 Bildern aus den zurückgehaltenen Replays stieg die Zahl der Kandidaten für die zeitliche Prüfung von 30 auf 38. Der P95-Positionsfehler änderte sich von 5,63 mm (45 Posen) auf 6,10 mm (49 Posen). Die Pilotmodelle und die Auswertung der 20 Versuche verwenden den gespeicherten Residual-SAC-Actor von Seed 0 mit 0 Frames Greiferverzögerung.

### Reale Aufnahmen

Der motorlose Dry-Run wurde mit gespeicherten 640 × 480-Bildern durchgeführt. Windows meldete nur integrierte Surface-Kameras. Live-Betrieb an der Brettkamera und ein realer Greifversuch stehen aus.

Im Protokoll vom 17.12. klassifizierten Multi48 und klassisches OpenCV je 11/12 geführte Liegefotos als liegend. Tiny erreichte 5/12. Von 800 Frames aus acht Rollclips gab das Multi48-Pilotmodell null frei und OpenCV sechs. Die sechs Frames können Teil derselben Bewegung sein und enthalten keine geprüfte zeitliche Referenz. OpenCV hielt das einzelne Stehfoto für einen plausiblen Liegekandidaten. Multi48 meldete beim Leerbrett `unknown` und sperrte die Freigabe. Es fehlen ausreichend unabhängige Negativsequenzen für eine Freigabeaussage.

Auf den ersten Frames der 30 Wurfepisoden lieferte angepasstes Multi48 19 Posen, das ursprüngliche Multi48 13 und Tiny 12. Nur 2/30 Frames lagen mit dem Kalibrierprofil des Leerbretts vom 17.12. unter der 3-Pixel-Grenze für den Rastercheck. Die dazugehörigen Abweichungen zur späteren Greifer-FK sind diagnostisch. Eine verlässliche reale Positionsgenauigkeit erfordert getrennt vermessene Kameraprofile und eine unabhängige 3D-Referenz. Die Entwicklungsziele von <5 mm Median, <3 mm Querfehler, <10° Median, <10 mm P95, >95 % Erkennung bei freien Liegepositionen und null Fehlfreigaben bleiben reale Abnahmekriterien.

## Architektur

Tiny und Multi48 arbeiten mit nativen RGB-Bildern. Der Decoder erzeugt Heatmaps auf einem 160 × 120-Raster, also mit vier Pixeln Schrittweite, und interpoliert über die lokale Verteilung um das Maximum. Die gemeinsame Verlustfunktion trainiert Lageklasse, Sichtbarkeit und Heatmaps der sichtbaren Punkte. Multi48 fusioniert drei Auflösungen mit durchgehendem Stride-4-Zweig. Ein einzelner kleiner König braucht lokale Konturen und globalen Kontext für die Unterscheidung von Bauer, Schatten und Arm.

- `tiny` ist die trainierte, schnelle CNN-Baseline.
- `multi48` ist die trainierte, hochauflösende Mehrskalen-Architektur. Sie nutzt eigene Blöcke nach dem Prinzip paralleler HRNet-Auflösungen.
- `hrnet48` verwendet das vortrainierte HRNet-W48 aus timm mit demselben Kopf. Ein Forward-Test bei 640 × 480 hat die Ausgaben geprüft. Die offizielle Pose-Implementierung hat eine MIT-Lizenz. Das integrierte ImageNet-Backbone und seine Gewichte kommen aus timm. [HRNet](https://github.com/HRNet/HRNet-Human-Pose-Estimation), [timm HRNet-W48](https://huggingface.co/timm/hrnet_w48.ms_in1k)
- `dino` nutzt ViT-L/14, Stufe 12 und 24, parallel zum lokalen CNN. Der Aufruf lädt einen explizit bereitgestellten, vertrauenswürdigen Meta-Checkout. Das Bild wird rechts und unten auf ein Vielfaches von 14 gepolstert. Patch-Merkmale kommen rastergerecht auf die ungepolsterte Decoder-Auflösung. Code und Gewichte stehen unter Apache 2.0. [Meta DINOv2](https://github.com/facebookresearch/dinov2)
- `vision.yolo` exportiert die Datensplits in Ultralytics Pose und unterstützt Training und Inferenz mit optional installierter Ultralytics-Bibliothek. Das Training verwendet 640 Pixel und drei Punkte mit Sichtbarkeit. Die Integration verwendet bei manuellen Bildern eine aus den Punkten abgeleitete gepolsterte Trainingsbox. Die AGPL-3.0 bzw. Enterprise-Bedingungen sind vor einer Weitergabe zu prüfen. [Ultralytics Pose](https://docs.ultralytics.com/tasks/pose/), [Lizenz](https://www.ultralytics.com/license)
- ViTPose ist ein Kandidat für einen zweiten Schritt mit hochauflösendem Objektausschnitt. Die offizielle Implementierung nutzt eigene MMCV- und MMPose-Komponenten. Der Modellvergleich verwendet zunächst die implementierten Backbones und dieselben Labels. [ViTPose](https://github.com/ViTAE-Transformer/ViTPose)

Die Unsicherheit basiert auf der Streuung und Masse der Heatmap, übertragen über den numerischen Pixel-zu-Welt-Jacobi. Ein konstanter Anteil von 1,5 mm berücksichtigt zusätzliche geometrische Unsicherheit. Die Werte sind heuristische Schätzungen. Die Evaluierung misst, wie oft Fehler innerhalb des Zweifachen der geschätzten Unsicherheit liegen. Vor einem realen Einsatz sind Abdeckung und Grenzwerte auf ausschließlich dafür vorgesehenen Validierungsepisoden zu prüfen.

## Koordinaten und Referenzen

MuJoCo-Welt und Roboterbasis verwenden in dieser Integration dieselben metrischen Koordinaten. Der Ursprung liegt an der Montageplatte, +X zeigt von hinter dem Arm nach links, −Y zum Brett und +Z nach oben. Im Pixelraster wächst U nach rechts und V nach unten. Die halbe Pixelkorrektur entspricht `CameraModel` im bestehenden ISP. Die Brettebene liegt bei 22 mm und der Tisch bei 0 mm. Das Spielfeld misst 288 × 288 mm und ist um 180° gedreht.

Die drei Punkte sind die lokalen Mittelpunkte von `b_king_e8_foot`, `b_king_e8_body` und `b_king_e8_crown` bei 3,64 / 25,74 / 58,89 mm entlang der Figurenachse ab Fußunterseite. Die Krone meint den Kronenkörper unter dem Kreuz. Der Schaft entspricht per Test dem von `QKScriptedExpert._king()` gelesenen Geom. Bei 416 gezielt abgelegten Königen lagen P5, Median und P95 der Höhe des Schaftzentrums bei 11,683 / 11,688 / 11,688 mm über dem Brett. Die Rückprojektion nutzt in Punktreihenfolge 13,0 / 11,7 / 9,6 mm über der Auflage. Die IK-Zielhöhe für die Backen bleibt bei 13 mm.

Die Plausibilitätsprüfung vergleicht beide Auflagen. Sie prüft Achsenlänge, Lage des Schafts, Reichweite, Sichtbarkeit, Konfidenz und Unsicherheit. Rand und mehrdeutige Auflage sperren. Die Schließrichtung steht rechtwinklig zur XY-Achse. Modell 2 kodiert die Achse als cos(2θ), sin(2θ), verwendet Meter und berechnet den relativen Griffpunkt über die vorhandene Greifer-FK. In der zeitlichen Prüfung müssen vier Bilder über mindestens 0,3 s dieselbe Auflage zeigen, mit maximal 3 mm Streuung der Position und 7° der Achse. Bildduplikate, ungültige Zeitdifferenzen und Ausfälle setzen bzw. sperren die Freigabe.

Die Kameraextrinsik aus `sim_v3/measurements.toml` ist der Ausgangspunkt. `vision.geometry` erkennt das 7 × 7-Innenraster, entzerrt das Fischauge, schätzt die Extrinsik auf 25 Punkten und wertet 24 übrige aus. Die zwei gespeicherten Profile sind aus verschiedenen Aufnahmesituationen abgeleitet.

| Profil | Bild | V3 Rasterfehler Median | Zurückgehaltene Punkte Median / P95 in mm |
|---|---|---:|---:|
| `scene_20261216_ep03.json` | Hauptdatensatz, Episode 3, Frame 408 | 7,97 px | 1,12 / 2,17 |
| `scene_20261217_empty.json` | geführt, Leerbrett 15 | 32,73 px | 0,89 / 1,86 |

Prüfung des ersten Profils an Episode 11, Frame 317, ergab 1,21 / 2,41 mm. Diese Referenz ist auf der Brettebene. Die endgültige Roboterkalibrierung braucht zusätzlich vermessene Kontrollpunkte außerhalb der Fitroutine, darunter erhöhte Punkte. Ein akzeptiertes Rasterprofil gilt für die zugehörige Kameraposition. Im Dashboard prüft die Zuordnung der Bildmerkmale zum projizierten Raster die Kameraverschiebung fortlaufend. Der Dry-Run verwendet dafür den Grenzwert von 3 px.

## Datensätze und Annotation

`vision.synthetic` rendert RGB und geom-ID-Masken über denselben Fischaugen-Remap. Es speichert Pixel, 3D-Punkte, Box, Sichtbarkeit, Verdeckungsgrad, Lage, Ausrichtung und Kameraparameter. Gezielte Szenen enthalten helle und dunkle Felder, Rand, Tisch, König neben der Dame, stehende und fehlende Figuren sowie andere Figuren. Ein physikalischer Umstoß als Impuls liefert verschiedene Zwischenzustände. `--handover` verwendet zusätzlich die aufgezeichnete Phase-1-Bahn mit physischem Kontakt zwischen Dame und König, gefolgt vom Abheben des Arms. Gescheiterte Phase-1-Zustände sind als Trainingsbeispiele möglich. Der Split folgt der ursprünglichen Bahn. Überlappende Startkollisionen und instabile Physik führen zu einem neuen Versuch. Stichproben der Overlay-Bilder sowie drei Projektionstests prüften die Geometrie vor dem Pilot.

Domain Randomization nutzt verschobene Lichtquellen, individuelle Weichzeichnung, Sensorrauschen des Kamera-ISP, Bewegungsunschärfe, Schatten, JPEG-Kompression, Material und leichte Farbvariation der Brettfelder, Pose und kleine Kameraabweichungen. Ein Kabel im Vordergrund verdeckt Teile der Figur und wird in der Sichtbarkeit berücksichtigt. Fokusschwankung und optische Veränderungen sind in den Pilotgrenzen modelliert. Der Vergleich der gemittelten RGB-Kanäle in der lokalen Stichprobe ergab etwa 190/158/136 real gegenüber 189/165/141 synthetisch. Die realen Aufnahmen zeigen außerdem hellere Reflexionen und eine häufig vor dem Brett stehende Armhaltung. Die Modelle brauchen für die reale Domäne geprüfte Labels.

`vision.real` liest die LeRobot-v3-Metadaten und Videozeitstempel mit PyAV. Die Zuordnung läuft über Video-Key, Chunk, Datei, PTS und Ursprungsepisode. Die Extraktion nutzte sieben Brettvideos mit 95 Episoden sowie zwei Wurfvideos mit 10 und 20 Episoden. Die weiteste Abweichung zwischen erwartetem Zeitpunkt und Video-PTS im Hauptdatensatz betrug 0,89 µs. Die Gelenkkommandos liefern ein Zeitfenster vom ersten Öffnen bis zum nächsten Schließen. Die Vorauswahl verteilt bis zu sechs Bilder über das Fenster. Die Bilddifferenz im Brettbereich filtert ähnliche Nachbarn. Episoden 45 und 50 des zusammengeführten Datensatzes bleiben als unklare Zeitfenster markiert.

Die erste Runde wählt ein zeitlich mittleres Motiv je Trainingsepisode der Hauptsession. Es stehen 40 Bilder in `outputs/real02/nexarm_queenskiss_v1/start40.txt`. Korrekturen landen als neue Zeilen in `annotations.jsonl`. Bei der Nutzung des Modellvorschlags bleibt der Ursprung `assisted`. Test- und Validierungssplits akzeptieren nur unabhängige manuelle Annotationen. Das Tool filtert unsichere Annotationen aus dem Training. Hauptsession 1 hat 40 Train- und 10 Val-Episoden, Session 2 hat 45 Testepisoden. Die beiden Wurfserien folgen demselben Prinzip. F: war eine reine Lesequelle.

Für ein unabhängiges 3D-Testset Punkte und Winkel mit vermessener Auflage und markierter Referenzposition aufnehmen. Das Bild muss die unmarkierte Figur zeigen. Abgleich der Pose mit Greifer-FK und Rückprojektion manuell markierter 2D-Punkte bleiben getrennte Diagnosen.

## Startbefehle

Alle Python-Befehle laufen im Verzeichnis `nexarm-f3a` des Worktrees. Benötigt werden Python ≥3.11, NumPy, Torch, OpenCV und PyAV. PyArrow liest LeRobot-v3-Parquet. Tk und Pillow betreiben die Oberflächen. Für synthetische Daten kommen MuJoCo, die bestehenden V3-Assets und der Projektcode hinzu. Auf Windows wurden Python 3.12 und MuJoCo 4.2 verwendet, beim GPU-Pilot MuJoCo 4.1, Torch 2.15 CUDA 13.2 und der vorhandene Cluster-Venv. Der Worktree enthält lokale Kopien der gleichzeitig entwickelten RL- und OpenCV-Dateien. Deren Integration ins Hauptprojekt erfolgt mit den jeweiligen Änderungen des Teams.

```powershell
$Py = '..\..\..\nexarm-f3a\plugin\.venv\Scripts\python.exe'
$env:PYTHONPATH = 'outputs/qkv_mj;rl;tools'
$env:OMP_NUM_THREADS = '4'
& $Py -m vision.synthetic outputs/sample_v2 --count 12
& $Py -m pytest -q vision/tests tests/test_qk_phase2.py tests/test_qk_rl.py tests/test_qk_dashboard.py tests/test_qk_scene_probe.py tests/test_capture_qk_scene.py tests/test_queens_kiss.py
& $Py -m vision.real 'F:/queens kiss/nexarm_queenskiss_v1' outputs/real_v3/nexarm_queenskiss_v1
.\vision\start-annotation.cmd
& $Py -m vision.annotate outputs/real02/nexarm_queenskiss_v1 --split val --first-per-episode
& $Py -m vision.annotate outputs/real02/nexarm_queenskiss_v1 --split train --active --weights outputs/adapted.pt
& $Py -m vision.dashboard outputs/real02/nexarm_queenskiss_v1 --weights outputs/adapted.pt --calibration vision/configs/scene_20261216_ep03.json
```

Im Annotationstool legt ein Klick den Punkt fest. Rechtsklick öffnet den vergrößerten Ausschnitt an der Mausposition. Die Tasten 1 bis 3 wählen Fuß, Schaft und Krone. Sichtbarkeitsfelder markieren Verdeckungen. Enter speichert. Pfeiltasten blättern. Für Livebilder die Kameranummer anstelle des Verzeichnisses übergeben. `--reference` aktiviert den OpenCV-Vergleich mit einem passenden Bild ohne Zielkönig und mit derselben Kameraposition. `--save` legt statt des Fensters einen Ordner mit Overlays an.

Auf SZTU existieren acht L20 mit jeweils rund 46 GiB, sieben reguläre und eine als Debug konfigurierte. `gpu0` bietet auch GPU-Shards. `debug` hat 30 Minuten Partitionslimit, `excl` eine Stunde. Für Pilot und Rendering verwendet Slurm reguläre, zugeteilte ganze L20 mit geringer Priorität. Die ermittelten QoS- und GRES-Zuweisungen sind vor größeren Jobarrays erneut zu prüfen. Fünf laufende Modell-2-Jobs des Arrays 422 blieben unangetastet.

```bash
# Im isolierten Worktree, z. B. mit Git Bash
bash nexarm-f3a/vision/slurm/sync.sh mein_vision_snapshot_02

# Auf SZTU, an der Wurzel des neuen Snapshots
export QK_ROOT=$PWD
export CALIBRATION=$QK_ROOT/nexarm-f3a/vision/configs/scene_20261216_ep03.json
array_id=$(bash nexarm-f3a/vision/slurm/scale.sh scene16_20k 20)
sbatch --dependency=afterok:"$array_id" --kill-on-invalid-dep=yes \
  nexarm-f3a/vision/slurm/train_scaled.sh outputs/scene16_20k 20 outputs/run_v2 \
  --arch multi48 --epochs 25 --batch 16 --workers 4 --seed 47
```

Für die Ablationen dieselben realen Gruppen und dieselbe Validierung verwenden. `vision.train` nimmt mehrere Datensätze an und schreibt Konfiguration, Kurve als JSONL, Checkpoints und Validierungs-Overlays. `--init` lädt Gewichte für Fine-Tuning. `--resume` setzt Optimierer, Schedule und Early Stopping in einem neuen Ordner fort. AdamW, Kosinus-Lernrate, Gradient Clipping, CUDA Mixed Precision und Seeds sind eingebaut. Je Modell ein eigener Job. DDP wurde nicht implementiert. Versionsspezifische Datensätze und Trainingsverzeichnisse müssen neu sein.

```bash
cd "$QK_ROOT/nexarm-f3a"
PY=/data/keckmarius/venv/bin/python
"$PY" -m vision.train outputs/real_only "$REAL" --arch multi48 --real-val --lr .0001
"$PY" -m vision.train outputs/mixed "$SYNTH" "$REAL" --arch multi48 --real-val --real-weight 10
"$PY" -m vision.train outputs/real_ft "$REAL" --arch multi48 --real-val --lr .00005 --init "$PRETRAIN"
"$PY" -m vision.evaluate outputs/real_test "$REAL" --weights "$TINY" "$MULTI" \
  --calibration "$CAL" --reference "$REFERENCE"
"$PY" -m vision.handover outputs/matched_v2 --policy "$POLICY" --weights "$MULTI" \
  --reference "$SIM_REF" --episodes 20 --wait-steps 12 --held-out
```

`vision.evaluate --survey` verbindet vermessene metrische Tripel im JSONL-Format mit den jeweiligen Bildern über `group` und `image`. Das Feld `xyz` hat drei Zeilen für Fuß, Schaft und Krone, in Metern. Ohne diese Messung werden real berechnete metrische Abstände als Projektion einer Pixelreferenz gekennzeichnet. Für den klassischen Vergleich vom 17.12. kann `vision.probe` das vorhandene Aufnahmeprotokoll auswerten. `vision.grasp_check` vergleicht dieselben Bilder zusätzlich mit den bestehenden Greif-FK-Diagnosen.

## Reproduzierbarkeit und offene Messungen

Die Pilotdaten, Logs und trainierten Modelle liegen unter `/data/keckmarius/qkv_20261219_v01`. Lokal befinden sich die zwei Pilotgewichte `outputs/tiny.pt`, `outputs/multi48.pt` und das Replay-Modell `outputs/adapted.pt` sowie Kalibrierberichte, Test-JSONs und Overlay-Beispiele. Die Jobs 444, 445, 446–449, 450–454 und 455–460 umfassen Pilot, GPU-Smoke, Training, Vergleich und Replay-Fine-Tuning. Array 461 erzeugt 20.000 Bilder aus dem Profil des Hauptdatensatzes. Job 464 wartet auf alle Shards und trainiert Multi48. Job 480 vergleicht danach das neue Multi48 mit dem Pilot-Checkpoint auf beiden synthetischen Testdomänen. Datenserien mit 100.000–250.000 Bildern bleiben für die Lernkurve nach dem 20.000er Lauf vorgesehen.

Der erste DINOv2-Smoke-Test 465 erreichte das Slurm-Zeitlimit beim Download der 1,2 GB Gewichte. CPU-Job 482 setzt den Download fort. GPU-Job 484 hängt davon ab. Der offizielle Meta-Checkout ist auf Revision `7764ea0f912e53c92e82eb78a2a1631e92725fc8` festgehalten. Beim ersten HRNet-W48-Smoke-Test fehlte die Hub-Bibliothek in der vorhandenen Umgebung. Als der Hub im Cluster nach Installation weiterhin nicht erreichbar war, wurde eine Variante mit den von timm veröffentlichten Gewichten aus dem GitHub-Release eingerichtet.

Der lokale Testlauf umfasste 62 Tests für Geometrie, Daten, Wahrnehmung und die vorherigen Queens-Kiss-Funktionen. Der klassische Vergleich benötigt die bestehenden Tools `qk_king_measure.py` und `qk_scene_probe.py`. Der Simulatorvergleich importiert den jeweiligen Entwicklungsstand von `qk_phase2_env.py`. Der neuronale Kamerapfad und der LeRobot-Loader kommen ohne diese lokalen Arbeitskopien aus.

Das echte Fine-Tuning und der Vergleich real-only, synthetic-only, gemischt und pretrain–fine-tune benötigen die unabhängigen Annotationen. Für die Abnahme fehlen vermessene Griffreferenzen, kontinuierliche Negativsequenzen und ein motorloser Versuch mit der angeschlossenen Brettkamera. Priorität haben Fehler bei niedriger Konfidenz, Abdeckung der Schaftachse bei Verdeckung, stabilere Zeitfenster und das passende Kameraprofil. Modell 2 behält bis dahin die bestehende Einsatzkonfiguration.

## Drei Stufen im Simulationsvideo

`vision.pipeline_demo` erzeugt eine MP4 und eine lokale HTML-Ansicht mit Sprungmarken. Links läuft die Brettkamera. Rechts erscheint erst das Handkamerabild von Modell 1, dann die aktuelle Messung und schließlich die zuletzt freigegebene Pose. Die Simulation entscheidet anhand ihres Aufgabenprüfers über die erfolgreiche Ablage der Dame. Die Königsmessung nutzt die gepufferten 640 × 480-Bilder. Die wahre MuJoCo-Königspose wird erst für die Fehlerauswertung gelesen.

In `outputs/demo_success` liegt ein tatsächlich erfolgreicher Durchlauf aus Job 535, Szenario 0, mit Modell 1 aus V2 Residual-SAC Seed 4, Modell 2 aus Residual-SAC Seed 0 und dem Multi48-Replay-Checkpoint. Die gemessene Pose wich um 1,60 mm und 1,92° von der MuJoCo-Referenz ab. Die Kameraansicht beginnt bei 9,6 s, Modell 2 bei 11,6 s. `outputs/demo_rejected` zeigt einen Abbruch vor der Greifplanung aufgrund zu hoher Messunsicherheit. Der Durchlauf unter `outputs/demo01` hebt den König mit freigegebener Pose an und verfehlt die Kiste. Über die neun Szenarien des Demonstrationsarrays gab es fünf Erfolge und vier Ablehnungen der Messung. Die Folge dient der Funktionsdemonstration.

```bash
python -m vision.pipeline_demo outputs/visualisierung_v2 \
  --model1 "$MODEL1" --model2 "$MODEL2" --weights "$MULTI" --scenario 0 --wait-steps 12
```

Die Live-Variante berechnet neue Episoden und zeigt jeden Schritt direkt an. Die beiden 84 × 84-Eingaben von Modell 1 erscheinen als kleine quadratische Bilder neben der nativen Brettansicht. Die Leertaste pausiert. Esc beendet die Serie nach dem aktuellen Bild. Vollständige Einzelversuche werden sofort in `trials.jsonl` geschrieben, die Summe der bis dahin abgeschlossenen Versuche in `summary.json`. Seed und Szenarionummer bestimmen den jeweiligen Zufallsstrom.

```bash
python -m vision.live_trials outputs/live_trials_v2 \
  --model1 "$MODEL1" --model2 "$MODEL2" --weights "$MULTI" --episodes 10 --seed 2894606731
```

## Pseudo-Labels aus vorhandenen Videos

`vision.pseudo` prüft nur den Trainingssplit der Hauptsession. Sie verlangt eine passende Brettkalibrierung, plausible Schaftgeometrie und konsistente Punkte bei kleiner Bildverschiebung sowie in verschiedenen Frames derselben Episode. Mit dem 20.000-Bilder-Checkpoint blieben null von 240 Kandidaten. Mit dem Replay-Checkpoint blieben zwei Bilder aus einer Episode. Auf dieser Basis wurde kein reales Fine-Tuning gestartet.

`vision/review-proposals.cmd` öffnet die 40 vorbereiteten Trainingsbilder mit dem Replay-Modell. Taste V lädt den Vorschlag. Ein Klick korrigiert einen Punkt und Enter speichert. Pseudo-Labels werden ausschließlich über `vision.train --allow-pseudo` zugelassen, und nur im Training. Die geprüften Trainingslabels und die separaten Validierungsbilder können anschließend per `--init` zur Anpassung des 20.000-Bilder-Checkpoints verwendet werden.
