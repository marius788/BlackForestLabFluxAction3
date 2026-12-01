# Swarm-Auftrag: MuJoCo-Simulation ununterscheidbar von den echten Fine-Tuning-Aufnahmen machen

Du bist der **Lead** eines Agent-Swarms. Lies diesen Auftrag vollständig, bevor du Aufgaben verteilst.
Arbeitsverzeichnis: `C:\SZTU\Reinforcment Learning\LeRobot\nexarm-f3a`.
Sprache für Berichte: Deutsch. Code, Bezeichner, Commit-Messages und Logs: Englisch.

## 1. Ziel

Die MuJoCo-Simulation des NexArm (Schach-Szene) soll Videos erzeugen, die im **Dateiformat**, im
**Aufbau** (Szene, Kamerapositionen, Bildausschnitt), **Frame für Frame**, in der **Bildqualität**
(Schärfe, Rauschen, Farben, Vignette, Kompression) und in **Licht und Schatten** den echten
Aufnahmen entsprechen, mit denen FLUX.3 Action fine-getuned wurde. Das Ergebnis ist ein
LeRobot-Datensatz aus der Simulation, den die Trainings- und Inferenz-Pipeline ohne Änderung
genauso liest wie den echten.

„Gleich“ heißt hier: messbar innerhalb der Toleranzen aus Abschnitt 5, nicht „sieht ähnlich aus“.

## 2. Referenzdaten (Ground Truth, nur lesen)

- Original: `H:\Meine Ablage\02_ARBEIT_&_PROJEKTE\FluxAction\lerobot\local\V1SchachBauer_clean`
- Byte-identische lokale Kopie (schneller, bevorzugt): `..\local\V1SchachBauer_clean`
- **Beide Ordner niemals verändern.** Nichts hineinschreiben, nichts neu encodieren.

Fakten (bereits ausgelesen, bitte selbst gegenprüfen):

| Eigenschaft | Wert |
|---|---|
| Format | LeRobot `codebase_version` v3.0, `robot_type` `nexarm_follower` |
| Episoden / Frames | 9 Episoden, 4683 Frames, Längen: 562, 790, 465, 502, 411, 591, 461, 428, 473 |
| Task | `move the white pawn two squares forward` |
| `action`, `observation.state` | float32[6]: `shoulder_pan.pos, shoulder_lift.pos, elbow_flex.pos, wrist_flex.pos, wrist_roll.pos, gripper.pos` (Grad, Greifer 0–100) |
| Kameras | `observation.images.scene`, `observation.images.wrist` |
| Video | AV1 (SVT-AV1 über PyAV), Profil Main, 640×480, `yuv420p`, 30 fps konstant |
| Encoder-Parameter | `crf 30`, `preset 12`, `g 2` (Keyframe jeden 2. Frame), `fast_decode 0` |
| Farb-Tags | `color_range` = tv/limited (1), colorspace/primaries/trc = unspecified (2) |
| Container | MP4, `time_base 1/90000`, Brands `isom av01 iso2 mp41`, Muxer `Lavf61.7.100` |
| Ablage | eine MP4 pro Kamera, alle Episoden hintereinander; Grenzen über `from_timestamp`/`to_timestamp` in `meta/episodes/chunk-000/file-000.parquet` |
| Bitrate (Mittel über alle Episoden) | scene ≈ 5,63 Mbit/s, wrist ≈ 4,47 Mbit/s |

Aufnahmeweg der echten Daten: upstream LeRobot (Commit `2f05d8f`) + Plugin `lerobot_robot_nexarm`,
`config/record.yaml` mit `streaming_encoding: true`, `encoder_threads: 2`.

## 3. Ist-Zustand (nicht bei null anfangen)

| Datei | Inhalt |
|---|---|
| `cloud/sim.py` | `MujocoRobot`: Grad ↔ MuJoCo-Gelenke (`SIGN`, `OFFSET`, Follower-Kalibrierung), Rendering, schreibt bisher nur ein Side-by-side-Video mit OpenCV `mp4v` |
| `cloud/sim_camera.py` | `apply_appearance` (Brett-Ausrichtung, Pappkarton, Tisch, Lampe, Headlight, Materialien), `CameraModel` (Fischauge, Blur/Sharpen, Vignette, CCM, LUT, Rauschen), `codec_roundtrip` (AV1), `fit` |
| `cloud/camera_stats.py` | Bildstatistiken (Perzentile, Weiß-/Schwarzpunkt, Sättigung, Rauschen, HF-Energie, Laplace-Varianz, radiale Helligkeit) |
| `cloud/compare_sim_real.py` | spielt eine echte Episode in der Sim nach, Real|Sim-Raster als H.264 |
| `config/sim_camera.json` | aktuelle Kamera-, ISP-, Material- und Lichtparameter |
| `../Schach/*.xml` | Schachszene; wird von `resolve_scene_path` nach `third_party/.../mjcf/` kopiert. **Nur `../Schach/` bearbeiten, nie die Kopie.** |
| `simulation_data/` | Referenzbilder, Vorher/Nachher-Vergleiche, `03_calibrated_comparison/fit_report.json` |
| `tools/check_f3a_dataset.py` | Formatprüfung für F3A-Datensätze (muss `OK` melden) |
| `tests/test_cloud_integration.py` | bestehende Tests, müssen grün bleiben |

Umgebung: MuJoCo 4.0.1 (unterstützt `light/@bulbradius` für weiche Schatten,
`visual/quality/@shadowsize`, `@offsamples`), PyAV 15.1.0 mit `libsvtav1`, OpenCV 4.13, NumPy 2.2.6.

### Bekannte Lücken (aus `fit_report.json` und den Bildern in `03_calibrated_comparison/frames/`)

1. **Arm-Pose stimmt beim Nachspielen nicht.** In Frame 0 und 280 von Episode 0 steht der Sim-Arm
   anders als der echte. `sim.py` sagt selbst, dass die Richtungen von `shoulder_pan` und `wrist_roll`
   nie geprüft wurden. Solange das nicht stimmt, sind alle Bildvergleiche verfälscht → **zuerst lösen.**
2. **Aufbau der Szene-Kamera:** Echt sieht man links den weißen Labortisch, die Wand und Regale,
   der Arm kommt von oben links ins Bild. In der Sim ist dort überall Pappe. Bildausschnitt und
   Brettlage weichen sichtbar ab.
3. **Figuren:** echt ein magnetisches Staunton-Set, in der Sim einfache Grundkörper.
4. **Render-Artefakte:** Blaustich auf Brett und Figuren in der Wrist-Ansicht (vermutlich Skybox-Gradient
   und `haze="0.15 0.25 0.35"` aus `chess_scene.xml`), halbtransparente graue/beige Rechtecke über
   Feldern und Figuren, cyanfarbene Glanzlichter auf weißen Figuren.
5. **Schatten:** echt weich und diffus (z. B. Greifer und Bauer auf dem Brett, Wrist-Frame 280).
   Sim: gerichtetes Licht aus 3 m Höhe + Punktlampe + Headlight → harte oder fehlende Schatten.
6. **Schärfe/Textur (Szene):** Laplace-Varianz Sim 379 vs. echt 1880; HF-Energie
   0,040/0,0095/0,0028 vs. 0,099/0,045/0,017. Wrist ist näher dran (735 vs. 881).
7. **Zeitliches Rauschen zu niedrig:** Szene 0,68/0,59/0,77 vs. 1,20/0,92/1,35;
   Wrist 0,87/0,71/1,02 vs. 2,02/1,40/1,83.
8. **Farbe/Belichtung Szene:** Sättigung 122 vs. 101; Weißpunkt 223/203/175 vs. 242/223/200.
9. **Radiale Helligkeit Szene:** Sim fällt zum Rand auf 0,62 ab, echt bleibt sie bei ≈ 1,0–1,06
   (mit Spitze 1,30 in Bin 4 durch die helle Wand links).
10. **Ausgabeformat:** Es gibt noch keinen Exporter, der aus der Sim einen LeRobot-Datensatz schreibt.

## 4. Was „Frame für Frame“ bedeutet

- Jede echte Episode wird in der Sim nachgespielt. Episode *n* der Sim hat **exakt** so viele Frames
  wie Episode *n* echt, mit denselben `timestamp`-Werten; Frame *i* der Sim zeigt denselben Moment wie
  Frame *i* echt.
- Die Startaufstellung der Figuren pro Episode wird aus dem jeweils ersten echten Frame bestimmt
  (welche Bauern schon gezogen sind usw.), nicht pauschal angenommen.
- Den Versatz zwischen `observation.state` und Kamerabild im echten Datensatz messen
  (Kamera-Latenz, z. B. per Kreuzkorrelation von Gelenkbewegung und Bildbewegung) und in der Sim
  nachbilden.
- Zu entscheiden und zu begründen: Arm über `observation.state` (genaue Pose) oder über `action`
  (echte Regelstrecke) antreiben. Figuren müssen weiter physikalisch greifbar bleiben.
- Im Sim-Datensatz bleibt `action` die echte Aktion; `observation.state` ist der in der Sim
  gemessene Zustand.

## 5. Abnahmekriterien (Definition of Done)

Alle Bildmetriken werden auf den **dekodierten Videos des Sim-Datensatzes** gemessen, also nach
der echten AV1-Kodierung, nicht auf Roh-Renders.

**A. Format**
- Sim-Datensatz wird über die LeRobot-API (`LeRobotDataset.create` / `add_frame` /
  `save_episode`) mit denselben Video-Einstellungen geschrieben wie bei der echten Aufnahme, nicht über
  einen eigenen FFmpeg-Aufruf.
- `meta/info.json` stimmt in `features`, `fps`, allen `video.*`-Feldern, `robot_type`, Pfadmustern
  und Chunk-Größen mit der Referenz überein. Abweichen dürfen nur `total_episodes`, `total_frames`,
  `splits`.
- Stream-Eigenschaften laut PyAV/ffprobe identisch zu Abschnitt 2 (Codec, Profil, Auflösung,
  Pixelformat, Farb-Tags, Keyframe-Abstand, `time_base`, konstante 30 fps).
- `uv run --project plugin python tools\check_f3a_dataset.py <pfad>` meldet `OK`.
- `LeRobotDataset` lädt den Datensatz, und ein Batch hat dieselben Keys, Shapes und Dtypes wie ein
  Batch aus der Referenz.

**B. Frames und Aufbau**
- Frame-Anzahl und Timestamps pro Episode exakt gleich.
- Arm-Silhouette (Maske des schwarzen Arms) Sim vs. echt: IoU ≥ 0,85 im Median über alle Frames,
  für scene und wrist getrennt.
- Brettecken: Reprojektionsfehler ≤ 3 px (scene) und ≤ 5 px (wrist).

**C. Bildqualität** (pro Kamera, Median über alle Episoden)
- `mean_rgb` ±3, Perzentile p5/p50/p95 ±5 je Kanal, Weißpunkt ±5, `saturation_mean` ±5
- Laplace-Varianz und HF-Energie ±15 %
- räumliches und zeitliches Rauschen ±15 %
- radiale Helligkeit ±0,05 je Bin
- Bitrate bei gleichem `crf 30` ±20 % (gute Gesamtprobe für Detail- und Rauschgehalt)

**D. Licht und Schatten**
- Weiche Schatten von Arm, Greifer und Figuren sichtbar, Richtung und Weichheit wie in den echten
  Frames (Lichtrichtung aus den Schatten in den Referenzbildern schätzen).
- Keine der Artefakte aus Abschnitt 3, Punkt 4.

**E. Gegen Überanpassung**
- Parameter nur auf den Episoden 0–5 anpassen, Abnahme auf den Episoden 6–8.

**F. Stretch (optional)**
- Domain-Classifier-Test: ein kleiner Klassifikator auf Bild-Features unterscheidet echt und Sim
  höchstens mit ≈ 60 % Genauigkeit.
- Policy-Test: `cloud/replay_eval.py` liefert auf Sim-Frames ähnliche Action-Chunks wie auf echten.
  **Nur nach ausdrücklicher Freigabe durch mich**, weil er Cloud-GPU-Kosten verursacht.

## 6. Rollen im Swarm und Datei-Zuständigkeiten

Jede Datei hat genau einen Besitzer. Wer eine fremde Datei ändern will, postet einen Patch-Vorschlag
an den Lead.

| Agent | Aufgabe | Besitzt |
|---|---|---|
| **Lead** | Phase 0, Integration, Konflikte, Endbericht. Einziger, der `config/sim_camera.json` schreibt (Agents posten JSON-Patches). | `config/sim_camera.json`, `simulation_data/README.md` |
| **A1 Messung** | Bewertungs-Harness: ein Befehl → Scoreboard-JSON (alle Kriterien aus Abschnitt 5, pass/fail) + Kontaktabzug + Real\|Sim-Video. Misst Kamera-Latenz, schätzt Lichtrichtung aus den Referenzschatten. Liefert als Erstes. | `cloud/camera_stats.py`, neu `cloud/sim_metrics.py`, `cloud/compare_sim_real.py` |
| **A2 Kinematik & Timing** | Gelenk-Mapping (`SIGN`, `OFFSET`, Kalibrierung), Replay-Strategie, Latenz, Startaufstellung pro Episode. Ziel: Silhouetten-IoU und Frame-Gleichheit. | `cloud/sim.py` |
| **A3 Szene & Geometrie** | Kamera-Extrinsik und -Intrinsik, Brettlage, Staunton-Figuren als Meshes (Kollision weiter einfach und stabil), Labortisch/Wand/Regale (statische Hintergrund-Textur aus dem Median echter Frames ist erlaubt), Artefakte entfernen. | `../Schach/*.xml`, neu `cloud/sim_scene.py` |
| **A4 Licht, Schatten, Material** | Lichtaufbau wie im Labor, weiche Schatten (`bulbradius`, `shadowsize`, `offsamples`), Skybox/Haze neutralisieren, Spekular/Reflexion der Figuren und des Bretts. | neu `cloud/sim_lighting.py` |
| **A5 Kamera-ISP** | Fischauge, Schärfe/Kantenanhebung, Vignette, CCM, LUT, räumliches und zeitliches Rauschen neu fitten – erst wenn A3 und A4 fertig sind, durch den echten AV1-Weg. | `cloud/sim_camera.py` (`CameraModel`, `fit`, `codec_roundtrip`) |
| **A6 Datensatz-Export** | Neuer Exporter: spielt alle echten Episoden nach (später auch Policy-Rollouts) und schreibt einen LeRobot-v3.0-Datensatz nach Abschnitt 5A. Dazu ein Starter `sim-record.cmd`. | neu `cloud/sim_record.py`, `sim-record.cmd` |

## 7. Ablauf

**Phase 0 – Lead**
1. Baseline: `compare_sim_real.py` auf Episode 0 mit dem aktuellen Stand laufen lassen, Ergebnis als
   Baseline-Scoreboard ablegen.
2. `apply_appearance` aus `cloud/sim_camera.py` ohne Verhaltensänderung aufteilen in
   `cloud/sim_scene.py` (Geometrie) und `cloud/sim_lighting.py` (Licht, Material). Nachweis: Roh-Render
   von Frame 0 vor und nach dem Umbau pixelgleich.
3. Board-Regeln festlegen (Abschnitt 8) und Aufgaben verteilen.

**Phase 1 – parallel:** A1 (Harness), A2 (Kinematik), A6 (Exporter-Gerüst, zunächst mit dem
aktuellen Rendering).

**Phase 2 – parallel, sobald A2 die Pose-Abnahme erreicht:** A3 (Szene) und A4 (Licht). Beide
bewerten auf Roh-Renders ohne ISP gegen die echten Frames (Geometrie, Schattenlage, relative
Helligkeiten).

**Phase 3 – A5:** ISP-Fit auf dem fertigen Szenen- und Lichtstand, Episoden 0–5, durch AV1.

**Phase 4 – Lead + A6:** Kompletter Export aller 9 Episoden, Scoreboard über alle Episoden,
Abnahme auf 6–8. Fehlschläge zurück an den zuständigen Agent, bis alles erfüllt ist oder klar
dokumentiert ist, warum ein Kriterium nicht erreichbar ist.

**Phase 5 – optional, nur mit meiner Freigabe:** Policy-Test aus 5F.

## 8. Board-Regeln für den Swarm

Jeder Post eines Agents enthält:
- geänderte Dateien (Pfad + ein Satz, was sich geändert hat)
- Scoreboard vorher/nachher für die Metriken, die er beeinflusst (Zahlen, keine Adjektive)
- genaue Befehle zum Reproduzieren
- offene Fragen oder Abhängigkeiten an andere Agents

Der Lead hält auf dem Board eine aktuelle Tabelle „Kriterium | Ziel | aktuell | Besitzer“.

## 9. Harte Regeln

- **Umgebung:** Windows 11 ARM64, Python 3.12 x64 (emuliert) über uv. Alle Befehle aus
  `nexarm-f3a`: `uv run --project plugin --with mujoco python ...`. Shell ist PowerShell 5.1:
  kein `&&`/`||`; Verkettung mit `A; if ($?) { B }`. Dateien mit `-Encoding utf8` schreiben.
- **Langsam durch Emulation:** Iterieren auf Episode 0 und jedem n-ten Frame; volle Läufe nur in
  Phase 4. SVT-AV1 mit `svtav1-params lp=1` wie in `codec_roundtrip`, sonst startet es dutzende Threads.
- **Referenzdaten nur lesen** (beide Pfade aus Abschnitt 2). Sim-Datensätze nach
  `..\local\V1SchachBauer_sim_<YYYYMMDD_HHMMSS>` (gitignored). Im Namen muss `sim` stehen, damit
  er nie mit echten Daten verwechselt wird. Herkunft (Commit, Config-Hash, Seeds) in eine Datei
  **neben** den Datensatz schreiben, nicht in `meta/`.
- **Keine echten Pixel pro Frame in die Sim-Ausgabe kopieren.** Erlaubt ist eine statische
  Hintergrund-Textur (Wand, Regale) aus dem Median echter Frames; sie muss im Bericht stehen.
- **Nicht anfassen:** `calibration/`, `plugin/` (upstream LeRobot + Plugin), den Hiwonder-Fork
  (`..\finsh`) – der darf nie in diese Umgebung installiert werden.
- **Keine Cloud-GPU-Aufrufe** (`cloud/galaxy.py`, `server.py`, `replay_eval.py` gegen die Cloud)
  ohne meine ausdrückliche Freigabe.
- **Kein git commit, kein push.** Am Ende listet der Lead alle geänderten und neuen Dateien auf.
- **Deterministisch:** feste Seeds; derselbe Befehl erzeugt denselben Datensatz.
- **Tests:** `uv run --project plugin --with mujoco python -m pytest tests -q` muss am Ende grün
  sein. Neue Module bekommen eigene Tests (mindestens: Exporter schreibt gültiges `info.json`,
  Frame-Anzahl stimmt, Stream-Eigenschaften stimmen).
- **Ehrlich berichten:** Was eine Toleranz verfehlt, steht mit Zahl im Bericht. Toleranzen nicht
  stillschweigend lockern.

## 10. Endergebnis

1. `cloud/sim_record.py` + `sim-record.cmd`: erzeugt aus einem echten Datensatz den Sim-Zwilling.
2. Aktualisierte `config/sim_camera.json`, `../Schach/*.xml`, `cloud/sim_scene.py`,
   `cloud/sim_lighting.py`, `cloud/sim_camera.py`, `cloud/sim.py`.
3. `simulation_data/05_matched/`: `scoreboard.json` (alle Episoden, alle Kriterien, pass/fail),
   Kontaktabzüge (Start, Anfahrt, Greifen, Ablage, Ende), Real|Sim-Video als H.264 zum Anschauen.
4. Aktualisierte `simulation_data/README.md` mit dem neuen Ordner und den Befehlen.
5. Abschlussbericht auf Deutsch: was erfüllt ist, was nicht (mit Zahlen), verbleibende Lücken und
   nächste sinnvolle Schritte.
