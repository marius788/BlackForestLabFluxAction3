# NexArm V2 · Greifer und SO-101-Replay

## Ursache des Öffnungsplateaus

In den ersten 23 vollständig lesbaren Exportfolgen lagen die Haltemediane auf der SO-101-Skala bei 9,77 % Soll und 13,80 % Ist in den realen Aufnahmen, gegenüber 13,80 % Soll und 18,26 % Ist in der Simulation. In jedem Paar lag der simulierte Sollwert höher. Die mediane Differenz betrug +4,15 Prozentpunkte. Die ursprüngliche Eingabe für die Aktuatoren ist `observation.state`. Damit wird eine bereits durch den realen Greifkontakt beeinflusste Position als neuer Befehl verwendet.

Das erklärt den Sollwertfehler. In allen vier Replay-Modi lag der simulierte Istwert im ersten gepaarten Versuch trotzdem bei rund 18,26 %. Der V2-Kollisionskörper des Bauern ist eine Kapsel mit durchgehend 5,2 mm Radius oberhalb des separaten 17,6-mm-Fußes. In den drei untersuchten Zügen lag der Kontakt rund 21–23 mm oberhalb des Fußes. Die Backen treffen dort auf die 10,4 mm breite Kapsel. Der Positionsaktuator erreicht im Stillstand schon bei rund 0,012 mm Sollabweichung der angetriebenen Einzelbacke das Kraftlimit von 116,3 N. Die beobachteten Abweichungen liegen deutlich darüber. Bei den beidseitigen Kontakten lagen rund 58 N je Backe und etwa 0,54 mm modellierte Eindringtiefe je Seite an. So bleiben rund 9,31 mm Spalt beziehungsweise 18,26 % Öffnung.

| Eingriff auf denselben drei Zügen bei beiden Geschwindigkeiten | Haltemedian SO-101 | Nominaler Spalt | Beobachtung |
| --- | ---: | ---: | --- |
| A · gemessene Positionen als Befehle | 18,26 % | 9,31 mm | Kapsel, rund 58 N je Backe |
| D · reale Befehle und kalibrierte Dämpfung | 18,26 % | 9,31 mm | Dasselbe Kontaktgleichgewicht |
| D mit CAD-Backen und detaillierteren Figurenkollisionen | 17,43 % | 8,89 mm | Separater Kopf und Kragen, anderer Kontaktwinkel |
| D mit halber Aktuatorkraft | 18,97 % | 9,67 mm | Weniger Eindringtiefe, weiterer Spalt |
| D ohne Paarung zwischen Arm und Zielbauer | 9,77 % | 4,98 mm | Istwert folgt dem Sollwert, der Bauer bleibt auf dem Brett |

Die Eingriffe wurden ausschließlich ohne Renderer ausgeführt. Der Versuch ohne Arm–Bauer-Kontakt behält Brett- und Figurenkontakte bei. Der reale Median von 13,80 % entspricht nominell 7,04 mm. Bei realen 9,77 % Soll ergeben sich nominell 4,98 mm. Die Umrechnung gilt für die NexArm-Parallelbacken im Modell. Sie ergibt sich aus 25,5 mm pro Backe und der Umkehrung `SO-101 = 100 − NexArm`. Ein Prozentpunkt entspricht 0,51 mm Gesamtspalt, ein Encodertick aus dem Bereich 1195–2833 rund 0,031 mm Gesamtweg. Die SO-101-Referenzhardware hat einen Scherengreifer. Die Prozentwerte beschreiben den als Ziel verwendeten Gelenkrahmen. Ein kalibrierter realer Backenspalt unter Last, ein realer Reibungskoeffizient und die reale Klemmkraft sind in den Aufzeichnungen nicht enthalten.

## Modell und Zeitbezug

- Die Szene bindet `nexarm.xml`, `workcell.xml`, `board.xml` und `pieces.xml` ein. Das Laufzeitprofil platziert das Brett bei x = 30,25 mm, y = −239,5 mm und z = 54 mm. Alle Vergleiche verwenden diese Geometrie und dieselben Kameras, Materialien und Lichter. Der Brettkontakt hat Gleitreibungsparameter 1,0 und erhöhte Priorität. Beide Backen und die Figuren haben für die Pad–Figur-Paarung den bisherigen Gleitreibungsparameter 1,5. Dieser Wert stammt aus dem Modell und ist keine reale Messung.
- Im MJCF hat jede Backe 965 N·s/m Gelenkdämpfung, 2,56 N modellierte Gelenkreibung und 34 kg reflektierte Trägheit. Der Aktuator hat 9,6915 × 10⁶ N/m Positionsverstärkung, 4,8265 × 10⁵ N·s/m Geschwindigkeitsverstärkung und einen Kraftbereich von ±116,3 N. Die direkte Pad-Kontaktreferenz beträgt −230000/−150. Der Solver verbindet nur die beiden Rack-and-Pinion-Backen per Gelenkgleichung. Die Bauern haben freie Gelenke. A bis D verwenden 17 Schritte pro Frame, rund 1,96 ms pro Schritt. Die Detailprüfung verwendet zusätzlich CAD-Backen, zusammengesetzte Figuren und 34 Schritte pro Frame.
- Gelenk- und Aktuatorgrenzen liegen für den Greifer bei 0–25,5 mm Einzelbackenweg. Das Plateau liegt im Inneren und tritt mit verschiedenen Sollwerten auf. `config/joint_limits.json` beschreibt Quantilgrenzen für den Inferenz-Client und wird im Variantenexport nicht als weiterer Clip angewendet. Nach dem Lesen der SO-101-Daten kommt einmal die inverse Gelenkabbildung zum Einsatz. Der Datensatz erhält einmal die Rückabbildung aus NexArm in SO-101.
- Real und simuliert wird die Beobachtung vor dem Befehl derselben Zeile erfasst. Die 90- und 110-%-Varianten verwenden ein gemeinsames Zeitschema bei 30 Hz. Zustände werden linear interpoliert, reale Befehle bis zum nächsten Quellzeitpunkt gehalten. Die beiden Kameras bilden den gemessenen USB-Versatz von zwei Frames beziehungsweise rund 67 ms ab. Dieser Versatz wird nur für Bilder angewendet. Die in D aus freien V2-Anfahrten kalibrierte Servoreaktion steckt im vorhandenen `action_dynamics`-Profil und in der Aktuatorintegration.
- Die realen `action`-Werte stammen aus der von LeRobot aufgezeichneten Teleop-Befehlsspur. Der Recorder beobachtet zuerst und sendet anschließend. Die NexArm-Firmware bekommt daraus gerundete Encoderziele. Im synthetischen Export ist `action` der akzeptierte Sollwert, `observation.state` die aus der Physik ermittelte Vorbefehlsposition. Beim Hybridmodus sind die ersten fünf Sollwerte aus gemessenen Armgelenkpositionen abgeleitet. Der Greifer bekommt den aufgenommenen Befehl.

## Reproduzieren

Im Verzeichnis `nexarm-f3a` in PowerShell ausführen. Der Audit arbeitet ohne Kameras und schließt die Quellen 40–45, 70–75 und 83–89 aus. Diese 19 Folgen bleiben für die unabhängige Evaluation. Die 71 Trainingsfolgen werden für die realen Gelenkstatistiken verwendet. Die gepaarte Physikprüfung nutzt die 51 Versuche aus dem ursprünglichen Screening einschließlich verworfener Bewegungen und simuliert für jeden Versuch beide Geschwindigkeiten.

```powershell
$base = 'H:\Meine Ablage\01_STUDIUM_HKA\03_WS_26_27_Shenzhen\Reinforcement_Learning\FluxAction\lerobot\local'
$baseline = Join-Path $base 'Schach_V2_Sim50_20261214_180631'
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
uv run --offline --project plugin --with mujoco python -u cloud\audit_gripper_replay.py --baseline-run $baseline --out "outputs\greifer_$stamp" --compare-detail
uv run --offline --project plugin --with mujoco python -u cloud\audit_gripper_replay.py --baseline-run $baseline --out "outputs\kontakt_$stamp" --interventions
```

Der alte Start- und Wiederaufnahmepfad verwendet standardmäßig weiterhin State-Replay. Der Quellstand des ursprünglichen Laufs ist Hauptrepository `ec45c155243d512e5c58e35db11ad51b62e5f3ae`, externer NexArm-MJCF-Checkout `6414af321978a3194cd1aa7c23e7d0bb5102de06` und MuJoCo 4.1.0. Bei Bedarf kann `sim-50.cmd --resume-check Schach_V2_Sim50_20261214_180631` den Fortschritt nach einem Abbruch lesend prüfen.
