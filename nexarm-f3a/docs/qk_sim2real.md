# Queens Kiss: Warum Modell 1 am echten Arm Handkorrekturen brauchte

Stand: 23.12.2026, abends. Das Training läuft noch, am Arm ist das neue Modell noch nicht getestet.

## Kurzfassung

- Modell 1 (Residual-SAC, `qk_residual/seed4`) lief am Arm nur mit zwei Handkorrekturen gut: tieferer Stoß (`--qk-push-steps 62,70`) und versetztes Abstellen der Dame (`--qk-place-shift 17,22`).
- Hauptursache ist das Bild der Greiferkamera: In der Simulation waren dunkle Flächen grau, in echt sind sie schwarz. Auf echte Bilder antwortete das Modell mit einer fast konstanten falschen Korrektur.
- Dazu steht das echte Brett etwa 8 mm weiter in +y als in der Simulation.
- Mit angepassten Farben, Kameras und Brettlage wird Modell 1 neu trainiert, ohne Handkorrekturen.

## Belege für die Ursache

Alle Messungen nutzen aufgezeichnete Läufe unter `outputs/runs/`.

**Eingabe tauschen** (6 Läufe, gleiche Armbahn, Schwenk-Korrektur in den Schritten 62 bis 69):

| Eingabe | Korrektur |
|---|---|
| echte Bilder | 0,62 bis 0,74 |
| Brettkamera aus der Simulation | 0,70 bis 0,77 |
| Greiferkamera aus der Simulation | -0,12 bis -0,02 |
| Gelenkwerte aus der Simulation | 0,62 bis 0,69 |

Nur das Greiferbild ändert das Verhalten. Färbt man das echte Greiferbild auf Simulationsfarben um, verschwindet der Fehler ebenfalls (4 Läufe).

**Altes Modell in der Simulation** (je 12 Episoden, ohne Handkorrekturen): Mit alten Farben gelingt Phase 1 in 12 von 12 Fällen, mit den echten Farben in 4 von 12.

**Brettlage:** Zwei getrennte Gruppen von je 4 Läufen ergeben +6 bis +10 mm in y. Der Versatz in x ist nicht eindeutig bestimmbar, weil er sich mit der Kameralage verrechnet.

## Was geändert wurde

Die Änderungen stecken in Szenenprofilen in `rl/qk_env.py`. Ohne Profil bleibt die Simulation wie vorher.

| | `default` (alt) | `real` | `real_sharp` |
|---|---|---|---|
| Farben | alt | an echte Bilder angepasst | neu angepasst |
| Brettkamera | alte Lage | Kalibrierung vom 23.12. | Kalibrierung vom 23.12. |
| Greiferkamera | alte Lage | alte Lage | um 1,9° und 4,4° gedreht, 14 mm verschoben |
| Rendern | grob | grob | dreifach feiner, dann gemittelt |
| Brettversatz | ±2 mm | x ±8 mm, y 8 ±9 mm | wie `real` |
| Licht | ±6 % | Helligkeit, Gamma, Schwarzwert, Farbstich | wie `real` |
| Episode | ganze Aufgabe | nur Phase 1 | nur Phase 1 |
| Toleranz für die Dame | 27 mm | 15 mm | 15 mm |

Die Demos wurden neu gesammelt. Der Experte zielt jetzt auf das verschobene Brett statt die Bahn blind abzufahren.

**Ähnlichkeit mit echten Bildern** (56 Bilder aus 4 Läufen, die nicht zum Anpassen der Farben dienten):

| Profil | Abweichung Brett / Greifer | Korrelation Brett / Greifer |
|---|---|---|
| `default` | 57,9 / 78,8 | 0,58 / 0,47 |
| `real` | 26,6 / 60,0 | 0,80 / 0,56 |
| `real_sharp` | 25,9 / 48,0 | 0,81 / 0,69 |

Die 4 Läufe wurden für die Lage der Greiferkamera mitbenutzt, für diesen Teil sind sie also nicht unabhängig.

![Echte Bilder und die drei Profile](qk_sim2real/kameras_echt_vs_simulation.png)

## Training

Residual-SAC mit BC-Anker, 600 000 Schritte. Start auf dem Login-Knoten: `rl/slurm/qk_real_scene_submit.sh`.

| Lauf | Job | Stand |
|---|---|---|
| `qk_residual_real/seed0` | 785 | läuft |
| `qk_residual_real_sharp/seed0` | 790 | startet nach 785 |

Die Seeds 1 und 2 von `real` wurden zugunsten von `real_sharp` zurückgestellt. Für den Bericht fehlen sie noch.

**Zwischenstand `real`, Seed 0** (je 50 feste Episoden mit Zufallsversatz):

| Schritt | Phase 1 | Fehler der Dame, Median / 90 % | Dame steht |
|---|---|---|---|
| 20 000 (Demo-Bahn, Netz noch eingefroren) | 52 % | 13,0 / 85,0 mm | 76 % |
| 25 000 | 80 % | 9,0 / 17,8 mm | 94 % |
| 30 000 | 88 % | 7,4 / 15,1 mm | 96 % |
| 35 000 | 96 % | 7,3 / 13,6 mm | 100 % |
| 40 000 | 96 % | 6,3 / 12,2 mm | 98 % |

Der frühe Anstieg geht auch auf den BC-Anker zurück, der das Netz zum Experten zieht. Wie viel das RL selbst beiträgt, zeigt erst ein Vergleich mit reinem BC auf denselben Demos.

## Prüfung an echten Bildern vor dem Arm

`gate_real.py` gibt dem Modell die Bilder aus 12 aufgezeichneten Läufen und misst, wie weit es die Greifposition von der Demo-Bahn weglenkt (x, y, z in mm). Der Arm fährt dabei nicht, das Modell sieht also nicht die Folgen seiner eigenen Korrekturen.

| | Stoß | Abstellen |
|---|---|---|
| `seed4` (alt) | -9,5 / -19,9 / +4,5 | -11,5 / -14,1 / +15,7 |
| `real`, Schritt 30 000 | -4,8 / +11,9 / +1,2 | -11,5 / +12,6 / +10,3 |
| Ziel | z von -4 bis +3 | x bis ±8, y von 0 bis +16, z bis ±4 |

Schritt 30 000 besteht beim Stoß, beim Abstellen noch nicht (x und z). Die Zielwerte sind selbst gesetzt.

## Nächste Schritte

1. Fertige Modelle an den echten Bildern prüfen und das beste auswählen.
2. Trockenlauf mit Live-Bildern, danach Phase 1 ohne König, dann mit König.
3. 10 Läufe ohne Handkorrekturen. Ziel: König fällt und Dame steht in je 9 von 10, Fehler höchstens 15 mm.
4. Reines BC auf denselben Demos und weitere Seeds für den Bericht.

Bis dahin bleibt der Stand mit Handkorrekturen die Voreinstellung des Startskripts. Er ist zusätzlich als Git-Tag `qk-real-working-2026-12-23` gesichert, siehe [README](../README.md#funktionierender-stand-vom-23122026).

## Grenzen

- Farben und Kameralage gelten für Licht und Aufbau vom 23.12. Nach Änderungen neu prüfen.
- Spiegelungen auf dem echten Brett fehlen in der Simulation.
- In der Simulation fällt der König leichter um als in echt. Ob der Stoß reicht, zeigt nur der Arm.
- Die Auswerteskripte und Rohdaten liegen lokal in `outputs/experiments/2026-12-23_qk_simreal/` und damit nicht in Git.
