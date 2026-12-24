# Queens Kiss: Warum Modell 1 am echten Arm Handkorrekturen brauchte

Stand: 24.12.2026. Das neue Modell 1 (`real_sharp`, Seed 2, Schritt 70 000) läuft am Arm ohne versetztes Abstellen der Dame: 4 von 7 Läufen komplett erfolgreich, darunter die letzten 3 in Folge. Details unter [Test am Arm](#test-am-arm-24122026).

## Kurzfassung

- Modell 1 (Residual-SAC, `qk_residual/seed4`) lief am Arm nur mit zwei Handkorrekturen gut: tieferer Stoß (`--qk-push-steps 62,70`) und versetztes Abstellen der Dame (`--qk-place-shift 17,22`).
- Hauptursache ist das Bild der Greiferkamera: In der Simulation waren dunkle Flächen grau, in echt sind sie schwarz. Auf echte Bilder antwortete das Modell mit einer fast konstanten falschen Korrektur.
- Dazu steht das echte Brett etwa 8 mm weiter in +y als in der Simulation.
- Mit angepassten Farben, Kameras und Brettlage wurde Modell 1 neu trainiert. Am Arm stellt es die Dame ohne `--qk-place-shift` richtig ab (7 von 7 Läufen, nach Augenmaß).
- Der Stoß ist noch die Schwachstelle. Mit reinem RL fiel der König in 2 von 4 Läufen, mit dem Stoß auf der Demo-Bahn (`--qk-push-steps 62,70`) in 3 von 3.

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

Residual-SAC mit BC-Anker. Start auf dem Login-Knoten: `rl/slurm/qk_real_scene_submit.sh`.

| Lauf | Job | Stand |
|---|---|---|
| `qk_residual_real/seed0` | 785 | bei rund 465 000 von 600 000 Schritten abgebrochen |
| `qk_residual_real_sharp/seed0` bis `seed2` | 795, 804 | je 100 000 Schritte, fertig am 24.12. |
| `qk_residual_real_sharp_shift1/seed0` bis `seed2` | 824 | je 60 000 Schritte mit kleinerem Bildversatz, fertig am 24.12., nicht klar besser |

Von `real` gibt es nur einen Seed.

**Anfang von `real`, Seed 0** (je 50 feste Episoden mit Zufallsversatz):

| Schritt | Phase 1 | Fehler der Dame, Median / 90 % | Dame steht |
|---|---|---|---|
| 20 000 (Demo-Bahn, Netz noch eingefroren) | 52 % | 13,0 / 85,0 mm | 76 % |
| 25 000 | 80 % | 9,0 / 17,8 mm | 94 % |
| 30 000 | 88 % | 7,4 / 15,1 mm | 96 % |
| 35 000 | 96 % | 7,3 / 13,6 mm | 100 % |
| 40 000 | 96 % | 6,3 / 12,2 mm | 98 % |

**Danach stürzte der Lauf ab** (Mittel der Auswertungen im Abschnitt):

| Schritte | Phase 1 |
|---|---|
| 50 000 bis 100 000 | 85 % |
| 100 000 bis 150 000 | 68 % |
| 200 000 bis 250 000 | 38 % |
| 350 000 bis 400 000 | 15 % |

Der BC-Fehler auf den Demos sank dabei von 0,012 auf unter 0,001, und die geschätzten Q-Werte lagen über den erreichten Returns. Das passt zu auswendig gelernten Demos und einem zu optimistischen Critic, ist aber nicht bewiesen. Die schärfere Variante endet deshalb bei 100 000 Schritten. Das vermeidet den Absturz, behebt aber die Ursache nicht.

Der frühe Anstieg geht auch auf den BC-Anker zurück, der das Netz zum Experten zieht. Wie viel das RL selbst beiträgt, zeigt erst ein Vergleich mit reinem BC auf denselben Demos.

## Prüfung an echten Bildern vor dem Arm

`gate_real.py` gibt dem Modell die Bilder aus 12 aufgezeichneten Läufen und misst, wie weit es die Greifposition von der Demo-Bahn weglenkt (x, y, z in mm). Der Arm fährt dabei nicht, das Modell sieht also nicht die Folgen seiner eigenen Korrekturen.

| | Stoß | Abstellen |
|---|---|---|
| `seed4` (alt) | -9,5 / -19,9 / +4,5 | -11,5 / -14,1 / +15,7 |
| `real`, Schritt 30 000 | -4,8 / +11,9 / +1,2 | -11,5 / +12,6 / +10,3 |
| Ziel | z von -4 bis +3 | x bis ±8, y von 0 bis +16, z bis ±4 |

So viele der 12 Läufe treffen die Zielwerte, gezählt pro Lauf:

| Schritt | Simulation | Stoß | Abstellen |
|---|---|---|---|
| 40 000 | 96 % | 3 | 0 |
| 50 000 | 88 % | 12 | 5 |
| 55 000 | 94 % | 12 | 5 |
| 80 000 | 90 % | 3 | 1 |
| 90 000 | 92 % | 6 | 1 |

Bester Kandidat ist Schritt 55 000. Das Abstellen ist noch zu ungenau für den Arm. Die Zielwerte sind selbst gesetzt, und die Simulationswerte stammen aus nur 50 Episoden, die auch zur Auswahl dienten.

## Neue Prüfung: Wo würde die Dame landen?

Die Prüfung oben misst nur den Abstand zur Demo-Bahn. `gate2.py` (24.12.) misst gegen ein echtes Ziel:

1. In 13 Läufen steht die Dame nach dem Abstellen gut sichtbar. Ihre Lage wird im Bild der Brettkamera gemessen.
2. Daraus und aus dem gefahrenen Weg folgt, wie weit der Arm von der Demo-Bahn hätte abweichen müssen: im Mittel 6,5 mm in x und 9,1 mm in y.
3. Jedes Modell bekommt die Bilder dieser Läufe. Seine Korrekturen laufen durch die Armsteuerung, und der Abstand zum Ziel ist der vorhergesagte Landefehler.

Läufe mit und ohne `--qk-place-shift` ergeben im Mittel auf etwa 4 mm dasselbe Ziel, obwohl der Arm rund 28 mm woanders abstellte. Unterschiede von wenigen Millimetern zwischen Modellen sind deshalb nicht aussagekräftig.

| Modell | Landefehler (Median) | höchstens 10 mm | Stoß | Simulation |
|---|---|---|---|---|
| `seed4` (alt, ohne Handkorrekturen) | 28,3 mm | 0/13 | 0/13 | |
| reine Demo-Bahn | 11,3 mm | 3/13 | 13/13 | 52 bis 58 % |
| `real` seed0, 55 000 | 9,8 mm | 7/13 | 12/13 | 94 % |
| `real_sharp` seed2, 70 000 | 6,8 mm | 9/13 | 11/13 | 90 % |
| `real_sharp` seed1, 50 000 | 6,5 mm | 12/13 | 1/13 | 94 % |

Nur 27 von 65 Ständen landen genauer als die reine Demo-Bahn. Es wurden viele Stände an denselben 13 Läufen verglichen, der Sieger braucht deshalb frische Aufnahmen. Die Vorhersage ersetzt den Test am Arm nicht: Umfallen der Dame und Folgen der eigenen Korrekturen sind nicht enthalten.

## Test am Arm (24.12.2026)

Modell 1: `policies/queens_kiss_v2/qk_real_sharp/seed2/policy.pt` (Schritt 70 000, 45 von 50 Episoden in der Simulation). Königserkennung und Modell 2 sind unverändert. `--qk-place-shift` war in allen Läufen aus. Bewertet wurde anhand der Kamerabilder, der Landefehler der Dame ist nicht gemessen.

| Lauf | Stoß | Dame steht | König umgestoßen | König in der Kiste | Bemerkung |
|---|---|---|---|---|---|
| `qk3_rl_01` | reines RL | ja | ja | **ja** | |
| `qk3_rl_02` | reines RL | ja | nein | nein | König nur zur Seite geschoben |
| `qk3_rl_03` | reines RL | ja | nein | nein | König blieb außen am Greifer hängen |
| `qk3_rlpush_01` | Demo-Bahn | ja | ja | nein | Abbruch bei der Rückfahrt, Handgelenk am Anschlag |
| `qk3_rlfix_01` | Demo-Bahn | ja | ja | **ja** | erster Lauf mit begrenztem Handgelenk |
| `qk3_rlpush_02` | Demo-Bahn | ja | ja | **ja** | mit begrenztem Handgelenk |
| `qk3_rl_04` | reines RL | ja | ja | **ja** | |

| Stoß | König umgestoßen | komplett erfolgreich |
|---|---|---|
| reines RL | 2 von 4 | 2 von 4 |
| Demo-Bahn in den Schritten 62 bis 69 | 3 von 3 | 2 von 3, nach der Korrektur am Handgelenk 2 von 2 |

![Lauf qk3_rlpush_02 von Anfang bis Ende](qk_sim2real/arm_qk3_rlpush_02.jpg)

**Stoß:** Reines RL fährt in den Schritten 62 bis 69 rund 10 mm in y neben der Demo-Bahn. `gate2.py` hat beim Stoß nur die Höhe geprüft und das deshalb nicht gezeigt. Ob der Versatz die Ursache ist, ist nicht bewiesen.

**Handgelenk:** Das echte Handgelenk kam in 48 Läufen nie über 92,0°, auch wenn bis zu 99,3° verlangt wurden. Das neue Modell lässt die Dame steiler los, dadurch lag das Ziel der Rückfahrt nach der Königsmessung bei 97,6° und der Lauf brach ab. `rl/qk_pipeline.py` begrenzt dieses Ziel jetzt auf 91,5° (`WRIST_REACH_DEG`), ein Test stellt den Abbruch nach. `qk3_rl_04` lief noch ohne diese Änderung.

**Aussagekraft:** 7 Läufe an einem Abend mit festem Aufbau sind zu wenig für eine Erfolgsquote. Ein direkter Vergleich mit dem alten Modell unter gleichen Bedingungen fehlt.

Startbefehl: siehe [README](../README.md#bester-stand-vom-24122026). Bildstreifen aller Läufe liegen lokal in `outputs/experiments/2026-12-24_qk_real_sharp_arm/`.

## Nächste Schritte

1. Erledigt: Modelle an echten Bildern geprüft, bestes Modell am Arm getestet.
2. 10 Läufe in Folge mit dem Stoß auf der Demo-Bahn, danach 10 mit reinem RL, Brett und Kamera unverändert.
3. Ziel: König fällt und Dame steht in je 9 von 10, Fehler höchstens 15 mm.
4. Reines BC auf denselben Demos und weitere Seeds für den Bericht.

Bis dahin bleibt der alte Stand mit beiden Handkorrekturen die Voreinstellung des Startskripts. Er ist zusätzlich als Git-Tag `qk-real-working-2026-12-23` gesichert, siehe [README](../README.md#funktionierender-stand-vom-23122026).

## Grenzen

- Farben und Kameralage gelten für Licht und Aufbau vom 23.12. Nach Änderungen neu prüfen.
- Spiegelungen auf dem echten Brett fehlen in der Simulation.
- In der Simulation fällt der König leichter um als in echt. Ob der Stoß reicht, zeigt nur der Arm.
- Die Auswerteskripte und Rohdaten liegen lokal in `outputs/experiments/2026-12-23_qk_simreal/` und damit nicht in Git.
