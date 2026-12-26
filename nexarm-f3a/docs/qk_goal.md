# Queens Kiss auf freien Feldern

Stand: 26.12.2026. Dame- und Königsfeld sind frei wählbar. Geprüft ist das bisher nur in der Simulation, am Arm lief es noch nicht.

Es geht um Phase 1: Die Dame wird gegriffen, stößt den König um und steht danach auf seinem Feld. Der König kommt hier noch nicht in die Kiste.

## Kurzfassung

- Die Bahn wird für jedes Feldpaar berechnet, eine eigene Demo ist nicht nötig. 2559 von 3660 Feldpaaren sind für den Arm möglich.
- Auf fünf Testpaaren gelingt Phase 1 mit der berechneten Bahn in 196 von 200 Episoden, der Abstellfehler liegt im Median bei 5,0 mm.
- **Das RL-Netz auf dieser Bahn bringt keinen Vorsprung** (1 Seed, 100 000 Schritte): Auf den acht trainierten Paaren ist es gleich gut (194 gegen 194 von 200), auf den fünf neuen schlechter (184 gegen 196). Ein Netz nur aus Demos schafft dort 168.
- **Ohne Bahn fährt das Netz auch auf Feldern, die es nie gesehen hat** (1 Seed): 147 von 200 neuen Paaren gelingen, auf den fünf Testpaaren 176 von 200 Episoden. Die berechnete Bahn bleibt besser (186 und 196). Ob das am Üben liegt oder nur am längeren Lernen aus Demos, ist offen. Der Kontrolllauf dazu fehlt noch.
- Auf d5→e5 ist die berechnete Bahn in der Simulation besser als die bisherige feste Bahn: 93 % statt 45 % in der Szene `real_sharp`.
- Am Arm unterbricht eine kurze Pause den Stoß. Das zeigen die Läufe vom 24.12. Die neue Steuerung sendet den Stoß deshalb in einem Stück.
- Mit Bahn bleibt für das RL in der Simulation wenig Luft. Ein Experte, der die wahren Positionen kennt, schafft 198 von 200 und 1,7 mm.

## Daten

67 Episoden aus sieben Aufnahmen vom 24.12.2026. Felder und Erfolg sind an den Videos geprüft, die Zahlen stehen in `rl/qk_goal_demos.json`.

| Aufnahme | Feldpaar | brauchbar | Verwendung |
|---|---|---|---|
| 182348 | c5→e5 | 10 von 11 | Bahn abstimmen |
| 184024 | d4→e5 | 10 von 12 | Bahn abstimmen |
| 184919 | d5→f5 | 12 von 13 | Bahn abstimmen |
| 185717, 190821 | c5→f5 | 13 von 13 | Bahn abstimmen |
| 191539 | 14 verschiedene | 15 von 17 | nur prüfen |
| 182036 | keines | 0 von 1 | keine |

- Sechs Episoden scheiden ganz aus: In fünf werden die Figuren von Hand bewegt, in einer (191539, Episode 0) greift der Arm den König statt der Dame.
- In 184024, Episode 11, verschiebt der Greifer die Dame nach dem Loslassen. Dort fehlt nur der Abstellpunkt.
- Der Aufgabentext der Daten nennt einen weißen Bauern. Gegriffen wird immer die Dame.

## Berechnete Bahn

`rl/qk_goal_tracks.py` berechnet Greifen, Anheben, Stoß, Abstellen und Loslassen per inverser Kinematik. Die Zahlen dafür (Höhen, Neigung, Tempo des Stoßes) stammen aus den vier wiederholten Feldpaaren. Pausen der Demos entfallen, das Handgelenk bleibt unter 91,5°.

**Erreichbare Paare** (`rl/qk_goal_reachable.json`), nach der Reihe des Königs:

| Reihe des Königs | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| möglich | 120 von 420 | 240 von 420 | 420 von 420 | 480 von 480 | 480 von 480 | 470 von 480 | 349 von 480 | 0 von 480 |

Die übrigen Paare scheiden aus, weil ein Gelenk für den Stoß zu langsam ist, der Arm nicht hinkommt oder der König auf eine andere Figur fiele. Den Grund für ein Paar nennt `python rl/qk_goal_tracks.py show d4 d8`.

![Berechnete Bahn in der Simulation für d4→c5 und c6→c4](qk_goal/berechnete_bahn.jpg)

## Pause im Stoß

Der Client sendet drei Kommandos und wartet dann auf den nächsten Plan. Ein Schritt dauert am Arm dadurch 0,16 s statt 0,10 s. In allen geprüften Läufen vom 24.12. fiel eine dieser Pausen in den Stoß, kurz bevor die Dame den König berührt. Sie wird dadurch auf den letzten 20 mm vor der Königsachse langsamer:

| | mittleres Tempo des Damenfußes auf den letzten 20 mm |
|---|---|
| 60 Demos (vom Menschen gesteuert) | 640 mm/s (80 % der Demos: 506 bis 921) |
| 6 Läufe vom 24.12. | 405 mm/s (272 bis 488) |
| neue Bahn in der Simulation | 621 mm/s |

Das kann erklären, warum der König am 24.12. zweimal stehen blieb, bewiesen ist es nicht. In diesen beiden Läufen war auch der seitliche Versatz am größten (11 und 12 mm, sonst 4 bis 7 mm).

Zwei Änderungen folgen daraus:

- Der Server schickt den ganzen Stoß in einem Plan mit sechs Kommandos.
- Die Simulation macht vor jedem anderen Schritt dieselbe Pause wie der Arm.

## Ergebnisse in der Simulation

Je 200 Episoden mit neuen Zufallszahlen, Szene `real_sharp`, Pausen wie am Arm. Alle vier fahren dieselben Episoden. Der Fehler ist der Abstand der Dame von der Feldmitte, Median der erfolgreichen Episoden.

- **Bahn allein:** die berechnete Bahn ohne Netz.
- **RL-Netz:** korrigiert die Bahn, 100 000 Schritte, 1 Seed (`best.pt` aus Schritt 35 000, gewählt nur auf den Trainingspaaren).
- **nur Demos (BC):** dasselbe Netz, nur aus 240 simulierten Demos geklont.
- **Experte:** kennt die wahren Positionen von Brett und Figuren und ist damit die Obergrenze.

**Testpaare** (nie zum Abstimmen oder Trainieren benutzt):

| Dame → König | Bahn allein | Fehler | mit RL-Netz | Fehler | nur Demos (BC) | Fehler | Experte | Fehler |
|---|---|---|---|---|---|---|---|---|
| d4→c5 | 40 von 40 | 4,9 mm | 40 von 40 | 4,4 mm | 40 von 40 | 6,2 mm | 40 von 40 | 1,2 mm |
| b4→d4 | 39 von 40 | 5,1 mm | 39 von 40 | 4,6 mm | 35 von 40 | 8,2 mm | 40 von 40 | 2,4 mm |
| c6→c4 | 40 von 40 | 5,2 mm | 32 von 40 | 7,2 mm | 40 von 40 | 7,6 mm | 40 von 40 | 1,5 mm |
| d3→e4 | 38 von 40 | 4,5 mm | 37 von 40 | 7,0 mm | 37 von 40 | 6,9 mm | 38 von 40 | 1,9 mm |
| c2→c4 | 39 von 40 | 5,9 mm | 36 von 40 | 6,2 mm | 16 von 40 | 12,9 mm | 40 von 40 | 1,6 mm |
| **zusammen** | 196 von 200 | 5,0 mm | 184 von 200 | 5,7 mm | 168 von 200 | 7,2 mm | 198 von 200 | 1,7 mm |

**Trainingspaare:**

| Dame → König | Bahn allein | Fehler | mit RL-Netz | Fehler | nur Demos (BC) | Fehler | Experte | Fehler |
|---|---|---|---|---|---|---|---|---|
| d5→e5 | 23 von 25 | 5,4 mm | 23 von 25 | 6,2 mm | 22 von 25 | 5,8 mm | 25 von 25 | 2,3 mm |
| c5→e5 | 24 von 25 | 4,5 mm | 25 von 25 | 3,8 mm | 25 von 25 | 4,7 mm | 25 von 25 | 2,3 mm |
| d4→e5 | 24 von 25 | 4,1 mm | 24 von 25 | 5,6 mm | 24 von 25 | 4,4 mm | 24 von 25 | 1,9 mm |
| c5→f5 | 25 von 25 | 3,7 mm | 25 von 25 | 4,9 mm | 24 von 25 | 4,2 mm | 25 von 25 | 2,2 mm |
| c3→c5 | 23 von 25 | 5,9 mm | 24 von 25 | 4,0 mm | 24 von 25 | 3,2 mm | 24 von 25 | 1,5 mm |
| d6→f4 | 25 von 25 | 4,4 mm | 25 von 25 | 5,4 mm | 25 von 25 | 5,0 mm | 25 von 25 | 2,1 mm |
| d6→b4 | 25 von 25 | 4,7 mm | 24 von 25 | 5,7 mm | 25 von 25 | 4,7 mm | 25 von 25 | 2,5 mm |
| a4→c6 | 25 von 25 | 5,5 mm | 24 von 25 | 4,8 mm | 24 von 25 | 5,2 mm | 25 von 25 | 2,7 mm |
| **zusammen** | 194 von 200 | 4,7 mm | 194 von 200 | 4,8 mm | 193 von 200 | 4,8 mm | 198 von 200 | 2,3 mm |

Paarweise verglichen, also Episode für Episode:

- **Neue Paare:** Das RL-Netz verliert 14 Episoden, die die Bahn schafft, und gewinnt 2 (p = 0,004). Gegen das reine Demo-Netz ist es umgekehrt, 26 gewonnen und 10 verloren (p = 0,01).
- **Trainierte Paare:** kein Unterschied zwischen Bahn, RL-Netz und Demo-Netz (3 gegen 3 Episoden, 4,8 gegen 4,7 mm).
- **Lesart:** Das RL generalisiert besser als reines Nachahmen, aber acht Paare reichen nicht. Auf neuen Feldern stört seine Korrektur mehr, als sie hilft. Während des Trainings blieb der Abstellfehler zwischen 4 und 6 mm, ohne Trend.

Auf dem Laptop mit einer neueren MuJoCo-Version schafft die Bahn allein 197 statt 196 der Testepisoden.

**Alte feste Bahn gegen berechnete Bahn** auf d5→e5:

| Szene | Bahn | Erfolg | König fällt | Abstellfehler (alle Episoden) |
|---|---|---|---|---|
| `real_sharp` | feste Bahn (bisher) | 90 von 200 | 76 % | 17,7 mm |
| `real_sharp` | berechnet, zielt auf das gezeichnete Brett | 149 von 200 | 100 % | 10,2 mm |
| `real_sharp` | **berechnet, zielt auf die mittlere Brettlage** | 186 von 200 | 100 % | 6,9 mm |
| `default` | feste Bahn (bisher) | 179 von 200 | 97 % | 8,1 mm |
| `default` | **berechnet** | 198 von 200 | 100 % | 3,0 mm |

Beide Bahnen fuhren dieselben 200 Brettlagen. Ohne die Pausen des Arms ist das Bild ähnlich: 77 gegen 173 von 200 in `real_sharp`.

Das bisherige beste Netz (`qk_real_sharp/seed2`) verbessert die feste Bahn, erreicht die berechnete aber nicht. Auf den ersten 40 dieser Episoden schafft es 25 (ohne Pausen 29), die feste Bahn allein 21 und die berechnete Bahn allein 38.

**Wo liegt der König danach?** Er rollt mit dem neuen Stoß in der Simulation kaum weiter als bisher: im Median 98 mm statt 87 mm auf d5→e5. Auf den anderen Paaren sind es 77 bis 138 mm. In allen 122 Episoden mit der neuen Bahn kann Modell 2 dort einen Griff planen, wenn es die wahre Lage kennt.

## Netz auf der berechneten Bahn

Gleiches Netz und gleiches Verfahren wie bisher: Residual SAC mit BC-Anker, das Netz korrigiert die berechnete Bahn. Neu sind vier Eingaben für Start- und Zielfeld. Bisherige Policies laufen unverändert.

- **Training:** d5→e5, c5→e5, d4→e5, c5→f5, c3→c5, d6→f4, d6→b4, a4→c6
- **Nur Test:** d4→c5, b4→d4, c6→c4, d3→e4, c2→c4
- Ein Stand wird alle 5 000 Schritte gesichert. Den besten (`best.pt`) wählen nur die Trainingspaare aus, die Testpaare kommen erst ganz am Schluss.

Auf dem GPU-Server laufen Demos, Training und Vergleich mit einem Netz ohne RL nacheinander auf einer GPU, zusammen knapp 80 Minuten:

```bash
bash rl/slurm/sync_to_sztu.sh
ssh sztu-gpu bash /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm/qk_goal_submit.sh smoke   # Funktionstest
ssh sztu-gpu bash /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm/qk_goal_submit.sh         # Seed 0, 100 000 Schritte
```

Ergebnisse holen (etwa 20 MB je Seed). `sync_to_sztu.sh --pull` würde auch alle alten Läufe mitbringen:

```powershell
scp -r sztu-gpu:/data/keckmarius/queens_kiss/nexarm-f3a/outputs/rl/qk_goal outputs\rl\
```

## Netz ohne Bahn: das RL lernt die Felder selbst

Mit Bahn löst die Rechnung die neuen Felder, nicht das RL. Ohne Bahn bekommt das Netz nur Bilder, Gelenkwinkel, eine Uhr, Start- und Zielfeld und steuert die ganze Bewegung allein.

**Zwei Dinge sind dafür nötig.** Das zeigt eine Vorstudie am Laptop mit einem Netz, das nur Kommandos lernt (keine Bilder, keine Physik, kein RL). Gezählt sind 200 Feldpaare, die es nie gesehen hat und auf denen es Greifen, Stoß und Abstellen auf wenige Millimeter trifft:

| Takt der Bewegung | Trainingspaare | neue Paare getroffen |
|---|---|---|
| je Paar eigener Takt (bisher) | 200 oder 2200 | 0 % |
| gemeinsamer Takt | 8 | 1 % |
| gemeinsamer Takt | 200 | 80 bis 89 % |
| gemeinsamer Takt | 1900 | 94 bis 96 % |

- **Gemeinsamer Takt** (`CLOCK` in `rl/qk_goal_tracks.py`): Jeder Abschnitt dauert für alle Paare gleich lang, zusammen 118 Schritte oder etwa 19 s am Arm. 1867 der 2559 möglichen Paare passen hinein, auch bei verschobenem Brett. Als Uhr dienen Sinus und Kosinus mehrerer Perioden, die reine Zeit reichte nicht.
- **Viele Paare** (`rl/qk_goal_free_pairs.json`): 200 Paare mit je drei Demos aus der Simulation, 1462 weitere kommen erst beim Üben dazu. 200 Paare und die fünf Testpaare sieht das Netz nie.

**Mit Physik**, zufälligen Lagen und den Pausen des Arms schafft dieses Ersatznetz, gelernt nur aus den Kommandos der 200 Demo-Paare, 45 von 50 Episoden auf den Testpaaren und 38 von 50 auf nie gesehenen Paaren. Der König fällt in 99 von 100 Episoden. Scheitert ein Versuch, dann fast immer, weil die Dame danach zu weit von der Feldmitte steht oder beim Abstellen kippt. Genau das soll das RL verbessern. Die Vorlage im gemeinsamen Takt schafft 23 von 24 Episoden.

**Welches RL-Verfahren?** Das bisherige (SAC) macht ein Netz ohne Bahn schlechter. Das zeigte ein kleiner Lernversuch am Laptop: echte Lernschleife und Physik, keine Kamerabilder, immer dieselben 60 Episoden auf Paaren aus dem Üben. Wer sich nur an die Demos hält, schafft dort 46 von 60.

| Verfahren, Start beim Nachahm-Netz | Erfolge von 60 im Verlauf |
|---|---|
| SAC wie bisher | 31 → 23 → 14 |
| SAC korrigiert nur ein festgehaltenes Nachahm-Netz | 42 → 48 → 42 |
| Üben aus eigenen Erfolgen, erste Fassung | 46 → 45 → 42 |

- **SAC** folgt der Steigung eines gelernten Kritikers. Der ist hier zu ungenau: Schon 2 bis 3 Grad daneben kosten den Erfolg.
- **Beim Üben** zeigte die erste Fassung einen Fehler: Der Arm fährt zum Ausprobieren absichtlich etwas daneben, und das Netz lernte, solche Abweichungen beizubehalten. Nach einem Schritt blieben 59 % davon übrig, beim frischen Nachahm-Netz sind es 3 %. Deshalb übt es das Zurückfinden jetzt mit.

**Üben statt SAC** (`rl/qk_goal_practice.py`): Das Netz fährt 1662 Feldpaare, 1462 davon ohne jede Demo. Es bekommt nur zurück, ob der König fiel und wie genau die Dame auf seinem Feld steht. Aus den drei genauesten eigenen Erfolgen je Paar lernt es weiter, die Demos laufen mit. Die Hälfte der Versuche geht an Paare, die zuletzt schiefgingen. In der Literatur heißt das reward-weighted regression oder Selbstnachahmung.

**Ablauf auf dem GPU-Server:** Demos sammeln, Netz klonen, üben (100 Runden mit je 320 Versuchen, höchstens 2,5 Stunden), Abschlusstest auf den fünf Testpaaren und den 200 neuen Paaren. So ist vorher und nachher direkt vergleichbar.

```bash
ssh sztu-gpu TRACK=no bash /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm/qk_goal_submit.sh smoke
ssh sztu-gpu TRACK=no bash /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm/qk_goal_submit.sh
```

**Ergebnis** (Seed 0, Jobs 920 bis 922 am 26.12.). Der Stand für den Abschlusstest wurde nur nach den Übungspaaren gewählt, er stammt von Versuch 1 280 von 32 000. Der Fehler ist der Median der gelungenen Episoden.

| Dame → König | nur Demos | Fehler | nach dem Üben | Fehler | berechnete Bahn | Fehler | Experte | Fehler |
|---|---|---|---|---|---|---|---|---|
| d4→c5 | 31 von 40 | 7,7 mm | 40 von 40 | 7,6 mm | 40 von 40 | 4,9 mm | 40 von 40 | 1,2 mm |
| b4→d4 | 8 von 40 | 6,6 mm | 34 von 40 | 6,8 mm | 39 von 40 | 5,1 mm | 40 von 40 | 2,4 mm |
| c6→c4 | 22 von 40 | 8,6 mm | 34 von 40 | 7,6 mm | 40 von 40 | 5,2 mm | 40 von 40 | 1,5 mm |
| d3→e4 | 33 von 40 | 6,6 mm | 37 von 40 | 7,0 mm | 38 von 40 | 4,5 mm | 38 von 40 | 1,9 mm |
| c2→c4 | 12 von 40 | 6,6 mm | 31 von 40 | 8,5 mm | 39 von 40 | 5,9 mm | 40 von 40 | 1,6 mm |
| **Testpaare zusammen** | 106 von 200 | 7,4 mm | 176 von 200 | 7,4 mm | 196 von 200 | 5,0 mm | 198 von 200 | 1,7 mm |

200 neue Paare, je eine Episode. Keines davon kam in Demos oder beim Üben vor:

| König auf | nur Demos | Fehler | nach dem Üben | Fehler | berechnete Bahn | Fehler | Experte | Fehler |
|---|---|---|---|---|---|---|---|---|
| Reihe 1 | 2 von 12 | 7,5 mm | 6 von 12 | 8,8 mm | 10 von 12 | 5,6 mm | 11 von 12 | 2,6 mm |
| Reihe 2 | 2 von 10 | 11,7 mm | 7 von 10 | 6,1 mm | 9 von 10 | 6,0 mm | 9 von 10 | 2,0 mm |
| Reihe 3 | 10 von 35 | 9,2 mm | 23 von 35 | 5,9 mm | 30 von 35 | 4,0 mm | 30 von 35 | 1,9 mm |
| Reihe 4 | 10 von 40 | 11,9 mm | 31 von 40 | 7,9 mm | 40 von 40 | 5,6 mm | 40 von 40 | 1,9 mm |
| Reihe 5 | 11 von 44 | 9,1 mm | 33 von 44 | 7,9 mm | 42 von 44 | 6,0 mm | 42 von 44 | 1,5 mm |
| Reihe 6 | 8 von 40 | 6,5 mm | 35 von 40 | 7,5 mm | 38 von 40 | 4,9 mm | 39 von 40 | 2,0 mm |
| Reihe 7 | 3 von 19 | 9,2 mm | 12 von 19 | 8,9 mm | 17 von 19 | 9,1 mm | 19 von 19 | 9,3 mm |
| **zusammen** | 46 von 200 | 9,2 mm | 147 von 200 | 7,6 mm | 186 von 200 | 5,5 mm | 190 von 200 | 2,1 mm |

**Woran scheitert das Netz auf neuen Paaren?** In 31 der 53 Fehlversuche klappen Griff und Stoß, aber die Dame steht am Ende zu ungenau oder kippt. In 20 greift das Netz schon die Dame nicht sauber. Der König fällt in 195 von 200 Episoden. Nur 7 der 53 Paare misslingen auch der berechneten Bahn.

**Beide Netze** liegen in `policies/queens_kiss_v2/`: `qk_goal/seed0` (korrigiert die Bahn) und `qk_goal_no_track/seed0` (fährt ohne Bahn).

**War das wirklich das Üben? Das ist nicht bewiesen.**

- **Der Vergleich mit „nur Demos“ ist unfair.** Dieses Netz stammt von Lernschritt 500 der 40 000, weil dort der Fehler auf zurückgehaltenen Demos am kleinsten war. Wie gut ein Netz allein fährt, sagt dieser Fehler aber kaum voraus.
- **Der Gewinn kam, als fast nur Demos im Lernstoff waren.** Danach wurde das Netz schlechter, je größer der Anteil eigener Versuche wurde:

| Versuche | 0 | 640 | 1 280 | 3 200 | 8 960 | 15 360 | 32 000 |
|---|---|---|---|---|---|---|---|
| Anteil eigener Versuche am Lernstoff | 0 % | 8 % | 21 % | 44 % | 68 % | 72 % | 74 % |
| Erfolg auf Übungspaaren (100 Episoden) | 23 % | 75 % | 83 % | 78 % | 67 % | 45 % | 54 % |

**Kontrolllauf (noch offen, 20 bis 30 Minuten):** gleicher Start, gleiches Lernen, aber `--share 0`, also nur Demos. Erreicht er auf den neuen Paaren auch etwa 74 %, hat das Üben nichts beigetragen. Bleibt er klar darunter, war es das Üben. Auf sztu-gpu:

```bash
cd /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm
export QK_INIT=qk_goal_no_track_bc QK_TEST_PAIRS="test new"
sbatch -p gpu0 --array=0 --cpus-per-task=24 --mem=64G --time=00:50:00 -J qk_g_control \
    --export=ALL,QK_RUN_NAME=qk_goal_no_track_demos_only qk_goal.sbatch practice --share 0 --rounds 20 --episodes 24 \
    --demos outputs/rl/qk_goal_no_track_demos.npz
```

**Am Arm** startet so ein Netz mit demselben Befehl wie eines mit Bahn. Die berechnete Bahn fährt dann nicht mit, sie passt nur auf: Entfernt sich der Greifer mehr als 60 mm von ihr, hält der Arm an und bleibt stehen.

## Start am Arm

```powershell
.\tools\run_qk_goal.ps1 -Pair d4c5 -DryRun      # keine Bewegung
.\tools\run_qk_goal.ps1 -Pair d4c5              # nur berechnete Bahn, der Arm bewegt sich
.\tools\run_qk_goal.ps1 -Pair d4c5 -Policy policies\queens_kiss_v2\qk_goal\seed0\policy.pt
```

- `-Pair`: erst das Feld der Dame, dann das Feld des Königs. Ein unmögliches Paar wird mit Begründung abgelehnt, bevor sich etwas bewegt.
- Nach Phase 1 bleibt der Arm über den Figuren stehen.
- d5→e5 mit König in die Kiste startet weiter über `tools\run_queens_kiss.ps1`.

**Auswertung der Aufnahmen.** `tools/qk_goal_report.py` misst für jeden Lauf das Stoßtempo und den Abstellfehler aus der Brettkamera. Mit `--policy` laufen die aufgenommenen Bilder zusätzlich durch das Netz. So ist vor der ersten Fahrt mit Netz zu sehen, ob es die Dame auf echten Bildern in die richtige Richtung schiebt.

```powershell
uv run --project plugin --with mujoco --with opencv-python-headless python tools/qk_goal_report.py outputs/runs/qk_goal_d4c5_01 --policy policies/queens_kiss_v2/qk_goal/seed0/policy.pt --sheet bild.jpg
```

Vergleichswert: In sechs Läufen vom 24.12. mit dem alten Netz auf d5→e5 stand die Dame 5 bis 15 mm neben der Feldmitte, im Median 11 mm.

**Passt der Aufbau zur Szene `real_sharp`?** Sie stammt vom 23.12.

- **Brett:** ja. Die Greiferkamera ergibt für die Läufe vom 24.12. einen Versatz von 6 bis 8 mm in y, für die Demos 3 bis 5 mm. Die Szene rechnet mit 8 ± 9 mm.
- **Brettkamera:** nur knapp. Am 24.12. war sie um 5,4° gedreht und 16 mm verschoben, in der letzten Aufnahme (191539) schon um 9,3°. Das Training deckt ±3° je Achse ab. Im Bild des Netzes verschiebt das die Brettecken um 3 bis 7 Pixel, 8 mm Brettversatz machen dort nur 0,8 Pixel aus. Das bisherige Modell stellte die Dame am 24.12. trotzdem in 7 von 7 Läufen nach Augenmaß richtig ab, und in der Simulation schadet ihm diese Kameralage nicht: 27 von 40 Episoden statt 25 von 40 mit der Trainingskamera. Die noch stärker gedrehte Lage der letzten Aufnahme ist nicht geprüft.
- Die reine Bahn benutzt keine Bilder und ist von der Kamera nicht betroffen.

## Grenzen

- **Umstoßen:** In der Simulation fällt der König leichter als in echt. Spielt man die Kommandos von sechs echten Läufen ab, fällt er immer, obwohl er am Arm in zwei davon stehen blieb. Ob der neue Stoß reicht, zeigt nur der Arm.
- **Andere Figuren:** Turm d2, weißer König g1 und Bauer g3 stehen fest. Diese Felder sind gesperrt.
- **Phase 2:** Königsmessung und Parkposition sind nur für einen König auf e5 geprüft. Für andere Felder ist bisher nur die Griffplanung von Modell 2 gerechnet.
- **Echte Bilder:** Das Netz muss vor dem Arm noch an echten Aufnahmen geprüft werden, wie bei `gate2.py`. Die Kameralage jeder Aufnahme steht dafür in `rl/qk_goal_demos.json`.

## Nächste Schritte

1. Kontrolllauf ohne eigene Versuche (Befehl oben). Erst danach entscheiden, ob weitere Seeds oder ein anderes Üben lohnen.
2. Am Arm zuerst die reine Bahn: trocken, ohne König, dann mit König. Das zeigt, ob der neue Stoß reicht.
3. Netz an den Bildern dieser Läufe prüfen (`tools/qk_goal_report.py`).
4. Netz am Arm: zwei trainierte und zwei neue Feldpaare, je fünf Läufe.
5. Königsmessung, Parkposition und Modell 2 für Könige abseits von e5 prüfen.
