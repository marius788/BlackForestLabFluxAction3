# NexArm-Schach · RL-Ideen und Erkenntnisse vom 14. und 15. Dezember 2026

**Der Demo-Tracker schafft in der korrigierten Simulation 244 von 250 Zügen.** Für die
bisherige Aufgabe bleiben damit höchstens 2,4 Prozentpunkte Verbesserung. Bei der
Genauigkeit sieht es anders aus. In einem erneuten Durchlauf mit 50 dieser Szenarien
gelangen 47 Züge, aber nur 14 endeten höchstens 5 mm von der Feldmitte entfernt.

**Empfehlung für den nächsten Versuch** · Zuerst die Platzierung genauer messen
(Option D). Dann prüfen, ob vier zusätzliche Positionswerte dem Actor helfen.
Damit lässt sich der mögliche Nutzen einer Kamera untersuchen, bevor wir Bilder
rendern oder ein Bildnetz trainieren. Das Team hat noch keine Variante festgelegt.

[Einrichtung und Befehle](README.md) · [Physik und Kamerakalibrierung](../simulation_data/V2.md) ·
[Erfolgsprüfungen](move_checker.py) · [Auswertung](evaluate.py)

## 1. Was die Modelle tatsächlich gelernt haben

Der [Tracker](base_policy.py) wählt aus 64 geprüften Demo-Bahnen diejenige zum
angeforderten Zug, deren Startpose der aktuellen Armpose am nächsten liegt. Er kennt
bislang d2–d4, e2–e4 und f2–f4. Die Bahn liefert schon den größten Teil der Bewegung.

Der [Residual-Actor](agents.py) hat zwei versteckte Schichten mit je 256 Neuronen.
Er sieht 23 Werte und gibt bei 10 Hz sechs Korrekturen aus. Seine Eingaben sind
gemessene Gelenke, Sollwerte, nominelle Start- und Zielkoordinaten, Zeit und die
Basisaktion. Nur die beiden Q-Netze bekommen beim Lernen zwölf weitere Simulationswerte,
darunter die tatsächliche Bauernposition und Kontakte.

Das erklärt eine Grenze des aktuellen Ansatzes. Verschiebt man nur den Bauern,
bleibt die erste Beobachtung des Actors gleich. Vor dem Kontakt fehlt die Richtung
für eine gezielte Korrektur. Nach dem Kontakt können Abweichungen zwischen gemessenen
und befohlenen Gelenkwinkeln indirekte Hinweise liefern.

Das kleine BC-Netz allein schaffte im früheren Kurztest mit Seed 0 jeweils 0/20 Züge
mit und ohne Randomisierung. Es konnte greifen und anheben, verlor aber teils schon
nach drei Schritten mehr als 5° gegenüber der Demo. Im separaten Rauschtest bestanden
bei 0,1 Schrittweiten Rauschen noch 4/6 Replays, bei 0,2 nur 0/6. Das sind kleine
Diagnosetests. Im Modus `residual` lernt ein neuer Actor auf dem Tracker. Nur `--mode bc`
initialisiert SAC mit den Gewichten des BC-Netzes. FLUX wurde hier nicht feinjustiert.

## 2. Welche Zahlen belastbar sind

### Vergleich nach dem Physik-Fix vom 14.12.

Die alten SAC-Gewichte stammen aus jeweils 50.000 Trainingsschritten mit fehlerhafter
Physik. Wir haben sie nach der Korrektur der Modellkonstanten erneut ausgewertet.
Die spätere Begrenzung der gesamten Sollbahn und der neue Reward waren bei diesem
Vergleich noch nicht aktiv. Für jede Zeile wurden dieselben 5 Auswertungs-Seeds mit
je 50 Episoden verwendet. Die letzten beiden Spalten zählen gepaarte Szenarien.

| Verfahren | Erfolge | Quote | Nur SAC erfolgreich | Nur Basis erfolgreich |
|---|---:|---:|---:|---:|
| Basis mit exakt null Korrektur | 244/250 | 97,6 % | — | — |
| Basis + altes SAC, Trainings-Seed 0 | 237/250 | 94,8 % | 6 | 13 |
| Basis + altes SAC, Trainings-Seed 1 | 200/250 | 80,0 % | 5 | 49 |
| Basis + altes SAC, Trainings-Seed 2 | 202/250 | 80,8 % | 5 | 47 |

Die Basis scheiterte fünfmal an unerwünschtem Kontakt und einmal an Brettdurchdringung.
Besonders auffällig ist **Demo 78 bei f2–f4**. Von denselben 25 Fällen löste die Basis
25, die alten SAC-Modelle lösten 24, 4 und 1. Bei einem neuen Training diese Fälle
gezielt auf Kontaktzeitpunkt, Greiferteil und Nachbarfigur prüfen.

Die frühere Basisquote von 72,8 % enthält numerische Fehler. Auch die alten
Lernkurven eignen sich nicht als Beleg für einen Trainingserfolg. Der neue
Trainingspfad lief bisher im Funktionstest über 690 Schritte. Ein vollständiges
Training mit den Korrekturen und ein vergleichbarer Hardwaretest stehen aus.

### Größerer Bauernversatz

Je Abstand 50 Versuche mit einem Auswertungs-Seed. Der Radius ist fest, die Richtung
zufällig. Die übrige Randomisierung bleibt aktiv. Auch 0 mm bedeutet hier, dass das
Brett, die Startpose und weitere Bedingungen weiterhin variieren können.

| Verfahren | 0 mm | 2 mm | 4 mm | 6 mm | 8 mm |
|---|---:|---:|---:|---:|---:|
| Basis | 96 % | 98 % | 100 % | 100 % | 88 % |
| Basis + altes SAC, Trainings-Seed 0 | 96 % | 98 % | 96 % | 88 % | 84 % |

Ein Versuch entspricht zwei Prozentpunkten. Bei 8 mm liegen die Verfahren nur zwei
Erfolge auseinander. Für einen stabilen Trend brauchen wir weitere Seeds. Bis 6 mm
bleibt die Basis stark. Möglicherweise zentrieren die Backen den Bauern beim Schließen.
Das ließe sich mit dem seitlichen Abstand vor und nach dem Griff überprüfen. Schon die
bisherige Erfolgsprüfung lässt Spielraum, weil sie die gesamte Zielfeldfläche akzeptiert.

In einem weiteren Kontrollversuch ab Home-Pose waren Brettlage, Reibung und Masse
fest, Messrauschen und Verzögerung ausgeschaltet. Je Zug wurden die Feldmitte und die
vier Kombinationen aus ±3 mm je Achse geprüft. Beide Verfahren bestanden 15/15.
Der mittlere Abstand zur Feldmitte betrug 6,21 mm für die Basis und 6,86 mm für
das alte SAC mit Seed 0. Bei f2–f4 waren es 6,29 bzw. 9,41 mm.

### Neue Messung vom 15.12. mit dem aktuellen Code

Wir haben die ersten zehn Episoden jedes der fünf Auswertungs-Seeds mit `base`
wiederholt. Zug, Demo-ID, protokollierte Störungen und Erfolg stimmen in allen 50
Fällen mit dem entsprechenden Teil der 250er-Messung überein. Die 50 sind eine
**Teilmenge**. Der Unterschied zwischen 94,0 % und 97,6 % ergibt sich aus der Auswahl.

| Zug | Alle zehn Prüfungen bestanden | Zusätzlich ≤ 3 mm | Zusätzlich ≤ 5 mm | Zusätzlich ≤ 8 mm |
|---|---:|---:|---:|---:|
| d2–d4 | 13/15 | 1/15 | 5/15 | 9/15 |
| e2–e4 | 17/18 | 4/18 | 6/18 | 11/18 |
| f2–f4 | 17/17 | 0/17 | 3/17 | 11/17 |
| **Gesamt** | **47/50** | **5/50** | **14/50** | **31/50** |

Die Zusatzspalten verwenden den horizontalen Abstand zur Feldmitte am Ende
(`target_error_mm`). Der Nenner enthält auch Fehlversuche. Unter den 47 gültigen
Zügen lag der Median bei **6,51 mm**, das 90. Perzentil bei **9,83 mm**.
Die Schwellen sind explorativ. Für eine spätere Bewertung die Hauptschwelle vorab
festlegen und mit neuen Szenarien testen.

Alle drei Fehlversuche betrafen die rechte Greiferbacke. Die IDs sind nullbasiert.

| Auswertungs-Seed | Episode | Zug | Demo | Erster Kontakt im Steuerframe | Berührter Bauer |
|---:|---:|---|---:|---:|---|
| 0 | 9 | d2–d4 | 59 | 137 | c2 |
| 1 | 0 | e2–e4 | 30 | 170 | d2 |
| 4 | 8 | d2–d4 | 59 | 139 | c2 |

## 3. Warum die Physik und das Training korrigiert wurden

| Befund | Änderung und Kontrolle |
|---|---|
| Nach der Randomisierung von Masse und Trägheit verwendete MuJoCo veraltete Modellkonstanten. Bei den drei alten SAC-Läufen endeten 144 der 234 Fehlversuche mit instabiler Physik. | [Die Umgebung](pawn_env.py) ruft nach der Änderung `mj_setConst` auf und setzt danach die Szene zurück. Alle fünf gezielt wiederholten Abbruchfälle liefen 230 Schritte durch. Vier gelangen, einer scheiterte regulär am Anheben. |
| Im alten Demo-Puffer lag der Bauer in 430 von 19.780 Zuständen aus 14 Episoden auf mindestens einer Achse über einen Meter vom Ziel entfernt. Die Zahlen waren endlich. | [Replay](replay.py) übernimmt vollständige Episoden. Bei Solver-Fehlern wird die Episode verworfen. Echte Fehlgriffe bleiben im Puffer. Datenversion 2 enthält im ersten randomisierten Lauf 60 Erfolge und 4 Fehlversuche, also 14.720 Übergänge ohne Physikabbruch. |
| Einzeln begrenzte Korrekturen konnten sich aufsummieren. Bei einem Test mit konstantem Residual auf Demo 67 erreichte der Schulterhub 9,67° Abstand bei 5,41° gewünschter Grenze. | [Tracker](base_policy.py) und [Laufzeit](runtime.py) verwenden dieselbe separate Referenzbahn. Pro Gelenk bleibt der Sollwert innerhalb einer halben maximalen Schrittweite der Referenz. Die tatsächliche Gelenkposition kann nachlaufen. |
| Wiederholte Erfolgsboni belohnten auch einen später verlorenen Zug. | Die Umgebung belohnt Fortschritt als Differenz, vergibt den Erfolgsbonus einmal und zieht ihn bei gescheitertem Endzustand wieder ab. Kontakte und bleibende Schäden kosten Punkte. Alte und neue Returns sind nicht direkt vergleichbar. |
| Kurztests wechselten Szenarien, Grafiken nannten teils pauschal 50 Episoden. | [Training](train_sac.py) nutzt feste Validierungsszenarien. [Diagramme](plot_results.py) prüfen Seeds und tatsächliche Episodenzahlen. Für `--no-dr` wird ein eigener Demo-Puffer gebraucht. |

Auch die Geometrie zählt. Nach Anpassung von Bauernkopf, Brett und Greifergehäuse
bestanden beim Nachfahren gemessener Posen 66/71 Trainingsfolgen, zuvor 44/71.
Von diesen 66 bestanden 64 die weitere Prüfung für die RL-Bahnen. Die 19 reservierten
FLUX-Folgen blieben außen vor. Das nicht magnetische Detailmodell ergab separat
56/71. Masse und Reibung sind teilweise Annahmen. Die Motorkalibrierung prüft
die Anfahrt, die reale Griffkraft bleibt offen. Beim neuen Licht sank der Anteil
fast weißer Pixel von 5,25 % auf unter 0,01 %. Die Genauigkeit einer visuellen
Bauernortung muss separat in Millimetern gemessen werden.

### Was beim Training und in der Client-Schleife auffiel

- Im frühen Kurztest fiel die Erfolgsquote ohne Vorlauf des Critics innerhalb
  von 600 Schritten von 60 % auf 13 % und erholte sich später. Der Standard nutzt
  3.000 Updates auf Demos und 5.000 Online-Updates, bevor der Actor mitlernt.
  Ob das langfristig hilft, muss ein Vergleich mit `--actor-delay 0` zeigen.
- Das einmalige Entpacken der Demo-Arrays verkürzte das Laden von etwa 15 Minuten
  auf etwa 3 Sekunden. [Der Regressionstest](../tests/test_rl_demo_cache.py)
  vergleicht die erzeugten Puffer mit dem Kurscode.
- In der [Generalprobe](check_deployment.py) ersetzte der Zwilling den echten Arm.
  Der alte Start-Checkpoint bestand ab Home-Pose 3/3 Versuche bei e2–e4 ohne
  Randomisierung und 1/3 bei d2–d4 mit Randomisierung. Einmal blieb die Schulter
  18° hinter dem Befehl und der Client brach ab. Zug und Bedingungen wechselten
  gemeinsam. Diese kleinen Reihen erlauben keinen isolierten Vergleich.

## 4. Welche RL-Idee als Nächstes testen?

| Option | Erster Versuch | Entscheidende Frage |
|---|---|---|
| **A · Neue Felder** | Eine nahe Demo über inverse Kinematik auf c2–c4, g2–g4 oder e2–e3 übertragen. Erreichbarkeit und Kollisionen zuerst mit der Basis messen. Ganze Züge für den Test zurückhalten. | Generalisiert die Korrektur auf ungesehene Züge? Tracker, Startposen und Laufzeit unterstützen diese Züge bisher noch nicht. |
| **B · FLUX als Basis** | FLUX einfrieren, Bild- und Aktionszeit synchronisieren und dieselben Szenen mit und ohne Korrektur vergleichen. Zuerst Laufzeit und Ausfälle messen. | Hilft RL einer bildbasierten BC-Policy? Rendern war teuer. Eine Generalprobe mit Bildern dauerte rund 13 Minuten gegenüber 26 Sekunden ohne Bilder. |
| **C · Zug zurücknehmen** | Für d4–d2 eine Rückbahn mit passenden Greif- und Öffnungsphasen bauen und die Basis prüfen. | Scheitert die Rückbahn oft genug, um einen Lerneffekt messen zu können? Dazu gibt es noch keine Messung. |
| **D · Präzise absetzen** | Die drei bekannten Züge behalten. Alle zehn Prüfungen beibehalten und zusätzlich den Abstand zur Feldmitte bewerten. | Lässt sich der Anteil gültiger Züge innerhalb von 5 mm erhöhen, ohne mehr Nachbarfiguren zu berühren? |

### Versuchsvorschlag für D und die Kamera

1. **Referenz messen.** `base` mit echten Nullkorrekturen verwenden. Der Checkpoint
   bei Schritt 0 kann kleine zufällige Korrekturen enthalten. `replay` startet aus
   der Startpose der gezogenen Demo und hat damit andere Ausgangsbedingungen.
2. **Einfache Korrektur als Vergleich.** Auf Trainingsszenen pro Zug die mittlere
   Abweichung in x und y bestimmen. Einen festen Ausgleich beim Absetzen mit der
   Basis und mit SAC vergleichen. Dafür zusätzlich die vorzeichenbehafteten
   Endfehler protokollieren. Der aktuelle Betrag allein liefert keine Richtung.
3. **Präzision lernen.** Die bestehenden zehn Prüfungen beibehalten. Einen
   entfernungsabhängigen Zusatzbonus erst bei stabil losgelassenem, gültigem Zug
   am Episodenende testen. Nur die Messung oben ist umgesetzt. Dieser Bonus ist
   ein Vorschlag für ein neues Experiment.
4. **Informationswert testen.** Dem Actor in der Simulation vier normierte Werte
   geben, den tatsächlichen XY-Fehler des Bauern und den XY-Fehler des Ziels relativ
   zum Arm. Diese Startmessung einmal je Episode einfrieren. Gegen denselben Actor
   ohne Zusatzwerte testen. So lässt sich der Nutzen perfekter Ortung abschätzen.
5. **Kamera nur bei messbarem Gewinn integrieren.** Erst Rauschen, Verzögerung und
   Ausfälle simulieren. Danach die vier Werte aus der Übersichtskamera schätzen.
   Bei Problemen nach dem Griff zusätzlich Greiferzustand und Handkamera untersuchen.
6. **Fair vergleichen.** Drei Trainings-Seeds, identische Starts pro Verfahren und
   getrennte Validierungs- und Testszenarien verwenden. Pro Zug Erfolge innerhalb
   der Schwelle, reguläre Erfolge, Median und 90. Perzentil des Zielfehlers,
   Kontakte, Physikabbrüche sowie gewonnene und verlorene Fälle berichten.
   Home-Pose separat auswerten. Eine Simulationsquote lässt keine Aussage über
   die Quote am echten Arm zu.

Für die Kursabgabe noch klären, wie Regel 2.1(2) zum Greifen und Umsetzen auf die
gewählte Schachaufgabe angewendet wird und ob ein Residual auf dem Demo-Tracker
das geforderte BC-Feintuning erfüllt.

## 5. So lässt sich die neue Messung wiederholen

PowerShell im Ordner `nexarm-f3a` öffnen. Die Dateien [demo_tracks.npz](demo_tracks.npz)
und [pawn_task.json](pawn_task.json) liegen im Repo. Plugin und MuJoCo-Arm sind
separate Repositories. Auf einem frischen Rechner mit Git LFS und uv einmalig
die [Projektumgebung](../README.md) und das [Armmodell](../sim-test.cmd) einrichten.
Die folgenden Versionen entsprechen dem lokalen Versuchsaufbau.

```powershell
git clone https://github.com/mariorch22/lerobot-nexarm.git plugin
git -C plugin switch --detach a9ade6efb459774ee91b5ff8fa793982aeb9adb3
.\setup.ps1
git clone https://github.com/khanhthanhdev/lerobot-nexarm.git third_party/khanhthanhdev-lerobot-nexarm
git -C third_party/khanhthanhdev-lerobot-nexarm switch --detach 6414af321978a3194cd1aa7c23e7d0bb5102de06
git -C third_party/khanhthanhdev-lerobot-nexarm lfs pull --include "sim/assets/**"
```

Die Basisprüfung läuft lokal in MuJoCo. Es wird kein Roboter angesteuert.

```powershell
uv run --project plugin --with mujoco python rl/evaluate.py --policy base --seeds 0 1 2 3 4 --episodes 10 --workers 5 --out outputs/rl/baseline_20261215

$rows = Import-Csv outputs/rl/baseline_20261215/base_dr.csv
$ok = @($rows | Where-Object { $_.success -eq '1' })
foreach ($mm in 3, 5, 8) {
    $hits = @($ok | Where-Object { $_.target_error_mm -and [double]$_.target_error_mm -le $mm })
    "$mm mm  $($hits.Count)/$($rows.Count)"
}
```

Die alten Vergleichszahlen stammen aus den lokalen `outputs/rl/evaluation3.log`,
`evaluation4.log` und den zugehörigen CSVs. Die Kontrollversuche stehen im lokalen
`ML-Review-2026-12-14.md`. Logs, Puffer, Gewichte und Rohaufnahmen liegen außerhalb
von Git. Für neues SAC-Training `LAB12_DIR` auf den Ordner mit `lab12_util.py`
setzen und den Puffer mit [collect_demos.py](collect_demos.py) neu erzeugen.
Nur zum erneuten Ableiten der Bahnen aus den Aufnahmen wird zusätzlich der
V2-Datensatz über `NEXARM_V2_SOURCE` benötigt.
