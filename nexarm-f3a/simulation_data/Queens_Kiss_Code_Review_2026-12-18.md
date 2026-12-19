# Queens Kiss – Code-Review der geteilten RL-Pipeline

Stand 18.12.2026 · Ausgangspunkt [Pipeline und Modell 2](Queens_Kiss_Pipeline_und_Modell2.md) · Git-Basis `af2be6e` einschließlich lokaler Änderungen. Alle Messungen im Review stammen aus Dateien, Offline-Auswertungen oder MuJoCo. Keine Bewegung am Roboter.

**Entscheidung.** Die Trennung an der ruhenden Figur ist sinnvoll. Sie erlaubt, die Lage des Königs unabhängig von der Greifbewegung zu prüfen. Der aktuelle Code kann Modell 2 in der Simulation trainieren. Er kann am Arm noch keine Kette aus Modell 1, bestätigter Kameramessung und Modell 2 ausführen. Vor einem großen Trainingslauf würde ich die Übergabe prüfen, den Schutz vor Fehlgriffen einbauen und die Bewegungsgrenzen vereinheitlichen. Der dringendste Befund ist reproduzierbar. In allen zwölf geprüften Basisläufen hätte der unveränderte Client die Greifbewegung gestoppt.

| Entscheidender Test | Ergebnis | Konsequenz |
|---|---|---|
| [Übergabe nach dem Physikumbau](#7-verifikation-und-nächste-schritte) | Mit Magnet bestehen 61 von 75 Bahnen. Die lokale Liste enthält noch 68. | Vor dem Training neu prüfen und Liste mit der Physikversion speichern. |
| [Kamerafenster der Originalserie](#3-was-die-kameradaten-tatsächlich-zeigen) | In einer von 91 Episoden gibt die aktuelle Konturregel mindestens ein Fenster frei. | Freie Sichtpose und gültige Referenz vorsehen. Die Quote beschreibt dieses Offline-Verfahren. |
| [Befehle der zweiten Phase](#22-die-aktuelle-basis-würde-am-client-scheitern) | Auch bei exakter Pose beanstandet der Client die Greiferbewegung. | Schutzgrenzen im Training abbilden und Abbruch wirksam machen. |
| [Geplanter Nachtlauf](#die-h1h5-sinnvoll-auswerten) | Das neue Standardraster lässt die Stufe 15 mm/15° aus. | Vorab festgelegte Fehlerstufen für Basis und alle Policies ergänzen. |

## 1. Welche Teile zusammenarbeiten

| Teil | Befund | Bewertung |
|---|---|---|
| Echte Daten → V3 | [Replay](../rl/check_qk_replays.py), [Aufgabe](../rl/qk_task.json) und Bahnen stimmen mit 93 ausgewählten Episoden und 75 erfolgreichen ersten Phasen überein. Der gespeicherte Replay enthält 92 stabile Verläufe ohne Kistentreffer und einen Physikfehler in Episode 89. | Gute Grundlage für den festen Zug d5 → e5. |
| V2-Training | [Experte](../rl/qk_expert.py) und [Demos](../rl/qk_collect_demos.py) trennen ausgeführte und saubere Aktionen. [Vision-BC](../rl/qk_vision_models.py#L233) trennt die Validierung nach erfolgreichen Episoden. [Vision-SAC](../rl/qk_train.py#L107) lädt BC desselben Seeds. | Sinnvoll. Die V2-Residual-Variante startet separat. Sie nutzt in Phase 2 weiterhin Schritte und Band der aufgezeichneten Referenz, siehe [Controller](../rl/qk_residual_env.py#L64). Abschnitt 5 des Dokuments verallgemeinert an dieser Stelle zu stark. |
| V2-Laufzeit | [Server](../cloud/server.py#L210) und [Runner](../rl/qk_runtime.py#L38) laden eine Pixel-Policy und lassen sie bis Schritt 334 laufen. | Der vorhandene Modus bleibt durchgängig bei V2. Ein Modell-2-Checkpoint mit `obs_dim` passt nicht zum [Vision-Loader](../rl/qk_vision_models.py#L127) mit `img_shape` und `prop_dim`. |
| OpenCV | [Aufnahme](../tools/capture_qk_scene.py), [Konturen](../tools/qk_scene_probe.py), [Wiedergabe](../tools/replay_qk_vision.py) und [Offline-Messung](../tools/qk_king_measure.py) existieren. Letztere rechnet Pixel über ein Fischaugenmodell auf eine Ebene in Metern um. | Wichtige Vorarbeit. Der Live-Client übergibt keine geprüfte Pose an einen zweiten Runner. |
| Modell 2 | [Phase2Env](../rl/qk_phase2_env.py#L223) erzeugt die Übergabe durch Bahn-Replay mit Rauschen und bis zu fünf Versuchen. Die Basis plant einmal auf einer verrauschten Simulationspose. [SAC](../rl/qk_phase2_train.py#L109) lernt sechs Korrekturen. | Brauchbarer isolierter Versuch. Weder die gelernte erste Policy noch die Bildverarbeitung laufen in diesem Versuch. |
| Enderfolg | [Checker](../rl/qk_env.py#L323) wertet sieben physikalische Bedingungen aus. | Die Reihenfolge „mit der Dame umstoßen, liegend finden, greifen, ablegen“ wird nur teilweise erfasst. Eine automatische Auswertung derselben Ereignisse am Arm fehlt. |

## 2. Was vor einem Armversuch behoben werden muss

### 2.1 Modell 1 muss die Kontrolle tatsächlich abgeben

Der [Residual-Controller](../rl/qk_residual_env.py#L58) wechselt an `split` nur das Referenzband. BC und SAC haben keinen externen Phasenschalter. Die [Bahnlogik](../rl/qk_expert.py#L41) bestimmt eine Öffnung anhand des **Befehls**. Der Median der 68 gespeicherten Bahnen liegt bei Schritt 101, die Übergabe bei 106. Die 98 in der Aufgabendatei sind eine Statistik über einen anderen Satz und ohne den Halteaufschlag.

Im letzten protokollierten Ablauf von `qk_real_residual_02` liegt der Greiferbefehl bei Plan 92 schon bei 35,1, der gemessene Wert noch bei 71,3. Erst bei Plan 94 liegt der Messwert unter 40. Der Befehl allein ist als Übergabesignal zu früh.

**Vorschlag für die Steuerung**

1. Modell 1 erhält die Kontrolle bis zur erwarteten Öffnung nach dem Damengriff. Beim Übergang alte Pläne verwerfen, den letzten tatsächlich gesendeten Befehl übernehmen und weitere Schritte von Modell 1 sperren.
2. Öffnung und Ablage der Dame bestätigen. Eine definierte, auch im Training verwendete Sichtpose anfahren. Erst danach das Zeitfenster für frische Bilder starten.
3. Genau einen **liegenden** König mit stabiler Position und Achse, bekannter Auflagefläche und gültiger Kalibrierung akzeptieren. Griffpunkt in Metern und Achse im selben Bezugssystem wie die IK übergeben. Bei Mehrdeutigkeit begrenzt neu beobachten, sonst stoppen.
4. Greifweg und Orientierung prüfen, vor dem Schließen Sichtkontrolle und nach kurzem Anheben Griffbestätigung vorsehen. Erst bei bestätigtem Griff weitertransportieren. Die Abbruchentscheidung muss die Policy überstimmen können.
5. Freigabe in der Kiste und Ruhephase objektiv prüfen. Pro Versuch eine ID, Zeitstempel, Modellversion, Ablehnungsgrund und Endergebnis speichern.

### 2.2 Die aktuelle Basis würde am Client scheitern

**Tatsächliche Stopps in den vorhandenen Logs.** [Die Ableitung](../rl/check_qk_replays.py#L97) schreibt auf drei Nachkommastellen gerundete Quantile nach [joint_limits_qk.json](../config/joint_limits_qk.json), aber auf zwei Nachkommastellen gerundete Befehlsgrenzen nach [qk_task.json](../rl/qk_task.json). Der [Client](../cloud/client.py#L114) vergleicht exakt. In [qk_real_residual_02](../outputs/runs/qk_real_residual_02/plans.jsonl) enden **acht** Ausführungen bei Plan 107–115 mit dem gleichen Konflikt.

| Grenze | Policy in ° | Client mit 5° Zuschlag | Abweichung nach außen |
|---|---:|---:|---:|
| Schulterhub unten | −62,320 | −62,319 | 0,001° |
| Ellbogen oben | 75,860 | 75,857 | 0,003° |
| Handgelenkrotation unten | −78,540 | −78,536 | 0,004° |
| Handgelenkrotation oben | 91,950 | 91,945 | 0,005° |

Nur die erste Zeile ist in diesen Logs als Stopp belegt. Daneben enthalten `qk_real_residual_01` und `_21` zusammen sieben Stopps am Ellbogen bei Plan 30/31 durch die Sprungprüfung. Das ist ein eigener Fehlerpfad. Die Ordner enthalten wiederverwendete Plannummern. Die Anzahl der Stopps ist keine Erfolgsquote.

**Separater Test von Modell 2.** Ich habe die drei interpolierten Befehle jedes Basisschritts gegen [check_plan](../cloud/client.py#L136) mit den Standardgrenzen und dem aktuellen simulierten Gelenkstand geprüft. In **12/12** Fällen wurde erstmals bei `close` der Sprung des Greifers beanstandet, etwa von 14,8 auf 57,3 bei erlaubten 30 Prozentpunkten. Die Prüfung beobachtete die Simulation, damit deren Endergebnis weiter messbar blieb. Das ist keine Messung am realen Greifer. Die gespeicherte Konfiguration von `_02` hatte zudem bereits andere Sprunggrenzen als die Standardwerte.

**Korrektur.** Beide Grenzen aus einer gemeinsamen Darstellung erzeugen. Für bestehende Modelle die bisherige Normierung beibehalten und Sollwerte auf die Schnittmenge mit den Clientgrenzen begrenzen. Den Greifer unter Berücksichtigung des gemessenen Rückstands stufenweise schließen. Die gleiche Begrenzung in Simulation, Demonstrationen und Ausführung verwenden. Die Schutzgrenzen beibehalten. Jeden der zehn Armgrenzwerte und komplette Folgen aus drei Befehlen testen.

**Takt und Bilder.** [Client.observe](../cloud/client.py#L283) verwendet [256 × 256 JPEG](../cloud/client.py#L48), danach verkleinert der Server auf 84 × 84. Für OpenCV das Original 640 × 480 vor der Kompression mit Aufnahmezeit und Bildnummer abgreifen. Die [Client-Schleife](../cloud/client.py#L450) addiert Vorhersage, frische Messung und Aufzeichnung zum Befehlszyklus. Aus den Planzeitstempeln der acht Läufe ergeben sich 6,91–7,04 Hz. Bei gleichbleibendem Takt würden 334 Schritte etwa 47–48 s dauern. Das Protokoll sieht 45 s vor. Eine längere Laufzeit allein korrigiert die veränderte Dynamik nicht. Das Zeitprofil gehört in den Zwilling.

### 2.3 Ein Fehlgriff löst weiterhin den Schwung aus

In [qk_expert.py](../rl/qk_expert.py#L214) werden Schließen, Heben, Ausholen und Öffnen vorab geplant. [Die Fortschaltung](../rl/qk_expert.py#L268) behandelt ein erschöpftes Zeitbudget wie das Erreichen des Wegpunkts. Sie prüft teils die Sollstellung. Die IK kann die Ausrichtung zugunsten des Positionsfehlers aufgeben. Für das Anheben wird der IK-Fehler ignoriert. Bei überschrittener Wartezeit startet die Planung auch bei Bewegung. Die Handkamera und ein bestätigter Griff sind keine Vorbedingungen.

Zwei reproduzierte Fälle aus [den Kontrollläufen](../outputs/qk_review_20261218/basis.json) zeigen die Folgen.

- Bei 15 mm und 15° Standardabweichung erreichten zwei von sechs Szenarien `swing` ohne Kontakt an beiden Backen. Der König lag noch auf dem Brett. Ein absichtlich um 45 mm versetzter Griff erzeugte denselben Ablauf.
- Bei einer absichtlich unerreichbaren Messung meldete die Basis `king_out_of_reach`. Ein anschließender zulässiger Testvektor aus sechs Einsen veränderte den Sollwert trotzdem um bis zu **7,49°** am Arm und **42,979** am Greifer. [Phase2Env.step](../rl/qk_phase2_env.py#L260) addiert die Korrektur auch bei `abort` und `hold`. Das ist ein Grenztest, keine beobachtete Ausgabe einer trainierten Policy.

Ein Abbruch muss weitere Policy-Befehle sperren. Zeitüberschreitung, unerreichbare Orientierung und leerer Griff brauchen eigene Übergänge. Auch `hold` nach Abschluss sollte keine aktive Exploration mehr zulassen.

## 3. Was die Kameradaten tatsächlich zeigen

### Aktueller Aufbau und großer Datensatz vom 16.12.

Nach eurer Angabe ist die Kamera wieder wie beim großen Hugging-Face-Datensatz kalibriert. Dafür ist die ursprüngliche V3-Pose die richtige Ausgangsbasis. [Die Kalibrierdatei](../sim_v3/measurements.toml) verweist auf Episode 0 der ersten Originalserie vom 16.12. [Das Vergleichsbild](../outputs/rl/qk_v3_camera_check.png) zeigt reale und gerenderte Ansichten. Die lokale Kopie von `nexarm_queenskiss_v1` enthält 95 Episoden, 54.573 Frames bei 30 Hz und sieben Szenenvideos mit 640 × 480 Pixeln. Die heutige Kamerastellung habe ich nicht live vermessen. **Keinen Offset der späteren Aufnahmen in die V3-Konfiguration übernehmen.**

[Das Werkzeug für einzelne Königsgriffe](../tools/qk_king_measure.py#L82) liest im geprüften Stand nur die erste Parquet-Datei, die erste Datei mit Episodenmetadaten und das erste MP4. Es erwartet den liegenden König am Anfang. Beim großen Datensatz steht der König am Anfang und der erste Griff gehört zur Dame. Der ältere Auswertestand wählte den ersten Schließbefehl über 50. Die [neuere Griffauswahl](../tools/qk_king_measure.py#L286) sucht eine schnelle Freigabe und fällt auf den letzten Griff zurück. Sie löst weder die Zuordnung mehrerer Videos noch die Wahl des Bildfensters nach dem Umstoßen. Auch die automatische Auswahl des jüngsten Leerbilds kann eine andere Sitzung erwischen. Für den großen Datensatz müssen Video- und Chunk-Index, Zeitstempel, zweiter Griff und Kalibrierung pro Sitzung explizit zugeordnet werden.

**Zusatztest auf der Originalserie.** [Skript](../outputs/qk_review_20261218/reference.py) und [Ergebnis je Episode](../outputs/qk_review_20261218/reference.json). Für alle 93 ausgewählten Episoden habe ich die Datei und den Startzeitpunkt aus den Metadaten verwendet. Ein Schließbefehl ab 45, frühestens 15 Frames später eine Öffnung unter 40 und anschließend ein Schließbefehl über 50 begrenzen das Suchfenster. Bei Episode 45 und 59 fehlt das zweite Schließen nach dieser Regel. Der Median der übrigen Fenster beträgt 2,4 s. Die Prüfung nutzt jedes dritte Bild (10 Hz), die unveränderte V3-Projektion, die Brettmaske und die Schwellen der [Konturprobe](../tools/qk_scene_probe.py#L68) und der Wiedergabe.

| Kriterium innerhalb des Fensters | Episoden mit mindestens einem Treffer | Bilder |
|---|---:|---:|
| Auswertbares Zeitfenster | 91 | 2.697 |
| Genau eine Kontur | 54 | 269 |
| Dazu Schaftschätzung ohne Randkontakt | 14 | 44 |
| Dazu stabiles Zeitfenster | 1 | 1 |

Nur Episode 93 erreicht die letzte Stufe bei Frame 132. Zwischen der projizierten Position und dem Greifermittelpunkt bei Frame 183 liegen 25,8 mm, davon 23,8 mm quer zur geschätzten Achse. Der zeitliche Abstand beträgt 1,7 s. Ein einzelner Fall trägt keine Schätzung der Fehlervarianz. Die [Detailprüfung der ersten fünf Episoden](../outputs/qk_review_20261218/examples.json) zeigt, wo die meisten Kandidaten verloren gehen. In 131 von 136 Bildern lagen mehrere Konturen vor. Von den übrigen fünf fielen drei wegen Randkontakts durch. Die beiden verbleibenden Bilder reichten für die Stabilitätsprüfung nicht.

**Aussagegrenze.** Das letzte Bild derselben Episode dient rückblickend als Referenz ohne Ziel. Es kann noch eine Figur oder einen anders positionierten Arm enthalten und wäre beim Griff gar nicht verfügbar. Die Teleoperation enthält keine vorgeschriebene freie Sichtpose. Die Filter prüfen Stabilität, die Identität des Königs ist nicht annotiert. **1/91 misst daher, wie oft diese konkreten Regeln in diesen Aufnahmen eine Freigabe ergeben hätten.** Daraus folgt weder die Genauigkeit einer künftigen Live-Erkennung noch ein Kalibrierfehler der heute montierten Kamera.

### Separate Aufnahme mit versetzter Kamera vom 17.12.

Die 20 in Abschnitt 10 noch als ausstehend genannten Episoden liegen inzwischen vor. Für den 17.12. gibt es auch eine zweite Serie von zehn Episoden. Ich habe zwei Stände der lokalen Auswertung von `nexarm_king_toss_20261217_173148` verglichen. Beide beziehen sich ausschließlich auf diese Aufnahme.

| Auswertung | Episoden mit Vergleich | Median Abstand zum FK-Griff | Median quer zur Schätzung | Median Winkeldifferenz |
|---|---:|---:|---:|---:|
| [Unveränderte V3-Projektion auf die andere Aufnahme](../outputs/qk_review_20261218/vision.json) | 16/20 | 45,9 mm | 21,1 mm | 26,9° |
| [Fit mit Leerbild vom 17.12.](../outputs/qk_review_20261218/vision_fit.json) | 19/20 | 10,9 mm | 4,4 mm | 20,9° |
| Davon nur eine Kontur ohne Randkontakt | 7/20 | 10,9 mm | 8,3 mm | 17,8° |

Auf den 16 in beiden Auswertungen enthaltenen Episoden sinkt der Median von 45,9 auf rund 11,7 mm. Die Projektion verändert dabei auch die Suchmaske. In Episode 17 war zunächst der Arm markiert, nach dem Fit der König. Drei Konturen und Randkontakt bleiben. Das Beispiel zeigt, warum die größte Kontur allein ungeeignet ist. Die 29,1 mm zwischen zwei geschätzten Kamerapositionen sind kein Maß für die tatsächliche mechanische Verschiebung. Das erzielte Residuum von 0,7 px stammt von den Punkten, mit denen die Kamera eingepasst wurde.

Die [zusätzliche Zehnerserie](../outputs/qk_vision/king_measure_nexarm_king_toss_20261217_172251/summary.json) mit neuer Griffauswahl liefert neun berechenbare Fälle. Der Median beträgt 9,4 mm Abstand, 3,2 mm quer und 35,5° Winkeldifferenz. Die Zahlen der beiden Serien bleiben getrennt, da sich Auswahl und Aufnahme unterscheiden. Keine der Serien liefert eine direkte Schätzung des Fehlers nach dem Zurückstellen der Kamera.

**Messgrenzen.** [Die Auswertung](../tools/qk_king_measure.py#L275) nutzt das letzte Bild als Referenz, sortiert Konturen nach Rechteckfläche und vergleicht mit Vorwärtskinematik (FK) zum ausgewählten Schließbefehl. Hier gehen Bildfehler, Greifstrategie, Kinematik, Verzögerung und mögliche Objektbewegung gemeinsam ein. Die Greiferrichtung ist nur ein Näherungswert für die wahre Schaftachse. Ein hoher Anteil berechenbarer Werte ist daher keine Detektionsgenauigkeit. Auch [cornerSubPix](../tools/qk_king_measure.py#L127) kann einen Startpunkt unverändert zurückgeben. Die Funktion meldet pauschal `found=True`. Eine kleine Verschiebung ist kein unabhängiger Kalibriernachweis.

### Kontrollserie mit Fotos und rollender Figur

Die [Konturprobe](../tools/qk_scene_probe.py#L68) erkennt eine dunkle Veränderung. Der stehende König in Foto 12 liefert ebenfalls eine einzelne Kontur ohne Randkontakt mit Schaftschätzung. Bei der [Replay-Regel](../tools/replay_qk_vision.py#L185) mit mindestens fünf verschiedenen Bildern über mindestens 0,3 s, maximal 4 px und 10° Schwankung erfüllte **ein Clip von acht** die Bedingungen im letzten Zeitfenster. Drei Clips wurden irgendwann grün. In Clip 04 lag das erste grüne Fenster schon bei 0,35 s, die Figur bewegte sich später deutlich weiter. Die Versuche starten teils vor dem Anrollen. Das erklärt, warum der Zeitpunkt des Beobachtungsbeginns entscheidend ist.

**Empfehlung.** Für die wiederhergestellte Kameralage getrennt die Fehler auf unabhängigen Referenzpunkten in Schafthöhe, die Erkennungsrate und die Zahl falscher Freigaben messen. Die Referenz vor dem Versuch aufnehmen. Den Arm ausblenden oder aus dem Sichtfeld nehmen, die liegende Form bestätigen und Tisch, Brettrand sowie Verdeckung explizit behandeln. Den aktuellen Aufbau mit eigener Kalibrierungs-ID an den Datensatz binden. Eine neue Aufnahme darf die Kalibrierung eines alten Laufs nicht automatisch ändern.

## 4. ML-Review von Modell 2

### Was ich beibehalten würde

- Der [Actor](../rl/qk_phase2_env.py#L281) erhält 38 Werte, der Critic zusätzlich 12. Die Trennung im [SAC-Update](../rl/qk_phase2_train.py#L124) und bei der [Aktionsauswahl](../rl/agents.py#L142) ist korrekt. Die Achse mit doppeltem Winkel berücksichtigt die 180°-Symmetrie der Backen.
- Der einmal gezogene Messfehler bleibt nach der Messung fest. Die Szenarien werden pro Index neu gestartet. Das ist ein sinnvoller Vergleich der Basis mit den Korrekturen für dieselbe Episode.
- Demo- und Online-Replay, zwei Critic-Netze, verzögerter Actor-Start und eine Strafe für große mittlere Korrekturen passen zu einer starken Basis. Die getrennte Nullaktion in `--base-only` ist der richtige Vergleich. Der zufällig initialisierte Actor bei Schritt 0 liefert nur ungefähr null.
- Das Abschalten des Nachplanens während der Verdeckung ist plausibel, wenn für verrutschte Figuren ein expliziter Abbruch und eine erneute Beobachtung vorgesehen werden.

### Was die Lernergebnisse verfälschen kann

**1. Der Actor bekommt indirekt genauere Informationen als am Arm.** [Gemessene Gelenke](../rl/qk_env.py#L504) haben Rauschen und bis zu zwei Frames Verzögerung. Der [Greifermittelpunkt](../rl/qk_expert.py#L137) für den relativen Eingangsvektor und die Fortschaltung kommt hingegen direkt aus MuJoCo. Zusätzlich bleiben Schafthöhe und Auflagefläche wahr. Der Stillstand wird vor der Messung aus wahren Positionen abgeleitet. Bei zwei Frames Verzögerung lag in vier Kontrollläufen das 95. Perzentil des Abstands zwischen FK aus der simulierten Messung und der genutzten Site je Lauf bei **23,4–25,3 mm** über die aktiven Stufen. Das ist kein Kamerafehler. Die gleiche FK aus zeitlich passenden Messwerten gehört in Simulation und Runner. Exakte Zustände für den Critic und die Auswertung behalten.

**2. Die Belohnung zieht zum falschen Punkt.** [Der Planer](../rl/qk_expert.py#L140) verwendet den Mittelpunkt des Schaftzylinders. Das [Potenzial](../rl/qk_env.py#L494) nimmt den Körperursprung am Fuß plus 12 mm in Welt-z. Bei der liegenden Figur lagen die Zielpunkte zum Messzeitpunkt in den zwölf Kontrollläufen rund **29 mm** auseinander. Für das Annähern denselben geometrischen Schaftpunkt verwenden. Ein wahrer Punkt in der Belohnung ist zulässig, sofern er dem Actor verborgen bleibt.

**3. Die Aufgabe kann am gewünschten Ablauf vorbeibewertet werden.** [Der Checker](../rl/qk_env.py#L254) akzeptiert 22 mm Verschiebung als Umstoßen, merkt sich das Ereignis und verlangt weder Kontakt der gehaltenen Dame mit dem König noch eine aktuell liegende Figur bei der Übergabe. Er prüft für die Kiste den Körperursprung, keine bestätigte vorherige Aufnahme. `king_lifted` verwendet die maximale Höhe ab Beginn der ersten Phase. Die Dame muss innerhalb ihrer Toleranzen bleiben, ohne explizite Geschwindigkeitsprüfung. [phase1_done](../rl/qk_env.py#L339) fragt nur Damengriff, Umstoßereignis und Ablage ab. Bei der Übergabe können bereits Nachbarfiguren verschoben oder andere Bedingungen für den Enderfolg verletzt sein. Einen neuen, strengeren Checker parallel zum bisherigen messen, damit die historischen Ergebnisse vergleichbar bleiben. Ereignisfolge und Zeitpunkte separat loggen. Insbesondere stabile Seitenlage, beidseitigen Kontakt, gemeinsamen Hub nach der Übergabe und anschließendes Loslassen in der Zielregion prüfen.

**4. Rund drei Viertel des Replays entfallen auf Halten.** In meinen Basisläufen waren es 2.105 von 2.712 Schritten (77,6 %). Ein erfolgreicher Schritt zahlt nach Skalierung 0,15, der einmalige Bonus 1,0. 180 erfolgreiche Halteschritte ergeben undiskontiert 27. Bei Erfolg oder verlorenem Ziel sind Zeitpunkt und Dauer damit stark gewichtet. Abgeschlossene Erfolge nach einem definierten Kontrollfenster abschließen oder aktive Stufen gezielt sampeln. Beim [n-Schritt-Replay](../rl/qk_phase2_train.py#L85) echte Endzustände mit Bootstrap-Maske erfassen. Für einen externen Zeitabbruch kann Bootstrapping sinnvoll sein. Bei einem verbindlichen Endzeitpunkt mit expliziter Zeit und Endstrafe braucht die Aufgabe eine dazu passende Terminaldefinition.

**5. Die Korrektur ist je Schritt begrenzt.** Im Standardmodus betragen die fünf Maximalbeiträge ungefähr 1,85°, 4,09°, 5,91°, 7,49° und 4,04°. Der Greifer kann um bis zu 42,98 Punkte korrigieren. Das ist keine feste räumliche Grenze. Bei Geschwindigkeitsbegrenzung der Basis und unterwegs kann die Abweichung wachsen. Ich würde zunächst nur in den aktiven Greifstufen lernen und den Nutzen weiterer Stufen separat messen. Ein einmaliger zufälliger Lagefehler ist ohne neue Beobachtung nur begrenzt korrigierbar.

**6. Das Messmodell hat keine Ausfälle.** Gleichverteilte Standardabweichungen mit zentriertem Gaußrauschen sind ein brauchbarer Empfindlichkeitstest. Sie erfassen weder unbekannte Identität noch Verdeckung, Randbeschnitt, systematische Projektion oder falsche Auflage. 15 mm je Achse entsprechen etwa 17,7 mm radialem Median bei isotropem Normalfehler. Die meisten Stufen verändern Positions- und Winkelfehler gemeinsam. Zusätzlich nur den Querfehler, nur die Orientierung und nur den Längsfehler variieren. Erst aus validierten Messungen der passenden Sitzung eine gemeinsame Fehlerverteilung bilden.

## 5. Was die Erfolgszahlen aussagen

Ich habe die einzelnen `*_eval200.json` aus dem [V2-Archiv](07_queens_kiss_rl_v2/data) erneut gezählt. Für die langen Residual-Läufe ist bei 300k der entsprechende Zwischenstand berücksichtigt. Die veröffentlichten Gesamtquoten stimmen. Für Phase 1 gibt es in den Episodendaten ein direktes Feld. Es ist präziser als die Näherung über drei Fehlerkategorien in Abschnitt 6.2.

| Modell | Gesamterfolg | Phase 1 am Ende | Erfolg unter diesen Episoden |
|---|---:|---:|---:|
| BC | 310/600 · 51,7 % | 498/600 · 83,0 % | 62,2 % |
| SAC, Anker 0,1 | 393/600 · 65,5 % | 518/600 · 86,3 % | 75,9 % |
| Residual 300k | 849/1.400 · 60,6 % | 1.160/1.400 · 82,9 % | 73,2 % |
| SAC, Anker 0,5 | 440/600 · 73,3 % | 532/600 · 88,7 % | 82,7 % |
| Residual 600k | 438/600 · 73,0 % | 513/600 · 85,5 % | 85,4 % |

**Diese letzte Spalte ist keine gemessene Erfolgsrate ab Übergabe.** [Die V2-Evaluation](../rl/qk_evaluate.py#L62) erhebt Phase 1 erst am Ende. Wird die Dame beim zweiten Griff umgeworfen, kann die Episode aus dem Nenner verschwinden. [Die Expertendemos](../rl/qk_collect_demos.py#L103) verwenden ebenfalls den Endzustand. Der Vergleich verschiedener Startverteilungen, Regler und Störpegel trennt Wahrnehmung und Regelung nicht. Die Aussage „Phase 2 ist vor allem ein Messproblem“ bleibt eine Hypothese. [Die V2-Fehlerdaten](07_queens_kiss_rl_v2/data/qk_v2_failure_modes.json) zeigen bei SAC-Anker 0,5 in der dortigen Einteilung 2,0 % ohne Aufnahme und 13,3 % mit Aufnahme und verfehlter Kiste. Der Transport ist im Simulator bereits ein relevanter Engpass.

**Modell 1 separat auswählen.** Für die komplette V2-Aufgabe war SAC-Anker 0,5 Seed 1 besonders stark. Bei der ersten Phase am Ende liegt Seed 2 mit 190/200 vor Seed 1 mit 184/200. In 181 Fällen bestehen beide, in neun nur Seed 2, in drei nur Seed 1. Das reicht für eine engere Auswahl. Der exakte zweiseitige McNemar-Test auf die zwölf ungleichen Paare ergibt deskriptiv p ≈ 0,146. Die Auswahl aus mehreren Seeds und die Prüfung am Episodenende erlauben keine gesicherte Rangfolge bei Übergabe. Beide und Residual Seed 4 mit 174/200 auf neuen Szenarien am tatsächlichen Übergabezeitpunkt prüfen. Bewertet werden sollten auch freie Sicht, Abstand zwischen Dame und König, Reichweite, Liegeposition, Restbewegung und verbleibende Zeit. Die 86 % von Seed 1 sind das Ergebnis einer ausgewählten vollständigen V2-Policy.

### Die H1–H5 sinnvoll auswerten

**Der neue Standardlauf beantwortet H2 bis H4 nicht vollständig.** Im [Trainer](../rl/qk_phase2_train.py#L45) sind jetzt 0 mm/0°, 5 mm/10°, 5 mm/25° und 10 mm/35° voreingestellt. Das [Dokument, Abschnitte 7.6 und 8](Queens_Kiss_Pipeline_und_Modell2.md#L552) legt 0/0, 5/5, 10/10 und 15/15 fest. Das Training zieht die Winkelstandardabweichung inzwischen bis 35° statt bis 15°. Für die vorab festgelegten Kriterien fehlen im Standardlauf insbesondere die 15-mm-Fälle. Für einen gemeinsamen Vergleich im Simulator ist die folgende Option bei der Basis und jedem finalen Checkpoint mit jeweils eigener Ausgabedatei sinnvoll.

```text
--sweep 0,0 5,5 10,10 15,15 5,10 5,25 10,35
```

Die vier ursprünglichen Stufen für die Hypothesen reservieren und die drei zusätzlichen Stufen separat kennzeichnen. Die Änderung am Trainingsbereich ausdrücklich dokumentieren. Ein zusätzlicher Sweep ersetzt kein Training mit den alten Einstellungen.

**Median und Standardabweichung unterscheiden.** Die 20,9° und 35,5° aus den beiden separaten Serien sind Mediane absoluter Abstände zur Greiferachse. [Das Training](../rl/qk_phase2_env.py#L80) zieht dagegen σ gleichverteilt von 0 bis 35° und erst dann den Fehler aus einer Normalverteilung. Numerische Integration über den Betrag einer Standardnormalvariablen mit der 180°-Symmetrie ergibt einen Median von rund **9,1°**. Bei festem σ = 25° sind es 16,9°, bei σ = 35° etwa 23,6°. Das neue Raster ist als Belastungstest nützlich. Für die heutige Kameraposition ist die Stufe 5 mm/25° empirisch noch nicht belegt.

1. **Bedingte Phase 2 separat messen.** Gleiche Übergabezustände für Nullkorrektur, Modell 2 und Ablation speichern. Den ursprünglichen Sweep mit 0/5/10/15 mm und Grad als vorab definierten Test beibehalten. H1 und H2 beschreiben die Basis im simulierten Fehlermodell.
2. **Echte Modell-1-Verteilung ergänzen.** Eine eingefrorene V2-Policy im Zwilling genau einmal je Start laufen lassen. Beim echten Umschaltkriterium Zustand sichern. Fehlschläge und Abbrüche bleiben für die Gesamtquote im Nenner. Bei fünf erfolglosen Resets gibt [Phase2Env](../rl/qk_phase2_env.py#L228) gegenwärtig trotzdem eine Beobachtung zurück. Instabile Resets verwerfen und gültige Übergaben für die bedingte Analyse getrennt zählen.
3. **Fehlerquellen isolieren.** Dieselben Übergaben jeweils mit wahrer Pose, mit simuliertem Fehler und mit gemessener Pose aus Kamerabildern testen. Pro Messverfahren jeweils Basis und gelernte Korrektur vergleichen. Zeitprofil und Clientprüfungen mitlaufen lassen. Damit lässt sich ermitteln, ob die größten Verluste vor der Messung, beim Griff oder beim Transport entstehen.
4. **Gepaarte Statistik.** Dieselben 200 Szenarien wiederholen sich über Seeds und Methoden. Die 1.000 bzw. 600 Rollouts sind keine 1.000 bzw. 600 unabhängigen Szenarien. Je Szenario die Erfolgsdifferenz über Seeds mitteln, die 200 Szenario-IDs gemeinsam über alle Methoden resampeln und die Streuung über Trainingsseeds zusätzlich berichten. Für H4 die gemeinsamen Seeds 0–2 als Zusatzvergleich zeigen. Die Aussage „etwa zwei Standardfehler“ ist ohne Varianz der gepaarten Differenzen nicht belegt. Das betrifft auch den [ungepaarten z-Test von V2](../rl/qk_evaluate.py#L291).
5. **H5 pro Episode zählen.** `queen_on_e5` oder `bystanders` als gemeinsame Fehlermenge aus den Episodenzeilen bilden. Summieren der beiden Randsummen kann einzelne Episoden doppelt zählen. Zusätzlich nur neu entstandene Schäden ab Übergabe ausweisen. Instabile Episoden separat berichten.
6. **Auswahl und Test trennen.** 7000 bzw. 7100 dienen der Checkpoint-Auswahl. 9000 wurde auch zur Wahl der Roboter-Seeds verwendet. 9100 ist für die vorab festgelegten Modell-2-Kriterien vorgesehen. Für Entscheidungen nach Einsicht in diese Ergebnisse einen neuen Testsplit reservieren.

## 6. Reproduzierbarkeit und Widersprüche im Dokument

| Punkt | Tatsächlicher Stand und Konsequenz |
|---|---|
| Einlauf des Critics | [Trainer](../rl/qk_phase2_train.py#L475) hat 3.000 Demo-Updates und 10.000 weitere Updates vor der ersten Actor-Änderung. Im Dokument stehen 5.000 für den zweiten Teil. Standardmäßig wirkt außerdem `--res-reg 0.05`. |
| Rechenressourcen | [Slurm](../rl/slurm/qk_phase2.sbatch#L5) fordert 16 CPUs und 20 GB an und übergibt 15 Worker. Die CLI allein hat sieben Worker. Die Dokumentation nennt acht CPUs und 24 GB. Die neun Jobs sind im [Submit-Skript](../rl/slurm/qk_phase2_submit.sh) angelegt. Fehlgeschlagene Abschluss-Sweeps werden nur ausgegeben. Vor Auswertung alle Dateien und Episodenzahlen prüfen. |
| Physik und Bahnauswahl | [track_ids](../rl/qk_collect_demos.py#L60) validiert nur die Änderungszeit der NPZ-Datei. Geänderte Masse, Magnetismus, Szene und Checker können ein altes Screening weiterverwenden. Das Screening zählt einen früheren Erfolg, der Reset prüft am Übergabepunkt. Kandidaten neu screenen, mit Konfigurations- und Code-Hash einfrieren und für alle Jobs, auch [sweep](../rl/qk_phase2_train.py#L414), dieselbe Liste verwenden. |
| `--no-dr` | Die Online-Umgebung berücksichtigt die Option. [Die Worker](../rl/qk_phase2_train.py#L173) aktivieren Randomisierung immer, auch für Demos. Die Ablation mit beiden Messfehlergrenzen auf null lässt die übrige Physikvariation wie beabsichtigt aktiv. |
| Beobachtungen und Zeit | Die Bildausgabe in [QueensKissEnv](../rl/qk_env.py#L504) rendert den aktuellen Zustand. Konfigurierte Beobachtungslatenz verzögert die Gelenke. Bei Bildern werden weder dieselbe Latenz noch der echte JPEG-Pfad simuliert. Der Horizont ist 334, Instabilität beendet früher. |
| Daten und Bezeichnungen | Das historische Task-Label in [queens_kiss.py](../rl/queens_kiss.py#L20) lautet „white pawn“. Physik und Checker verwenden die Dame. Die V2- und Modell-2-Netze lesen keine Textinstruktion. Beim Ändern der Metadaten die alte Schema-Prüfung berücksichtigen. Kopfkommentare in Experte und PixelReplay beschreiben noch ältere Varianten. |
| Aufzeichnung | [Client](../cloud/client.py#L300) hängt JSON-Zeilen an und verwendet Bildnummern ab dem Start erneut. Wiederverwendete Ordner verlieren die eindeutige Zuordnung. Für Versuche Unterordner mit ID, Kalibrierung, Modell-Hash und Grenzen erzeugen. |

## 7. Verifikation und nächste Schritte

**Lokale Prüfung.** Die ersten 90 ausgewählten Tests für Queens Kiss, Kamera, Dashboard und Cloud bestanden. Nach dem Einbau der Magnetkraft bestanden **94 von 94** ausgewählten Tests in 160,26 s, einschließlich der vier [Magnettests](../tests/test_board_magnetism.py). Der geprüfte Stand umfasst `test_board_magnetism`, `test_qk_phase2`, `test_qk_rl`, `test_cloud_integration`, `test_qk_scene_probe`, `test_capture_qk_scene`, `test_queens_kiss` und `test_qk_dashboard`. Die vorherigen Fehler während der Bearbeitung traten nach Fertigstellung der Konfiguration nicht mehr auf.

**Magnetmodell.** Der [V3-Aufbau](../sim_v3/build_scene.py) reicht die Werte aus [measurements.toml](../sim_v3/measurements.toml) an [BoardMagnetism](../cloud/sim_physics.py#L127) weiter. [step_physics](../cloud/sim.py#L360) setzt die Kraft pro MuJoCo-Teilschritt an der Fußmitte an. Der [Reset](../rl/qk_env.py#L526) stellt den Nennwert wieder her und zieht bei Randomisierung anschließend die Episodenkraft. Der Ansatz ist als Näherung plausibel. Bei Kontakt und aufrechter Figur sind es nominell 0,18 N. Bei 2,5 mm Spalt verbleibt ein Achtel. Bei 90° Neigung der Figur relativ zum Brett verschwindet die Anziehung praktisch. Gerade das Ausrollen eines liegenden Königs muss separat an echten Aufnahmen überprüft werden. Die Kraftkonstante ist keine aus der Königsmasse von 11,3 g ableitbare Größe.

Der [Neigetest](../tests/test_board_magnetism.py#L104) prüft 45° mit dem Nennwert, 90° mit **0,32 N**. Die zweite Kraft liegt über dem [Trainingsbereich](../rl/qk_env.py#L61) von 0,10 bis 0,30 N. Ob die Figuren am senkrechten Brett mit 0,18 N halten, folgt aus diesem Test nicht. Für die Aufgabe sind die Kraft zum Ankippen, die nötige Kraft zum Anheben und die resultierende Verteilung von Endposition und Achse nach einem Stoß die aussagekräftigeren Vergleichsgrößen.

**Kurzer Trainertest im ursprünglichen Standardmodus vor dem Magnetumbau.** [Separater CPU-Lauf](../outputs/qk_review_20261218/smoke/args.json) mit einer Demo, 320 Umgebungsschritten, vier Warm-up-Updates, Actor-Verzögerung 250, Batch 32 und einem Evaluationsszenario. Worker, Replay, Actor- und Critic-Updates, Checkpoint und erneute Evaluation liefen durch. Ein Szenario zeigt nur die Ausführbarkeit. Das geplante Training über 300.000 Schritte und die H1–H5-Auswertung wurden hier nicht durchgeführt.

**Basistest.** [Diagnoseskript](../outputs/qk_review_20261218/check.py) mit MuJoCo 4.2.0, der gespeicherten Liste von 68 Bahnen, 11,3 g Königsmasse und zunächst ohne aktiven Magnetismus. Sechs unabhängige Szenario-IDs `[18200, k]`, k von 0 bis 5, jeweils gepaart. Ohne Korrektur waren 6/6 bei 0 mm und 0° sowie 4/6 bei 15 mm und 15° erfolgreich, sofern der Client nur beobachtet. Vier der sechs Starts wählten dieselbe Bahn 11, ein Szenario brauchte einen zweiten Anlauf. Die Stichprobe dient der Fehlersuche.

**Direkter Vergleich der Magnetkraft.** Ein zusätzlicher Zufallszug für die Magnetkraft verschiebt nachfolgende Zufallszahlen. Für den [Paarvergleich](../outputs/qk_review_20261218/paired.py) habe ich daher denselben Code mit dem Kraftbereich 0–0 und mit 0,10–0,30 N ausgeführt. Pro Szenario nur ein Versuch, keine künstliche Messabweichung und Nullkorrektur. Bahn, übrige Episodenparameter und Zustand des Zufallsgenerators bei Übergabe stimmen paarweise überein. In [sechs Paaren](../outputs/qk_review_20261218/paired.json) bestanden beide Varianten die vollständige Simulationsprüfung. In **allen zwölf** Fällen hätte die Standardprüfung wieder beim Schließen gestoppt. Die zufälligen Magnetkräfte dieser sechs Starts lagen zwischen 0,101 und 0,263 N. Die reine Fehlerinjektion mit 15 mm und 15° wurde mit aktivem Magnet an zwei weiteren Starts wiederholt. Beide benutzten Bahn 11 und erreichten das Ziel im Simulator. Das ist kein Nachweis einer Verbesserung.

**Alle 75 Bahnen.** [Ergebnisse](../outputs/qk_review_20261218/screen.json) für den nominalen Replay ohne Rauschen und ohne zufälligen Versatz. Wie im [Produktionsskript](../rl/qk_collect_demos.py#L39) startet jede Bahn aus ihrer eigenen Anfangspose. Der Prüfcode setzt die Umgebung zwischen Bahnen zurück. Für beide Kraftstufen wurde derselbe bereits eingeschwungene V3-Startzustand verwendet. Die jeweilige Kraft gilt ab dem Episodenreset. Die 75 Bahnen sind bereits vorselektiert. Der Test bildet keine gelernte Policy ab.

| Variante | Physik stabil | Phase 1 am Übergabepunkt | Davon König bei Übergabe auf der Seite |
|---|---:|---:|---:|
| Ohne Magnet | 75/75 | 60/75 | 59/60 |
| Nennwert 0,18 N | 75/75 | 61/75 | 61/61 |

- Auf Bahn **40** ohne Magnet akzeptiert der Checker einen aufrechten König. Der Fuß liegt 34,0 mm und 11,8 mm neben dem Ziel in den beiden Brettachsen. Mit Magnet beträgt die Neigung 93,3°. **Regressionstest** für Bahn 40 vorsehen. Bei 0° muss die Übergabe zum Greifen gesperrt bleiben. Bei Seitenlage müssen zusätzlich Stillstand und Sichtbarkeit passen. Die Tabelle wertet nur die Neigung als Hinweis auf Seitenlage aus.
- 59 Bahnen bestehen in beiden Varianten. Mit Magnet kommen 17 und 60 hinzu, Bahn 18 fällt weg. Trotz ähnlicher Erfolgszahl verschiebt sich der Fuß des Königs zwischen beiden Varianten in der Brettebene bei den 59 gemeinsamen Erfolgen um **7,5 mm im Median**, um 34,1 mm am 90. Perzentil und um bis zu 89,8 mm. In 19 Fällen sind es mehr als 15 mm. Das ist eine Änderung des physikalischen Übergabezustands. Sie ist vom Messfehler am Schaft zu unterscheiden.
- Von den [68 gespeicherten Bahnen](../outputs/rl/qk_track_screen.json) bestehen 0, 3, 18, 19, 41, 44 und 68 mit 0,18 N die Phase 1 nicht. Die Differenz von sieben geht nicht allein auf den Magnet zurück. Auch ohne Magnet bestehen nur 60. Die vorhandene Liste und die NPZ-Datei wurden nicht überschrieben.

Während dieses Vergleichs änderte sich `qk_phase2_env.py` von `4481b4d29d81` auf `b156438894de`. Das Screening verwendet ausschließlich `qk_env.py` und `qk_expert.py` mit der V3-Physik. Deren SHA-256-Präfixe blieben gleich. Die sechs Paare liefen im bereits geladenen Standardmodus. Den neuen optionalen Modus prüft der gesonderte Test unten.

### Ergänzung zum neuen Modus für aufgezeichnete Bewegungen

[Extraktion](../tools/extract_qk_tosses.py#L36), [Bibliothek](../rl/qk_real_tosses.json) und [Wiedergabe](../rl/qk_phase2_env.py#L154) sind für einen Simulationsvergleich eingebaut. Die aktuelle Bibliothek enthält **30** Bewegungen aus zwei Serien. Der Kopfkommentar im Environment nennt noch die vorherigen 19. Die Auswertung verwendet die letzte Öffnung nach einem Griff mit schneller Armbewegung. Sie belegt keinen erfolgreichen Treffer und speichert Führungsbefehle, keine gemessene Bewegung des Folgerarms.

- Der [Standard](../rl/qk_phase2_train.py#L444) bleibt `scripted`. Bei `real` wird für `swing` und `release` der vollständige [Vektor der Schrittgrenzen](../rl/qk_phase2_env.py#L249) mit 1,7 multipliziert. Damit wächst auch der mögliche Korrekturschritt des Greifers von 42,98 auf 73,06 Punkte vor Begrenzung des Endwerts. Aus einer vorhandenen Demonstration folgt keine Freigabe dieser Schrittweite am Client.
- [Statische Prüfung](../outputs/qk_review_20261218/toss.py) ab der jeweiligen Ausholpose, bei unterstellter exakter Nachführung des letzten Sollwerts, Nullkorrektur und drei Zwischenbefehlen. Die Bibliotheksindizes **0, 12, 16, 22 und 28** überschreiten die Greiferspanne von 60 Punkten. Bei Index 9 weicht der begrenzte Arm-Sollwert um bis zu 0,45° von der Aufzeichnung ab. Keine dieser 30 Folgen fiel in dieser isolierten Prüfung durch die absolute Bereichskontrolle. Die dynamische Prüfung mit gemessenem Gelenkstand ist strenger.
- [Dynamischer Vergleich](../outputs/qk_review_20261218/toss.json) unter identischem Start `[18200, 0]`, Bahn 11, 0,101 N, exakter Pose und Nullkorrektur. Die Standardbewegung traf die Kiste. **Die drei aufgezeichneten Bewegungen verfehlten sie**, obwohl der König in allen drei Fällen angehoben wurde und zu Beginn des Schwungs beide Backen Kontakt hatten. Getestet wurden Index 0, der Eintrag mit dem größten Gelenkschritt (17) und ein zufällig gezogener Eintrag (14). Alle drei Befehlsfolgen stimmten auf fünf Dezimalstellen mit der jeweiligen Aufzeichnung überein. Bei Index 17 hätte der Client in der Freigabephase zusätzlich den Schulterhub abgelehnt. In allen vier Abläufen beanstandete er bereits vorher den Greifer. Ein einzelner Start erlaubt keine Schätzung der Trefferquote.
- Der [vorhandene Regressionstest](../tests/test_qk_phase2.py#L193) prüft die Wiedergabe des ersten Eintrags und das Zurücksetzen der Schrittgrenzen. Er kann auch bei verfehlter Kiste bestehen. Für die Auswertung Basis und Residual auf identischen Übergaben und vorab festgelegten Bewegungs-IDs vergleichen. Bei zufälliger Auswahl in der Planung kann ein anderer Planungszeitpunkt den Zufallszustand und damit die gewählte Bewegung verändern. Pro Versuch Bibliotheks-Hash und ID speichern.
- **Während der Prüfung behoben.** Der Zwischenstand der [Slurm-Auswertung](../rl/slurm/qk_phase2.sbatch#L26) verlor Wurfmodus und Faktor zwischen Training und Abschlussbewertung. Der neue [Sweep](../rl/qk_phase2_train.py#L415) übernimmt beide Parameter jetzt aus dem Checkpoint, wenn sie nicht ausdrücklich gesetzt sind. Die Liste der zulässigen Bahnen wird dagegen noch immer neu aus dem lokalen Cache geladen.
- Die dynamischen Testläufe verwendeten das bereits geladene Environment `b156438894de`. Währenddessen änderte sich der Stand auf `722f0238d484` mit neuer Winkelverteilung. Für alle vier Testfälle war der Messfehler explizit auf null festgelegt. Die Bibliothek `3a400ea7c6b3` und die Physik blieben gleich. Die Tests im Anschluss liefen im neuen Python-Prozess.

### Konsequenz für das Projekt

**Kursvorgabe.** [Originaldokument](../../Paper/Course_Project_Introduction_and_Grading.docx), Abschnitte 2.1, 2.3 und 5. Der Kurs schließt Werfen ausdrücklich aus und beschränkt reine Greif- und Transportaufgaben. Ein kontrolliertes Absetzen in der Kiste vermeidet den Wurf. Für den Aufgabenzuschnitt bleibt das gezielte Umstoßen mit der Dame als Kern mit der Kursleitung zu klären. Hinzu kommen automatisch prüfbare Kriterien, reduziertes Tempo beim ersten Einsatz und mindestens zehn dokumentierte Realversuche jeweils für BC und feinjustierte Policy. Für einen fairen Vergleich derselben Pipeline sollte sich nur Modell 1 zwischen BC und BC→SAC ändern. Den Zusatznutzen von Modell 2 getrennt mit identischem Modell 1 zeigen.

**Priorität für das Team**

1. Vergleichbare Physik und Bewegungsgrenzen festschreiben. Ohne bestätigte Ablage, gültige Messung und bestätigten Griff keinen Folgeschritt zulassen. Negativtests für stehende Figur, Verdeckung, leeren Griff, Zeitüberschreitung und Abbruch mit maximaler Korrektur hinzufügen.
2. Einen automatisierten Durchlauf im Zwilling mit ausgewähltem V2-Modell, echter Übergabelogik, Sichtpose, gleicher FK und unveränderten Clientprüfungen herstellen. Zuerst die Basis validieren und den Anteil gültiger Übergaben messen.
3. Am wiederhergestellten Aufbau die Kamera mit unabhängigen Punkten prüfen. Die Fehlermessung mit derselben Freigabelogik wie später im Betrieb wiederholen. Erst dann über den Trainingsbereich und zusätzliche Korrekturen entscheiden.
4. Den großen Vergleich starten, wenn der Basispfad die Prüfungen durchläuft. Maßgeblich ist die Anzahl vollständig gelungener Versuche pro Start. Fehlende Messungen und abgelehnte Pläne gehören ins Ergebnis.

**Wiederholung.** In `nexarm-f3a` mit der lokalen Umgebung und vorhandenen Daten prüfen. [paired.py](../outputs/qk_review_20261218/paired.py) vergleicht die sechs Startpaare und alle Bahnen. [toss.py](../outputs/qk_review_20261218/toss.py) prüft die Aufzeichnungsbibliothek und vier vollständige Läufe. [reference.py](../outputs/qk_review_20261218/reference.py) erwartet die lokale Kopie auf Laufwerk F und liest alle sieben Szenenvideos. `--examples` beschränkt diese Auswertung auf die ersten fünf Episoden. Die Skripte schreiben ihre Ergebnisse neben die jeweilige Datei. Sie verändern weder die produktive Bahnliste noch die Trainingsdaten. Historische Ergebnisse aus dem Zwischenstand ohne Magnet lassen sich durch einen Start mit heutigen Standardwerten nicht identisch nachstellen.

Die Dateien unter `outputs/` sind lokale Prüfbelege und liegen außerhalb der versionierten Trainingsquellen. Der Review ändert keine Policy, Kamerakalibrierung oder Bewegungsgrenze.
