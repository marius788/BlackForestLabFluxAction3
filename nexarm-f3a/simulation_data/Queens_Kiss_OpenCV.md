# Queens Kiss · Wo liegt der König?

**Vorschlag für Phase 2.** Die bisherige Policy setzt die Dame auf e5 ab. Dann bekommt der Greifer ein neues Ziel aus dem Kamerabild. Die Flugbahn des Königs beim Umfallen muss der Arm dafür nicht vorhersagen. Wichtig sind der **Griffpunkt am Schaft** und die **Richtung vom Fuß zur Krone**, sobald der König still liegt.

```mermaid
flowchart TD
    A["Policy setzt die Dame ab und öffnet den Greifer"] --> B["Arm aus dem Bild nehmen · neue Bilder der Brettkamera"]
    B --> C{"Ein liegender König eindeutig sichtbar und in Ruhe?"}
    C -->|Nein| D["Warten oder Sicht ändern · bei Zeitlimit abbrechen"]
    D -->|Neue Sicht| B
    C -->|Ja| E["Bildpunkte in die Roboterkoordinaten umrechnen"]
    E --> F{"Griff erreichbar und Weg frei?"}
    F -->|Nein| G["Abbruch ohne Wurf"]
    F -->|Ja| H["Über den Schaft fahren · mit Handkamera prüfen"]
    H -->|Figur verrutscht| B
    H -->|Lage bestätigt| I["Quer zur Längsachse greifen · kurz anheben"]
    I --> J{"Figur mit angehoben?"}
    J -->|Nein oder unklar| G
    J -->|Ja| K["Geprüfte Wurfbewegung zur roten Kiste"]
```

## Was die Kamera liefern muss

1. **Erkennen.** Falls Markierungen erlaubt sind, zwei schmale, verschiedenfarbige Ringe außerhalb der Greiffläche um Fuß und Hals anbringen. Sie bleiben beim Rollen sichtbar. OpenCV trennt die Farben im HSV-Farbraum und bestimmt die beiden Zentren. Ohne Markierungen bietet sich ein kleines Modell an, das Fuß, Schaft und Krone auf echten Bildern markiert. Dafür auch Bilder mit Verdeckung, stehender Figur und leerem Brett verwenden.
2. **Umrechnen.** Die feste Kamera entzerren und das 36-mm-Raster mit eingemessenen Punkten im Koordinatensystem des Arms verbinden. Beide Punkte auf die passende Höhe über dem Brett projizieren. Die erhöhte Figur verursacht bei der schrägen Kamera sonst einen seitlichen Versatz. Die Verbindung der Punkte ergibt die Längsachse. Den richtigen Griffpunkt dazwischen einmal an der Figur ausmessen. Für den ersten Versuch nur freie Lagen vollständig auf dem Brett zulassen.
3. **Prüfen.** Nur frische, unterschiedliche Bilder auswerten. Als Startwert z. B. fünf Bilder über mindestens 0,3 s mit stabiler Position und Achse verlangen. Die Toleranzen mit der echten Greiferöffnung und dem Messfehler bestimmen. Vor dem Schließen nachsehen, ob der Schaft noch zwischen den Backen liegt. Nach dem Anheben anhand von Handkamera und Greiferstellung prüfen, ob die Figur mitgekommen ist.

## Wo das im Projekt ansetzt

- In [`Client.observe()`](../cloud/client.py) liegt das [640 × 480-Kamerabild](../config/inference.yaml) vor der Verkleinerung auf 256 × 256 vor. Die [Vision-Policy](../rl/qk_runtime.py) arbeitet anschließend mit 84 × 84 je Kamera. Für die Erkennung das Original nutzen.
- Bei der [Residual-Policy](../rl/qk_residual_env.py) kann `is_phase2()` den Wechsel ankündigen. Das tatsächliche Loslassen zusätzlich prüfen. Der Phasenwechsel allein bestätigt keinen Erfolg. Während der Suche die bisherige Policy pausieren, damit kein alter Wurfplan weiterläuft.
- Der [Simulationsexperte](../rl/qk_expert.py) liest in `_king()` Position und Achse aus MuJoCo. `_plan_king()` plant den Griff bereits quer dazu. Für den realen Arm die Planung von den Simulatordaten trennen, Kameramessung und gemessene Gelenkstellung einsetzen und die Bewegungsgrenzen des Clients beibehalten.

## Wie aus Pixeln eine Bewegung wird

**Einmal pro Aufbau.** Die Bildpunkte der Brettlinien mit den bekannten Positionen auf dem Brett verbinden. Das Raster liefert die Skala. Die Zuordnung der Linien a–h und Reihen 1–8 muss stimmen, weil ein leeres Schachbrett mehrere Orientierungen zulässt. Brett und Armbasis anschließend über mehrere bekannte, über das Brett verteilte Punkte einmessen. Zur Kontrolle weitere Punkte nutzen, die bei der Anpassung nicht verwendet wurden.

**Beispiel mit den Aufnahmen.** Im leeren Bild 15 wurden 49 innere Gitterpunkte erkannt. Für die Illustration wurde eine ebene Abbildung mit OpenCV geschätzt (`findHomography`, RANSAC mit 0,075 Feld Toleranz, 47 passende Punkte). Die Orientierung wurde anhand der Aufstellung und der Dame auf e5 zugeordnet. Ein Feld misst laut [V3-Aufbau](../sim_v3/measurements.toml) 36 mm. Zwei Bildpunkte entlang der erkannten Achse werden getrennt umgerechnet. Ihre Verbindung liefert die Richtung auf dem Brett.

| Aufnahme | Schaft im Bild | Ab Mitte e5 Richtung h / Richtung 8 | Achse in der Draufsicht |
|---|---|---|---|
| Foto 2 | (385, 346) px | ca. 60 / 38 mm, nahe g6 | ca. 45° |
| Clip 05, letztes Bild | (368, 302) px | ca. 1 / 70 mm, nahe e7 | ca. 20° |

Die Werte sind Projektionen auf die Brettfläche, noch ohne Korrektur für Objektiv und Schafthöhe. Sie sind **keine Fahrbefehle**. In der Draufsicht zeigt 0° zur h-Linie, 90° zu Reihe 8. Der Greifer schließt quer zur Achse. Diese Richtung ist keine direkte Vorgabe für das Handgelenk.

**Pro Griff.** Die Planung braucht einen Punkt `(x, y, z)` im Armkoordinatensystem und die Schließrichtung. Für eine normierte Schaftachse `(a, b)` ist das `(-b, a)`. Die [inverse Kinematik](../rl/qk_env.py) berechnet mit der gemessenen Gelenkstellung als Ausgangspunkt die fünf Gelenkwinkel für jeden Zwischenpunkt. Der sechste Wert steuert die Greiferöffnung. Erst über der Figur ausrichten, Lage prüfen, dann absenken. Bei Verdeckung, zu großem Positionsfehler oder nicht erreichbarer Ausrichtung verwerfen und neu beobachten.

## Welche Policy übernimmt den Wurf?

**Für den ersten Versuch ist kein neues Training nötig.** Die bisherige Policy läuft bis zum Absetzen der Dame. Danach übernimmt im Entwurf ein eigener Regler die Annäherung und den Griff. Wenn die Handkamera und die Greiferstellung den angehobenen König bestätigen, führt der Regler ihn in eine reproduzierbare Ausholpose. Auch die Lage im Greifer muss vergleichbar sein. Für den Wurf bietet sich eine separat getestete Bewegung an. Der Simulationsexperte enthält dafür bereits die Schritte `windup`, `swing` und `release`. Er übernimmt dabei die Drehung des Handgelenks aus dem Griff. Wurfzeitpunkt und reale Gelenkdynamik müssen am Aufbau validiert werden.

Der heutige [Policy-Runner](../rl/qk_runtime.py) nutzt Bilder, gemessene Gelenke, die letzte Sollpose und den Episodenfortschritt. Bei Residual-SAC kommt die Referenzbahn hinzu. Ein externer Griff kann den Arm weit von diesem erwarteten Zustand wegführen. Einfaches Fortsetzen oder ein Reset auf Schritt 0 startet daher keinen verlässlichen Wurf.

**Entscheidung über weiteres Training.** Zuerst mit festem Ziel die Treffer pro bestätigtem Griff zählen. Dabei Griffposition und Handgelenksdrehung mitprotokollieren. Gehen die Würfe systematisch zu kurz oder zu weit, zunächst den Abwurfzeitpunkt und die Bewegung prüfen. Hängt die Trefferquote stark von der Lage im Greifer ab, kann eine kleine Policy ab der Ausholpose gezielt Korrekturen lernen. Dafür die Griffpositionen im Training variieren und mit derselben Verteilung gegen die vorgegebene Bewegung testen. Phase 1 bleibt dabei unverändert.

## Bildprobe mit dem schwarzen König am 17.12.2026

[`capture-queens-kiss.cmd`](../capture-queens-kiss.cmd) öffnet nur die feste Kamera. Der Aufnahmehelfer stoppt keinen laufenden Roboter. Vor dem Umstellen der Figuren die Inferenz beenden und den Arm nach Laborvorgabe sichern. Kamera, Licht, Brett und übrige Figuren während der Serie möglichst unverändert lassen.

1. **Referenz aufnehmen.** Dame auf e5, Nebenfiguren wie im Versuch. Nur der schwarze König fehlt auf dem Brett. Bei freier Sicht einmal auf „Foto aufnehmen“ klicken.
2. **Zehn Lagen aufnehmen.** Den Anweisungen unter dem Kamerabild folgen. „Zurück“ ermöglicht Wiederholungen. Alle Aufnahmen bleiben erhalten.
3. **Gegenproben aufnehmen.** Den König einmal aufstellen. Für die beiden Rollversuche jeweils zuerst die fünf Sekunden Aufnahme starten, dann die Figur anrollen. Zum Schluss optional das Brett ohne Figuren für die Gittererkennung aufnehmen. Esc schließt das Fenster.

Jeder Start legt einen neuen Ordner unter `outputs/qk_vision` an. Die [Offline-Probe](../tools/qk_scene_probe.py) untersucht die Einzelfotos mit einem unmarkierten schwarzen Ziel. Sie liest das letzte Referenzfoto der Sitzung, grenzt das Brett mit den inneren 7 × 7 Gitterpunkten ein und sucht neu hinzugekommene dunkle Konturen. Die Schwellenwerte sind auf den aktuellen Aufbau abgestimmt. Auf dem Aufnahmerechner lässt sich die letzte Sitzung so prüfen.

```powershell
$serie = Get-ChildItem outputs/qk_vision -Directory | Sort-Object Name -Descending | Select-Object -First 1
.\plugin\.venv\Scripts\python.exe tools\qk_scene_probe.py $serie.FullName
```

In der ersten Liegeposition liegt die Rahmenmitte bei **(385, 356) px**. Die Mitte mehrerer Querschnitte am Schaft liegt bei **(385, 346) px**. Die Kontur umfasst auch einen Teil des Schattens. Die Differenz von rund zehn Pixeln ist ein Grund, die Schaftlage im Nahbild nachzuprüfen. Beide Angaben beziehen sich auf das 640 × 480-Bild mit Ursprung links oben. Die Genauigkeit am Greifer ist offen. Die Einzelfoto-Probe bewertet weder Stillstand noch Greiferfolg. Die Auswertung der Rollversuche misst die Streuung der Position und der Achse in der letzten halben Sekunde. Beide laufen ohne Motorbefehle.

### Replay der Brettkamera

[`replay-queens-kiss.cmd`](../replay-queens-kiss.cmd) startet die jüngste Sitzung mit einem Referenzfoto. Das Fenster liest nur gespeicherte Aufnahmen. Bei der Wiedergabe berechnet OpenCV die Markierungen für jedes Bild neu. Leertaste pausiert, die Pfeiltasten wechseln Einzelbilder, Esc schließt das Fenster. Im Auswahlfeld stehen erst die Clips und dann die Fotos einschließlich Wiederholungen.

In der Sitzung `20261217_163323_632656` sind 15 Einzelfotos und acht Clips mit jeweils 100 Bildern gespeichert. Für einen direkten Einstieg eignet sich `replay-queens-kiss.cmd --start 5`. Am Ende des fünften Clips schwankt die geschätzte Schaftmitte in elf Bildern über 0,496 Sekunden um höchstens 2,2 px, die Achse um 6,9°. Die Anzeige „Kontur stabil“ beschreibt nur diese Messungen. Am Ende von Clip 03 ist die Mitte ebenfalls stabil, während die Achse um 21,8° schwankt. In Foto 12 liefert sogar der stehende König eine längliche Kontur. Bei Foto 9 und 10 berührt die Kontur den Rand des Suchbereichs. Diese Gegenproben gehören in die Prüfung vor jedem Griff.

## Was bei Bewegung und Verdeckung passiert

In einer Aufnahme mit **heller umgefallener Figur** aus `qk_real_residual_02` (Bilder um 16:26 Uhr) lässt sich die Bewegung schon in den gespeicherten 256 × 256-JPEGs erkennen. Die Probe vergleicht den Grünkanal mit Bild 1, verbindet benachbarte helle Bereiche und sucht längliche Konturen. Die Werte gelten nur für diese Auswahl und diese Beleuchtung.

| Bild | OpenCV-Ergebnis im Bild | Entscheidung für den Entwurf |
|---|---|---|
| 295 → 320 | Mitte wandert von etwa (150, 160) nach (164, 162) px | Warten |
| 345, 370, 380, 390 | Mitte nahe (175, 162) px, größter Abstand untereinander 0,71 px | Griffpunkt und Winkel prüfen |
| 400 | Arm verdeckt die Figur, kein Treffer | Auf freie Sicht warten |
| 419 | Zwei längliche Bereiche | Keinen davon blind anfahren |

Die 0,71 px beschreiben die **Streuung** der gefundenen Bildmitten. Der Fehler zum echten Griffpunkt ist unbekannt. Die Probe mit der hellen Figur und die Fotos des schwarzen Königs stammen aus getrennten Versuchen.

**Auswertung.** Griffpunkt und Achse von Hand markieren, mit der automatischen Schätzung vergleichen und Fehlfreigaben zählen. Danach getrennt auswerten, wie oft der Arm den König anhebt und wie oft er nach bestätigtem Griff die Kiste trifft. Für jeden späteren Inferenzversuch einen eigenen Aufnahmeordner verwenden, weil der Client Bildnummern wiederverwendet.
