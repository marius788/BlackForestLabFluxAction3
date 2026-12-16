# Queens Kiss · Trainingslauf V2 – Annahmen und erwartete Verbesserungen

Plan für den nächsten vollständigen Lauf (Demos → Vision-BC → Vision-SAC / Vision-Residual-SAC). Die Erwartungen sind **vor** dem Lauf festgehalten und mit Prüfkriterien versehen. So lässt sich danach ehrlich sagen, was eingetreten ist und was nicht. Ausgangspunkt ist Lauf V1 vom 16.12.2026, dokumentiert in [Queens_Kiss_RL_2026-12-16.md](Queens_Kiss_RL_2026-12-16.md).

## 1. Ausgangslage V1

| Methode | Ende (300k) | Mittel letzte 5 Evals | Bemerkung |
|---|---|---|---|
| Vision-BC | 44 ± 3 % | – | Fehler zu gleichen Teilen in Phase 1 und Phase 2 |
| Vision-BC → Vision-SAC | 41 ± 9 % | 47 ± 13 % | Einbruch auf 0 % direkt nach Actor-Start, danach instabil |
| Vision-Residual-SAC | 61 ± 7 % | 66 ± 3 % | Basisregler allein 0 % (Phase 1: 77 %) |

V1 lief auf dem Physikstand **vor** der Kalibrierung, mit 20 nutzbaren Bahnen aus 50 echten Episoden. Der Experte ließ den König fallen, statt ihn zu werfen. Erfolgsquote beim Demo-Sammeln: 51 %.

## 2. Was sich in V2 ändert

| Bereich | V1 | V2 | Grund |
|---|---|---|---|
| Physik | Stand vor 19:06 (Wände ohne Kollision, Dame/König falsch skaliert, Brettreibung 1,0, kein Drehachsen-Versatz) | Stand `607f71b` oder der von der Physik-Session als final bestätigte Commit | Figuren fielen vom Tisch, der König rollte unrealistisch, Phase 1 der echten Bahnen nur 44 % |
| Experte | IK-Griff, König über der Kiste fallen lassen | Closed-Loop-Griff und ballistischer Wurf | Wie im Original-Video; unter DR + DART 0,05 schafft er 64 % statt 51 % |
| Echte Daten | 50 Episoden, 22 Bahnen (20 nutzbar) | **95 Episoden** im HF-Datensatz [`ma2435/nexarm_queenskiss_v1`](https://huggingface.co/datasets/ma2435/nexarm_queenskiss_v1) | Mehr Bahnen und Startposen; die neue Serie beginnt mit offenerem Greifer und anders angewinkeltem Handgelenk |
| Aufgabendefinition (`qk_task.json`, Bahnen, Gelenkgrenzen) | aus 50 Episoden | neu aus den 95 Episoden abgeleitet, **ohne** die markierten Episoden 50 (8,5 s, unvollständig) und 80 (45,5 s, zweiter Anlauf) | Sonst würde der Horizont von 273 auf 480 Schritte springen (siehe Annahme A4) |
| Vision-SAC | Lab-12-SACAgent ohne Schutz | mit Absturzschutz: `--bc-reg 1.0 --bc-reg-end 0.1 --bc-reg-steps 100000 --actor-delay 20000 --init-alpha 0.01` | Diagnose des Einbruchs in V1, siehe Abschnitt 6 im Ergebnisdokument |
| Vision-Residual-SAC | 3 Seeds | **5 Seeds**, sonst unverändert | Hauptmethode; 5 Seeds machen die Aussage belastbarer |
| Evaluation | 50 feste Szenarien (Seed 7000) alle 5k Schritte | wie V1, **zusätzlich** Nachevaluation der letzten und besten Checkpoints auf 200 frischen Szenarien (`--eval-seed 9000`) | Die Bestwerte in V1 waren auf denselben Szenarien ausgewählt und damit geschönt |

**Bewusst unverändert**, damit V1 und V2 vergleichbar bleiben:
- Netze (Lab 12 Vision) und Belohnungsfunktion;
- Bereiche der Domain Randomization;
- Lernraten, Batch, n-Schritt, γ;
- Residual-Bänder;
- 300k Schritte pro Lauf.

## 3. Annahmen

| # | Annahme | Prüfen vor dem Start | Falls falsch |
|---|---|---|---|
| A1 | Die Physik ist mit dem bestätigten Commit final und ändert sich während des Laufs nicht. | Die Physik-Session bestätigt den Commit; der Server-Stand wird als Snapshot archiviert. | Lauf abbrechen, auf dem neuen Stand neu starten |
| A2 | Von den 95 echten Episoden bestehen etwa 74 Phase 1 in der Sim (gemessen bei `607f71b`: 40/50 alt, 34/45 neu). Das Screening behält etwa 70 Bahnen. | Ausgabe von `check_qk_replays.py` und `qk_track_screen.json` | Bei deutlich weniger als 60 Bahnen nachsehen, ob der Drehachsen-Versatz für die neue Serie passt |
| A3 | Der Wurf-Experte erreicht beim Sammeln unter DR + DART 0,05 rund 60–65 % Erfolg. | `qk_demos_vision.json` des Sammel-Jobs | Unter 50 %: Demo-Zahl erhöhen (`--n-success`) oder das Rauschen senken |
| A4 | Der Horizont bleibt bei etwa 300–335 Schritten, wenn die markierten Episoden 50 und 80 aus der Ableitung herausgenommen werden. Die längste verbleibende Episode dauert 30,9 s, das ergibt 334 Schritte. | `horizon` in der neuen `qk_task.json` | Mit Episode 80 wären es 480 Schritte: Episoden 76 % länger, weniger Episoden pro 300k Schritte, langsamere Evaluation |
| A5 | `max_delta` und die Gelenkgrenzen ändern sich durch die neue Serie nur leicht (Perzentile 99,5 % bzw. 0,5–99,5 %). | Vergleich alte/neue `qk_task.json` | Unkritisch, weil alles neu trainiert wird; aber im Bericht erwähnen, warum sich Aktionsskalen geändert haben |
| A6 | Der Einbruch in V1 kam vom nicht eingeschwungenen Critic, zu großem α und schwacher Erkundung, nicht von einem Fehler in Replay oder Demos. | Die ersten 30k Schritte der SAC-Logs: `Q`, `alpha`, `bc`, Erfolg | Bricht SAC trotz Schutz ein: kleiner Vergleichslauf nur mit BC-Term bzw. nur mit langem Delay, um die Ursache einzugrenzen |
| A7 | Auf gpu0 sind 6–8 L20 frei. Ein Lauf mit 300k Schritten dauert etwa 3 h (bei längerem Horizont etwa 10 % mehr). | `sinfo -p gpu0`, `squeue` | Residual-Seeds 3 und 4 nachschieben |

## 4. Erwartete Verbesserungen (Hypothesen mit Prüfkriterium)

Alle Werte beziehen sich auf die 50 festen Szenarien, Mittel ± Standardabweichung über die Seeds, sofern nicht anders angegeben. „Letzte 5“ ist das Mittel der Evaluationen von 280k bis 300k Schritten.

| # | Erwartung | Erfüllt, wenn | Begründung |
|---|---|---|---|
| H1 | **Bessere Demos** | Demo-Erfolg ≥ 60 % (V1: 51 %), Phase 1 ≥ 75 % (V1: 68 %) | Kalibrierte Physik, Drehachsen-Versatz, Closed-Loop-Wurf, mehr Bahnen |
| H2 | **BC wird besser** | Vision-BC ≥ 50 % (V1: 44 ± 3 %) | Mehr und sauberere Demos; mehr Startposen. **Gegenrisiko:** Der Wurf ist zeitkritisch und könnte für eine 10-Hz-Pixel-Policy schwerer sein als das Fallenlassen. Dann steigt der Anteil „Phase 2 verfehlt“. |
| H3 | **SAC bricht nicht mehr ein** | Nach dem Actor-Start fällt die Erfolgsrate bei keinem Seed unter 50 % des BC-Werts (V1: 0 %) | BC-Anker plus eingeschwungener Critic |
| H4 | **SAC wird besser als BC** | SAC letzte 5 ≥ BC + 10 Prozentpunkte, Streuung über Seeds ≤ 10 Prozentpunkte (V1: 47 ± 13 % gegen 44 %) | Der Schutz verhindert das Vergessen; das Gewicht sinkt auf 0,1, sodass SAC sich später von den Demos lösen kann |
| H5 | **Residual bleibt mindestens auf V1-Niveau** | Residual letzte 5 ≥ 65 %; Basisregler allein weiterhin etwa 0 % Erfolg bei ≥ 75 % Phase 1 | Bessere Bahnen heben Phase 1; Phase 2 bleibt Aufgabe des RL, weil der offene Wurf nie trifft (0/95 im Replay) |
| H6 | **Klare Rangfolge** | Residual > BC mit p < 0,05 (Zweistichprobentest auf den zusammengefassten Episoden, 5 Seeds × 50) | V1: p ≈ 0,004 mit 3 Seeds |
| H7 | **Kein Auswahleffekt mehr** | Die Nachevaluation (200 frische Szenarien) liegt höchstens 5 Prozentpunkte unter „letzte 5“ | Prüft, wie stark die festen 50 Szenarien die Zahlen färben |

Eine Hypothese gilt nur dann als bestätigt, wenn ihr Kriterium erfüllt ist. Verfehlte Hypothesen kommen mit Ursache in den Bericht; das ist für die Diskussion genauso wertvoll.

## 5. Risiken und Gegenmaßnahmen

- **Wurf zu schwer für BC:** Wenn „Phase 2 verfehlt“ bei BC deutlich zunimmt, ist das ein Ergebnis, kein Fehler. RL (vor allem Residual) sollte genau dort helfen. Die Ergebnisaufschlüsselung (`qk_outcomes.png`) zeigt es.
- **BC-Anker zu stark:** SAC klebt dann bei BC und verbessert sich nicht. Erkennbar daran, dass `bc_loss` bis zum Ende klein bleibt, während der Erfolg flach bleibt. Gegenmaßnahme: `--bc-reg-end 0` oder kürzeres Abklingen (50k).
- **α = 0,01 zu klein:** Die Erkundung reicht dann nicht. Erkennbar daran, dass der Erkundungserfolg flach bei BC bleibt und α weiter sinkt. Gegenmaßnahme: `--init-alpha 0.03`.
- **Längerer Horizont:** Sollte er trotz A4 steigen, die Schrittzahl auf etwa 350k anheben oder die Laufzeitgrenze der Jobs prüfen.
- **Dateizuständigkeit:** `qk_task.json`, `qk_tracks.npz` und `config/joint_limits_qk.json` gehören der Physik-Session. Neu erzeugt werden sie nur in Absprache, als eigener Commit vor dem Lauf.

## 6. Ablauf

1. **Physik final:** Commit bestätigen lassen (A1).
2. **Aufgabe und Bahnen neu ableiten**, aus dem zusammengeführten Datensatz ohne die Episoden 50 und 80 (A4).
   - Quelle: `--source "F:/queens kiss/nexarm_queenskiss_v1"` (lokale Kopie von `ma2435/nexarm_queenskiss_v1`). Erzeugt wurde der Datensatz mit `tools/build_qk_dataset.py`.
   - `check_qk_replays.py` liest bisher alle Episoden einer Quelle. Das Weglassen braucht eine kleine Erweiterung, zum Beispiel `--exclude-episodes`.
   - Ergebnis prüfen: Horizont, Anzahl der Bahnen, `max_delta`. Danach als eigenen Commit festhalten.
3. **Tests und Smoke-Test:** `tests/test_qk_rl.py` lokal, `rl/slurm/qk_smoke.sh` auf der Debug-Partition.
4. **Lauf starten:**
   - `bash nexarm-f3a/rl/slurm/sync_to_sztu.sh`, danach auf dem Server `qk_submit_all.sh 300000`.
   - Für 5 Residual-Seeds im Skript `--array=0-4` setzen.
5. **Nachevaluation** jedes letzten und besten Checkpoints:
   `python rl/qk_evaluate.py eval --policy <ckpt> --episodes 200 --eval-seed 9000`
6. **Auswertung:**
   - `qk_evaluate.py plot`;
   - `make_figures.py` mit den V2-Daten in einem neuen Ordner `07_queens_kiss_rl_v2/`;
   - die Hypothesentabelle oben mit „eingetreten / nicht eingetreten“ ausfüllen.

Geschätzte Dauer: 15–30 min für Schritt 2 und 3, etwa 3,5 h für Schritt 4 (Demos und BC etwa 10 min, RL-Läufe parallel etwa 3 h), etwa 30 min für Schritt 5.
