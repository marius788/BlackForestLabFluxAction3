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
| Physik | Stand vor 19:06 (Wände ohne Kollision, Dame/König falsch skaliert, Brettreibung 1,0, kein Drehachsen-Versatz) | Stand `607f71b`, von der Physik-Session am 16.12. als final bestätigt | Figuren fielen vom Tisch, der König rollte unrealistisch, Phase 1 der echten Bahnen nur 44 % |
| Experte | IK-Griff, König über der Kiste fallen lassen | Closed-Loop-Griff und ballistischer Wurf | Wie im Original-Video; unter DR + DART 0,05 schafft er 64 % statt 51 % |
| Echte Daten | 50 Episoden, 22 Bahnen (20 nutzbar) | **95 Episoden** im HF-Datensatz [`ma2435/nexarm_queenskiss_v1`](https://huggingface.co/datasets/ma2435/nexarm_queenskiss_v1) | Mehr Bahnen und Startposen; die neue Serie beginnt mit offenerem Greifer und anders angewinkeltem Handgelenk |
| Aufgabendefinition (`qk_task.json`, Bahnen, Gelenkgrenzen) | aus 50 Episoden | neu aus 93 der 95 Episoden abgeleitet, **ohne** die markierten Episoden 50 (8,5 s, unvollständig) und 80 (45,5 s, zweiter Anlauf). Ergebnis: 75 Bahnen statt 41, 93 statt 50 Startposen | Sonst würde der Horizont von 273 auf 480 Schritte springen (siehe Annahme A4) |
| Vision-SAC | Lab-12-SACAgent ohne Schutz | mit Absturzschutz: `--bc-reg 1.0 --bc-reg-end 0.1 --bc-reg-steps 100000 --actor-delay 20000 --init-alpha 0.01` | Diagnose des Einbruchs in V1, siehe Abschnitt 6 im Ergebnisdokument |
| Vision-Residual-SAC | 3 Seeds | **5 Seeds**, sonst unverändert; Seed 4 läuft in einer zweiten Welle | Hauptmethode; 5 Seeds machen die Aussage belastbarer. gpu0 hat 7 L20 für 8 parallele RL-Jobs |
| Evaluation | 50 feste Szenarien (Seed 7000) alle 5k Schritte | wie V1, **zusätzlich** bewertet jeder Trainingsjob am Ende seinen letzten und besten Checkpoint auf 200 frischen Szenarien (`--eval-seed 9000`); der Report-Job fasst das in `qk_reeval.md` mit z-Test gegen BC zusammen | Die Bestwerte in V1 waren auf denselben Szenarien ausgewählt und damit geschönt |

**Bewusst unverändert**, damit V1 und V2 vergleichbar bleiben:
- Netze (Lab 12 Vision) und Belohnungsfunktion;
- Bereiche der Domain Randomization;
- Lernraten, Batch, n-Schritt, γ;
- Residual-Bänder;
- 300k Schritte pro Lauf.

## 2a. Stand nach der Vorbereitung (17.12.2026)

Schritt 2 ist erledigt. Die Annahmen A2 bis A5 sind damit gemessen statt geschätzt:

| | erwartet | gemessen |
|---|---|---|
| Phase 1 im offenen Replay (A2) | etwa 74 von 95 | **75 von 93** (ohne Episoden 50 und 80) |
| Bahnen nach dem Experten-Screening (A2) | etwa 70 | **68 von 75** |
| Wurf-Experte unter DR + DART 0,05 (A3) | 60–65 % | **65 %** (78/120, lokal, ohne Bilder); ohne Störungen 84 % (57/68) |
| Horizont (A4) | etwa 334 | **334** Schritte (V1: 273) |
| `max_delta` (A5) | leichte Änderung | höchstens +7 % (shoulder_lift 12,7 → 13,6°) |

Weitere Änderungen an der Aufgabendefinition:
- **Startpose:** Die mittlere Startpose verschiebt sich vor allem im Handgelenk (wrist_flex −20,6 → −14,2°), weil die neue Serie anders beginnt.
- **Befehlsbereich `wrist_roll`:** Die untere Grenze sinkt von −25,7 auf −78,5°. Das kommt fast nur von Episode 51: Dort hat der Bediener das Handgelenk in die andere Richtung gedreht (Median −60°). Die Episode ist eine echte, gültige Demonstration und besteht Phase 1. Für die runde Dame spielt die Drehrichtung keine Rolle. Sie bleibt deshalb drin, der Policy steht im Handgelenk aber ein größerer Bereich offen.

### Warum 18 Episoden Phase 1 im Simulator nicht bestehen

**Phase 1** heißt im Simulator, dass am Ende der Episode alle drei Bedingungen erfüllt sind:
- Die Dame wurde mit beiden Backen gegriffen (mindestens 30 ms).
- Der König wurde umgestoßen (mehr als 42° gekippt oder verschoben).
- Die Dame steht aufrecht (höchstens 20° Neigung) und frei auf e5, höchstens 27 mm von der Feldmitte entfernt und mindestens 80 ms ruhig.

Die echten Befehle werden dafür **blind** abgespielt. In der Realität hat der Bediener kleine Abweichungen per Auge ausgeglichen, im Simulator summieren sie sich. Eine nicht bestandene Episode ist also kein Beleg für eine schlechte Demonstration.

| Ursache | Episoden | Anzahl |
|---|---|---|
| Dame kippt beim Absetzen auf e5 oder kurz danach (Schritt 99–143, Dame liegt am Ende 7–26 mm neben e5) | 9, 21, 22, 24, 45, 69, 75 | 7 |
| Dame kippt in der Greiferhand, wenn sie den König umstößt (Schritt 56–72), landet 32–110 mm daneben | 12, 40, 63, 68 | 4 |
| Griff geht daneben: Der Greifer schließt neben der Dame, sie wird nie angehoben (die Dame steht noch auf d5, 36 mm = ein Feld von e5) | 1, 44, 79, 85 | 4 |
| Dame wird schon beim Anfahren umgestoßen (Schritt 5) | 27 | 1 |
| Dame steht aufrecht, aber 31,5 mm von e5 entfernt (Grenze 27 mm) | 71 | 1 |
| Simulation numerisch instabil | 89 | 1 |

Im offenen Replay landet der König nie in der Kiste (0/93). Der Wurf hängt davon ab, wohin der König gerollt ist, und muss deshalb im geschlossenen Regelkreis laufen. Genau das übernimmt der Experte bzw. das RL.

Die 18 Episoden bleiben im Hugging-Face-Datensatz. Sie werden nur nicht als Bahnen für den simulierten Experten verwendet.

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

1. ~~**Physik final**~~ – erledigt: `607f71b`, bestätigt am 16.12.
2. ~~**Aufgabe und Bahnen neu ableiten**~~ – erledigt am 17.12., siehe Abschnitt 2a:
   ```
   uv run --offline --project plugin --no-sync --with mujoco python rl/check_qk_replays.py --source "F:/queens kiss/nexarm_queenskiss_v1" --exclude-episodes 50 80
   ```
   Die neue Option `--exclude-episodes` trägt die ausgelassenen Episoden in `qk_task.json` ein.
3. ~~**Tests und Smoke-Test**~~ – lokal 57 Tests grün. Der Smoke-Test auf der Debug-Partition ist bestanden (Job 335, 199 s): Screening 68/75, BC, geschützter SAC (BC-Gewicht 1,0 → 0,1), Residual, Nachevaluation, GIF. Der Nachevaluations-Block aus `qk_train.sbatch` wurde separat auf dem Server getestet, und `qk_submit_all.sh` wurde mit einem Schein-`sbatch` trocken durchlaufen.
4. **Lauf starten.** Auf dem Server sind die V1-Ergebnisse nach `snapshots/run_326_327_oldphys/outputs_rl/` verschoben, der neue Stand ist synchronisiert. Gestartet wird auf dem Login-Knoten:
   ```
   bash /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm/qk_submit_all.sh 300000
   ```
5. **Nachevaluation** läuft automatisch am Ende jedes Trainingsjobs, die Tabelle (`outputs/rl/qk_reeval.md`) im Report-Job.
6. **Auswertung:**
   - `bash nexarm-f3a/rl/slurm/sync_to_sztu.sh --pull`;
   - `make_figures.py` mit den V2-Daten in einem neuen Ordner `07_queens_kiss_rl_v2/`;
   - die Hypothesentabelle oben mit „eingetreten / nicht eingetreten“ ausfüllen.

**Zeitplan:** gpu0 hat 7 L20.
- Demos: etwa 10 min.
- BC: etwa 15 min, inklusive Nachevaluation.
- Erste Welle: 3 SAC- und 4 Residual-Seeds parallel, je etwa 3–3,5 h. Danach erstellt der erste Report-Job Kurven und die Nachevaluations-Tabelle.
- Zweite Welle: Residual-Seed 4 startet auf der ersten frei werdenden GPU, danach erstellt der zweite Report-Job alles neu.
- Gesamt: erste Ergebnisse nach etwa 4 h, vollständig nach etwa 7 h.

### Änderung während des Laufs (17.12., ca. 02:00 Uhr)

Nach etwa 140k Schritten zeigten die Zwischenstände zwei Dinge, die der vorab festgelegte Plan nicht beantworten kann. Dafür kamen zwei Zusatzläufe dazu. Sie stehen in der Auswertung getrennt und zählen nicht zu den Hypothesen H1–H7.

| Beobachtung | Zusatzlauf | Job |
|---|---|---|
| Residual lernt den Wurf langsamer als in V1 (bei 140k: 33 % statt 53 %), die Kurven steigen noch | Residual-Seeds 4–6 mit **600k** statt 300k Schritten. Der ursprünglich geplante Seed 4 (300k, Job 343) wurde dafür abgebrochen. | 355 |
| SAC fällt unter BC, sobald der BC-Anker schwächer wird (ab etwa 90k, Gewicht < 0,8) | Ablation: BC → SAC mit Anker **1,0 → 0,5** statt 1,0 → 0,1, sonst identisch. Ergebnis in `outputs/rl/ablation_sac_anchor05/`. | 354 |

Für den Hauptvergleich bei 300k gilt:
- **600k-Läufe:** Sie bleiben bis 300k identisch zu einem 300k-Lauf; nur der Replay-Puffer ist größer. Ihr 300k-Checkpoint zählt deshalb als Seed im Hauptvergleich und wird zusätzlich frisch nachevaluiert (`QK_REEVAL_STEPS=300000`).
- **`make_figures.py`:** schneidet die Verläufe bei 300k ab. Die Abbildung `qk_v2_extra_runs.png` zeigt beide Zusatzläufe.
- **Dashboard:** Die Ablation erscheint dort nicht (sie liegt nicht unter `qk_*`). Ihre Logs: `logs/qk_sac_anchor05_354_<k>.log`.
- **Report-Job 345:** wartet jetzt auf Job 355.
- **Neuer Zeitplan:**
  - 300k-Läufe fertig gegen 04:00–05:00 Uhr;
  - Ablation fertig gegen 09:00 Uhr;
  - 600k-Läufe fertig gegen 11:00 Uhr.

## 7. Ergebnis (17.12.2026)

Alle Jobs sind fertig. Code-Stand 0694827, Zusatzläufe ab a2e1f31.
- **Rohdaten:** `07_queens_kiss_rl_v2/data/`.
- **Abbildungen und automatische Tabelle:** `07_queens_kiss_rl_v2/` (`make_figures.py`, Tabelle `qk_v2_results.md`).

### Hauptergebnis: frische Nachevaluation

200 neue Szenarien je Seed (eval seed 9000), finale Policies, Episoden über die Seeds zusammengefasst:

| Methode | Seeds | Erfolg | je Seed | vs. Vision-BC |
|---|---|---|---|---|
| Vision-BC | 3 | **51,7 %** (310/600) | 44 / 51 / 60 % | – |
| Vision-BC → Vision-SAC (Anker 1,0 → 0,1) | 3 | **65,5 %** (393/600) | 65 / 72 / 60 % | z = 4,9, p < 0,001 |
| Vision-Residual-SAC, 300k | 7 | **60,6 %** (849/1400) | 56 / 54 / 66 / 62 / 66 / 59 / 62 % | z = 3,7, p < 0,001 |
| *Zusatz:* SAC, Anker 1,0 → 0,5 | 3 | **73,3 %** (440/600) | 61 / 86 / 73 % | z = 7,8, p < 0,001 |
| *Zusatz:* Residual, 600k (Seeds 4–6) | 3 | **73,0 %** (438/600) | 76 / 68 / 74 % | z = 7,6, p < 0,001 |

Bei Residual 300k zählen die Seeds 4–6 mit ihrem 300k-Checkpoint.

Der zusammengefasste z-Test behandelt alle Episoden als unabhängig. Die Streuung zwischen den Seeds bleibt dabei unberücksichtigt, der Test überschätzt also die Sicherheit etwas. Bei nur 3 Seeds je Methode sind die Seed-Mittelwerte die vorsichtigere Angabe:
- SAC: 66 ± 5 %
- Residual 300k: 61 ± 4 %
- SAC-Anker 0,5: 73 ± 10 %
- Residual 600k: 73 ± 3 %
- BC: 52 ± 7 %

### Hypothesen

| # | Ergebnis | gemessen |
|---|---|---|
| H1 | **eingetreten** | Demos: 64 % Erfolg, 80 % Phase 1 (120/187) |
| H2 | **eingetreten** | Vision-BC: 61 ± 11 % fest, 52 ± 7 % frisch (V1: 44 %) |
| H3 | nicht eingetreten | SAC bricht zweimal ein. Zuerst kurz nach dem Actor-Start (25–35k, Seeds 0 und 2). Dann bei allen Seeds zwischen 100k und 150k, mit einem Minimum von 0–4 %, ab dem Punkt, an dem der Anker unter etwa 0,3 fällt. Bis 300k erholen sich alle Seeds über das BC-Niveau. |
| H4 | nicht eingetreten | SAC, letzte 5: 61 ± 5 % gegen BC 61 ± 11 % (fest). Frisch liegt SAC dagegen 14 Pp. über BC (66 gegen 52 %). Auf den festen Szenarien wurde BC nur einmal mit 50 Episoden je Seed bewertet. Dieser Wert ist daher unsicher und liegt hier vermutlich zu hoch (siehe H7). |
| H5 | knapp nicht eingetreten | Residual, letzte 5: 63 ± 8 % (Ziel ≥ 65 %); Basisregler allein: 0 % Erfolg, 94 % Phase 1 |
| H6 | **eingetreten** | Residual 849/1400 gegen BC 310/600, z = 3,7, p = 0,0002. Gemessen auf den frischen Szenarien mit 7 Seeds statt wie geplant 5 × 50. |
| H7 | nicht eingetreten (nur BC) | BC: 61 → 52 % (−9 Pp.); SAC: 61 → 66 %; Residual: 63 → 61 %. Nur bei BC fällt der Wert auf den frischen Szenarien deutlich ab. |

### Erkenntnisse für den Bericht

1. **RL verbessert die Imitations-Policy deutlich.** Beide Verfahren liegen auf ungesehenen Szenarien 9–14 Pp. über Vision-BC. Mit den Zusatzläufen sind es über 20 Pp. Das ist der Vorher-Nachher-Nachweis (Kurs-Punkt 3).
2. **Der Absturzschutz verschiebt den SAC-Einbruch, verhindert ihn aber nicht.** In V1 brach SAC direkt nach dem Actor-Start auf 0 % ein. In V2 hält der Anker die Policy anfangs auf BC-Niveau. Sobald sein Gewicht unter etwa 0,3 fällt, bricht SAC trotzdem ein (Minimum bei etwa 125k) und erholt sich bis 300k vollständig. Die Ablation mit dem Anker bei 0,5 hat keinen Einbruch und endet bei 73 %. Eine dauerhafte Regularisierung zur BC-Policy ist für Pixel-SAC mit dünnem Reward also entscheidend. Bei 3 Seeds mit großer Streuung (61–86 %) ist das ein starker Hinweis, aber kein Beweis.
3. **Residual-RL lernt stabil, braucht aber Zeit.**
   - Bis etwa 80k gelingt kein einziger Wurf, danach steigt die Erfolgsrate gleichmäßig. Einen Einbruch gibt es nie.
   - Mit 600k statt 300k Schritten steigen dieselben Seeds von 62 auf 73 % (p < 0,001). Ab etwa 400k flacht die Kurve ab.
   - 300k waren für die V2-Aufgabe also zu kurz. Diese Aufgabe ist schwerer als in V1: kalibrierte Physik, Wurf statt Fallenlassen und ein Horizont von 334 statt 273 Schritten.
4. **Einzelne Bewertungen auf 50 Szenarien sind zu unsicher.** BC wählt seinen Checkpoint über den Validierungsfehler aus, also nicht über die festen Szenarien. Trotzdem liegt BC frisch 9 Pp. niedriger, bei zwei Seeds sogar 12–15 Pp. Bei 50 Episoden beträgt der Standardfehler etwa 7 Pp., ein Teil des Abstands kann also Zufall sein. Die RL-Werte sind über 5 Bewertungen gemittelt und weichen frisch kaum ab (−2 bis +5 Pp.). Für den Bericht gelten deshalb die frischen Zahlen mit 200 Episoden je Seed.
5. **Wo es scheitert:** Fehleranalyse über die frischen Szenarien, Abbildung `qk_v2_failure_modes.png`. Gezählt wird für jede Episode die erste Stufe, an der sie scheitert, als Anteil an allen Episoden:

   | Fehlerart | BC | SAC (0,1) | SAC (0,5) | Residual 300k | Residual 600k |
   |---|---|---|---|---|---|
   | Dame nicht gegriffen | 10 % | 4 % | 3 % | 4 % | 3 % |
   | Dame kippt auf e5 | 1 % | 2 % | 1 % | 4 % | 4 % |
   | Dame neben e5 (> 27 mm) | 4 % | 7 % | 7 % | 9 % | 7 % |
   | König nicht aufgenommen (≤ 5 cm angehoben) | **23 %** | 4 % | 2 % | 8 % | 3 % |
   | König aufgenommen, Kiste verfehlt | 8 % | 17 % | 13 % | 15 % | 9 % |
   | Sonstiges | 1 % | 0 % | 1 % | 0 % | 0 % |
   | **Fehlschläge gesamt** | **48 %** | **34 %** | **27 %** | **39 %** | **27 %** |

   - **Der größte Gewinn durch RL ist das Aufnehmen des Königs.** BC lässt den umgeworfenen König in 23 % der Episoden einfach liegen; mit RL sind es nur noch 2–8 %. Auch das Greifen der Dame klappt mit RL besser (10 → 3–4 %).
   - **Die Treffsicherheit des Wurfs ändert RL kaum.** Hat die Policy den König aufgenommen, landet er bei BC zu 86 % in der Kiste, bei SAC zu 80–85 % und bei Residual zu 81 % (300k) bzw. 89 % (600k). Mit RL fliegt der König zwar öfter daneben, das liegt aber daran, dass er überhaupt öfter aufgenommen wird.
   - **Residual setzt die Dame etwas öfter schief ab** (Dame kippt: 4 % gegenüber 1–2 %). Der Basisregler fährt die echten Demo-Bahnen nach, und auch in der Aufnahme kippte die Dame in 7 von 93 Episoden beim Absetzen. Diesen Fehler übernimmt der Regler aus den Daten.
   - **600k gegenüber 300k:** Die Verbesserung kommt fast nur aus Phase 2 (König nicht aufgenommen 8 → 3 %, Kiste verfehlt 15 → 9 %). Phase 1 bleibt praktisch gleich.
   - **Wichtigster Ansatz für weitere Verbesserungen:** die Dame genauer auf e5 setzen. Mit 8–13 % aller Episoden ist das nach dem Wurf die zweitgrößte Fehlerquelle aller RL-Varianten.

**Abbildungen** (in `07_queens_kiss_rl_v2/`):

| Datei | Inhalt |
|---|---|
| `qk_v2_per_seed.png` | Verläufe je Seed |
| `qk_v2_outcomes.png` | Ausgang je Episode |
| `qk_v2_failure_modes.png` | Fehlerarten im Detail |
| `qk_v2_extra_runs.png` | 600k-Läufe und Anker-Ablation |
| `qk_v2_fixed_vs_fresh.png` | feste gegen frische Bewertung |
| `qk_v1_vs_v2.png` | Vergleich V1 / V2 |

### Für den Roboter

Die gewählten Policies und die Begründung stehen in `Queens_Kiss_Robot_Test_Protocol.md`, Abschnitt 1:

| Policy | frischer Erfolg im Simulator |
|---|---|
| BC, Seed 2 | 60,5 % |
| Residual 600k, Seed 4 | 76 % |
| SAC-Anker 0,5, Seed 1 | 86 % |

