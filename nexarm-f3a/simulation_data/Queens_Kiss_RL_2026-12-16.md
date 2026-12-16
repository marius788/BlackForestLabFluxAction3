# Queens Kiss · Vision-RL im V3-Zwilling – Ergebnisse vom 16.12.2026

Sammeldokument für den Bericht (Kurs IB00398). Es enthält Aufgabe, Simulation, Methoden, Ergebnisse, Erkenntnisse und offene Punkte des Tages. Alle Abbildungen, GIFs und Rohdaten liegen in [`06_queens_kiss_rl/`](06_queens_kiss_rl/). Die Abbildungen lassen sich mit [`make_figures.py`](06_queens_kiss_rl/make_figures.py) neu erzeugen. Beschriftungen in Abbildungen sind englisch.

## Kurzfassung

- **Vision-Residual-SAC schlägt Vision-BC deutlich und reproduzierbar:** 66 ± 3 % Erfolg (Mittel der letzten fünf Evaluationen, 3 Seeds) gegenüber 44 ± 3 % bei Vision-BC. Am Ende (300k Schritte) sind es 61 ± 7 %. Der Return ist etwa doppelt so hoch (14,5 gegenüber 7,6).
- **Der Residual-Regler allein schafft 0 %.** Er erledigt Phase 1 in 77 % der Episoden, legt den König aber nie in die Box. Die Korrektur für Phase 2 hat das RL vollständig aus Belohnung und Bildern gelernt.
- **Vision-BC → Vision-SAC bricht direkt nach dem Start des Actors ein** (45 % → 0 % innerhalb von 1000 Updates). Er erholt sich bis etwa 200k Schritte, bleibt dann aber instabil (Ende 41 ± 9 %, Spitzen bis 90 %). Im Mittel liegt er nicht über BC.
- Ursache des Einbruchs laut Logs: Der Critic ist beim Start des Actors noch nicht eingeschwungen, und die Entropie-Temperatur ist zu groß für die Belohnungsskala. Dazu kommt, dass die stochastische BC-Policy beim Erkunden nur etwa 6 % Erfolg hat. Ein **Absturzschutz** (BC-Regularisierer, längere Critic-Einlaufphase, kleinere Temperatur) ist eingebaut und getestet. Ein Trainingslauf damit steht noch aus.
- **Einschränkung:** Die Läufe verwenden den Physikstand **vor** der Kalibrierung von 19:06 bzw. 22:51 Uhr (Wände, Skalierung, Reibung, Drehachsen-Versatz, Wurf-Experte). Die absoluten Zahlen müssen auf der finalen Physik neu erzeugt werden.

## 1. Aufgabe

Auf dem kalibrierten V3-Brett stehen fünf Figuren und daneben die rote Auffangkiste.

| Figur | Startfeld | Soll |
|---|---|---|
| Weiße Dame `w_queen_d1` | d5 | greifen, den schwarzen König auf e5 umstoßen, aufrecht auf e5 abstellen |
| Schwarzer König `b_king_e8` | e5 | wird umgestoßen, danach gegriffen und in die Kiste befördert |
| Turm `w_rook_a1` (d2), König `w_king_e1` (g1), Bauer `b_pawn_g7` (g3) | – | dürfen nicht bewegt werden |

**Erfolg** heißt, dass alle Prüfungen des `QueensKissChecker` bestehen: Dame gegriffen und angehoben, König umgestoßen, Dame aufrecht auf e5, König in der Kiste, Nachbarfiguren unberührt, keine Durchdringung des Bretts. **Phase 1** umfasst alles bis einschließlich „Dame aufrecht auf e5“, **Phase 2** ist „König in die Kiste“.

**Beobachtung**, wie in Lab 12 Vision und ohne privilegierte Objektkoordinaten:
- `img`: zwei 84 × 84-RGB-Bilder (Szenenkamera und Handgelenkkamera, beide mit Fischauge), gestapelt zu 6 × 84 × 84 `uint8`.
- `prop`: 13 Werte, nämlich 6 gemessene Gelenke, 6 befohlene Gelenke und die Zeit t/T. Beim Residual kommen 6 Werte der Basisaktion dazu, insgesamt also 19.

**Aktion**: 6 Werte in [−1, 1]. Der Befehl wird um `a · max_delta` verschoben, mit `max_delta` = 6,0 / 12,7 / 19,8 / 24,5 / 13,5 / 41,8 Grad pro Schritt, und auf die Gelenkgrenzen begrenzt. Gesteuert wird mit 10 Hz, jeder Schritt wird auf 3 Physik-Frames (30 Hz) interpoliert. Eine Episode hat 273 Schritte (27,3 s) und endet nur durch dieses Zeitlimit.

**Belohnung** (`qk_env.py`, insgesamt mit 0,1 skaliert):
- potenzialbasierte Formung 3 · ΔΦ; Φ bewertet Annähern, Berühren, Anheben und Tragen sowie Boni für „König umgestoßen“ und „Dame steht“;
- +10 einmalig bei Erfolg, danach +1,5 pro Schritt, solange der Erfolg gehalten wird;
- Strafen: −2 pro Schritt mit Berührung einer Nachbarfigur, −5 bei verschobener oder umgefallener Nachbarfigur, −5 bei Brettdurchdringung, −5 bei instabiler Physik, −10 wenn der Erfolg bis zum Ende wieder verloren geht.

**Domain Randomization** bei Training und Evaluation:
- Positionsversatz von Dame und König ±2,5 mm, des Bretts ±2 mm;
- Reibung × 0,7–1,2, Masse × 0,8–1,2;
- 0–2 Frames Beobachtungslatenz, 0,3° Gelenkrauschen, 1,5° Startrauschen, ±6 % Helligkeit;
- Rolldämpfung des Königs.

## 2. Simulation V3 und Physik-Kalibrierung (parallele Session)

Grundlage ist der MuJoCo-V3-Zwilling ([`sim_v3/README.md`](../sim_v3/README.md)) mit den Maßen vom 16.12. Parallel zum RL wurde die Physik kalibriert (Commits `354fa2c` um 19:08 und `607f71b` um 22:51). Die folgenden Angaben stammen aus der Zusammenfassung dieser Session.

| Änderung | Problem vorher | Effekt |
|---|---|---|
| Feste Stellwände (`contype=4`, `conaffinity=2`) | Wände ohne Kollision; Figuren rollten hinten vom Tisch (17/50 Episoden) | 0/50 Abstürze, auch 0/42 unter DR |
| `scale_tall_royals` vor `spec.compile()` | Schwerpunkt, Trägheit und Hüllkugeln von Dame und König blieben unskaliert | MuJoCo berechnet sie korrekt |
| Brettreibung 1,0 → 0,4; Rotationsdämpfung 5,0e-6 N·m·s/rad (DR 3e-6 bis 8e-6) statt `condim=6` | Der König fror nach dem Umkippen bei etwa 41 mm Rollweg fest | Rollweg bis 139 mm (real 143 mm), 17/20 nach −X, 0 vom Brett |
| Drehachsen-Versatz `pan_xy_mm = [-6, 0]` | Reale Demos griffen d5 bei X = +32,0 ± 2,4 mm, die Sim lag bei +23,0 mm | Phase 1 der 50 echten Demos 22/50 → 41/50, Brettdurchdringungen 0/50 |
| `mj_resetData` im `reset()` | Solver-Warmstart schwappte in die nächste Episode | Bitgenau reproduzierbare Episoden |
| Closed-Loop-Experte mit ballistischem Wurf | Open-Loop-Replay griff in Phase 2 ins Leere (0/50) | Nominal 37/41 König in Box, 33/41 voller Erfolg; unter DR + DART 0,05: 27/42 (64 %) |

**Wichtig für die Einordnung:** Die RL-Läufe dieses Tages wurden gegen 19 Uhr mit dem Code-Stand von vor 19:06 gestartet, also **vor** allen Änderungen der Tabelle. Damals gab es 22 Bahnen und einen Experten, der den König über der Kiste fallen ließ statt zu werfen. Der Code-Stand ist auf dem Server unter `/data/keckmarius/queens_kiss/snapshots/run_326_327_oldphys/` archiviert.

## 3. Methoden

### 3.1 Experte und Demonstrationen

Der geskriptete Experte (`rl/qk_expert.py`) arbeitet in zwei Phasen:
1. **Phase 1:** Er fährt eine echte Teleoperationsbahn ab (Bahnen aus `rl/qk_tracks.npz`, gewonnen aus den 50 echten Demos des Datensatzes `nexarm_queens_kiss_20261216_162944`). Gewählt wird die Bahn, deren Start der aktuellen Pose am nächsten liegt.
2. **Phase 2:** Er greift den liegenden König per IK quer zu dessen Längsachse, senkt sich stufenweise ab, schließt den Greifer, hebt auf 180 mm an, trägt den König über die Kiste und öffnet.

Vor dem Sammeln prüft ein Screening alle Bahnen nominal auf Phase 1. Von den damals 22 Bahnen bestanden 20; die Bahnen 9 und 10 fielen heraus.

Die Demos wurden mit DART gesammelt: Ausgeführt wird die verrauschte Aktion (Rauschen 0,05, für den Critic). Als BC-Label dient die rauschfreie Aktion `clean`. Alle Episoden kommen in den Replay, auch Fehlschläge, denn sie lehren den Critic. Physikalisch instabile Episoden werden verworfen.

| Demo-Satz | Episoden | erfolgreich | Phase 1 | instabil verworfen | Dauer (16 Worker) |
|---|---|---|---|---|---|
| `qk_demos_vision.npz` (Aktion = Befehlsschritt) | 234 | 120 (51 %) | 68 % | 4 | 3,4 min |
| `qk_demos_residual.npz` (Aktion = Residual) | 142 | 80 (56 %) | 69 % | 2 | 2,1 min |

Häufigste Fehler im SAC-Demo-Satz: Dame nicht auf e5 (75), König nicht in der Kiste (57), Greifen der Dame (11).

### 3.2 Netze (Lab 12 Vision)

- **Encoder:** 4 Faltungen mit Schrittweiten 2/2/2/1 und 32 Kanälen, dann Linear 50, LayerNorm und tanh. DrQ-`random_shift` mit Pad 4.
- **PixelPolicy((6, 84, 84), 13, 6):** Encoder plus MLP 2 × 256. Ausgabe ist eine tanh-Gauss-Verteilung mit `log_std` beginnend bei −2,4.
- **PixelQ:** 2 Q-Köpfe mit LayerNorm. Der Encoder wird beim Start aus dem Actor kopiert.
- **Replay:** liegt komplett im GPU-Speicher, ganze Episoden, n-Schritt-Returns werden beim Sampeln berechnet. Am Zeitlimit gibt es **kein** Done-Flag, weil es eine Kappung und kein Endzustand ist (Pardo et al. 2018).

### 3.3 Vision-BC

Trainiert wird der MSE von tanh(μ) zum sauberen Label, nur auf erfolgreichen Demos:
- 108 Trainings- und 12 zurückgehaltene Episoden (29 484 bzw. 3 276 Frames);
- 20 000 Schritte, Batch 256, Lernrate 1e-3 mit Cosinus-Abfall;
- behalten wird der beste Stand auf den zurückgehaltenen Episoden (MSE 0,0047–0,0049 bei Schritt 16 000–17 500).

![BC-Lernkurve](06_queens_kiss_rl/qk_bc_curve_seed0.png)

### 3.4 Vision-SAC (aus BC) und Vision-Residual-SAC

Beide Varianten verwenden den SACAgent aus Zelle lab12v-24 mit RLPD-Details:

| Parameter | Wert |
|---|---|
| Batch | 256, davon 50 % Demos und 50 % Online-Daten (symmetrisches Sampling) |
| n-Schritt / γ | 3 / 0,99 |
| Lernraten Actor / Critic / α | 1e-4 / 3e-4 / 3e-4, τ = 0,005 |
| Entropie | anfangs α = 0,1, Ziel-Entropie −6 |
| Critic-Einlaufphase | 3000 Updates nur auf Demos, danach 4000 Online-Updates mit eingefrorenem Actor |
| Updates pro Umgebungsschritt | 1 |
| Schritte | 300 000 (10 Hz), etwa 3 h pro Lauf auf einer L20 |

**Vision-SAC** startet den Actor aus der BC-Policy desselben Seeds.

**Residual-SAC** (`rl/qk_residual_env.py`): Ein fester Basisregler folgt der nächstgelegenen echten Bahn. Das Netz gibt nur eine Korrektur aus. Es startet bei null (Gewichte ±1e-3, σ = 0,2) und sieht die Basisaktion in `prop` (19 Werte). Wie groß die Korrektur sein darf, hängt von der Phase ab:

| Phase | Basis | Schrittskala | Band um die Basis |
|---|---|---|---|
| 1 (bis Ablegen der Dame + 4 Schritte) | Rückkopplung auf die Bahn | 0,5 | ±1,5 · `max_delta` |
| 2 | Referenzschritt der Bahn (Vorsteuerung) | 1,0 | ±8 · `max_delta` |

### 3.5 Evaluationsprotokoll

- Alle 5000 Schritte wird auf **50 festen, randomisierten Szenarien** evaluiert (Seeds `[7000, k]`), identisch für alle Methoden und Seeds. Die Policy handelt dabei deterministisch (tanh(μ)).
- Pro Methode laufen 3 Seeds. Die Diagramme zeigen den Mittelwert ± Standardabweichung über die Seeds, BC als waagerechte Linie.
- Jede Evaluation speichert einen Checkpoint (`ckpt/step_XXXXXX.pt`) mit den Einzelergebnissen pro Episode.

## 4. Ergebnisse

| Methode | Start | Ende (300k) | Mittel letzte 5 Evals (280–300k) | Bester Wert je Seed | Return Ende |
|---|---|---|---|---|---|
| Vision-BC | – | **44 ± 3 %** (44 / 48 / 40) | – | – | 7,6 |
| Vision-BC → Vision-SAC | 45 % | 41 ± 9 % (52 / 30 / 40) | 47 ± 13 % (56 / 56 / 28) | 78 % bei 200k / 90 % bei 275k / 58 % bei 195k | 8,2 |
| Vision-Residual-SAC | 0 % | **61 ± 7 %** (54 / 58 / 70) | **66 ± 3 %** (63 / 65 / 70) | 76 % bei 260k / 80 % bei 260k / 82 % bei 250k | 14,5 |

![Lernkurven](06_queens_kiss_rl/qk_learning_curves.png)

*Erfolgsrate und Return (Mittelwert ± Standardabweichung über 3 Seeds); die gestrichelte Linie ist Vision-BC.*

![Kurven pro Seed](06_queens_kiss_rl/qk_per_seed.png)

*Oben die Erfolgsrate, unten die Phase-1-Rate, jeweils pro Seed. Gut zu sehen: Vision-SAC fällt nach dem Actor-Start auch in Phase 1 auf 0 %. Beim Residual sinkt nur die Phase-1-Rate vorübergehend, von 77 % auf etwa 10 %.*

![Ausgang der Evaluationsepisoden](06_queens_kiss_rl/qk_outcomes.png)

*Je Methode 150 Episoden (3 Seeds × 50 Szenarien), eingeordnet nach der ersten verfehlten Phase.*

| Variante | Erfolg | Phase 1 verfehlt | Phase 2 verfehlt (König nicht in Box) |
|---|---|---|---|
| Residual-Basisregler allein (vor dem Training) | 0 % | 23 % | 77 % |
| Vision-BC | 44 % | 29 % | 27 % |
| Vision-SAC (300k) | 41 % | 43 % | 16 % |
| Vision-Residual-SAC (300k) | 61 % | 25 % | 14 % |

**Statistik:** Bei 50 Episoden pro Evaluation beträgt der Standardfehler einer Erfolgsrate um 50 % etwa ±7 Prozentpunkte pro Seed.
- Residual gegen BC (zusammengefasst 91/150 gegen 66/150): z ≈ 2,9, p ≈ 0,004.
- SAC gegen BC (61/150 gegen 66/150): z ≈ −0,6, p ≈ 0,56, also kein Unterschied.
- Weil alle Methoden dieselben 50 Szenarien sehen, sind die Episoden nicht unabhängig. Der Test ist daher nur eine Näherung.

**Beispiel-Episoden** (Szenario 0, Seed 0, links jeweils BC):
- [`qk_bc_vs_sac_seed0.gif`](06_queens_kiss_rl/qk_bc_vs_sac_seed0.gif): BC scheitert an „König in Box“, SAC schafft es.
- [`qk_bc_vs_residual_seed0.gif`](06_queens_kiss_rl/qk_bc_vs_residual_seed0.gif): beide erfolgreich.

Jeder Rahmen zeigt die Beobachterkamera und die beiden 84 × 84-Eingangsbilder der Policy.

![Schlüsselbilder BC gegen Residual](06_queens_kiss_rl/qk_bc_vs_residual_keyframes.png)

![Endbild BC gegen SAC](06_queens_kiss_rl/qk_bc_vs_sac_end.png)

## 5. Erkenntnisse

1. **BC stößt an die Grenze der Demos.** 44 % liegt knapp unter der Erfolgsquote des verrauschten Experten beim Sammeln (51 %). Fehler addieren sich auf, und die Policy hat nie gesehen, wie man sich von ihnen erholt.
2. **Ein Regler als Vorwissen macht RL aus Pixeln machbar.** Der Basisregler allein bringt die Dame meist auf e5, verfehlt aber immer die Kiste. Wo der König hinrollt, ist nur in den Bildern sichtbar. Die gelernte Korrektur bringt den Erfolg auf 61–66 %, über BC und über den verrauschten Experten. Auch die Streuung zwischen den Seeds ist klein.
3. **Feintuning von BC mit SAC ist ohne Schutz instabil.** Die Logs zeigen drei Ursachen:
   - Am Ende der 3000 Einlauf-Updates liegt Q noch bei −6,5 und fällt weiter (−3,1 → −5,0 → −6,5). Der Critic ist also nicht eingeschwungen, wenn der Actor startet.
   - α = 0,1 ist zu groß für die Belohnungsskala: Vor dem ersten Erfolg bringt ein Schritt nur wenige Hundertstel. Der Entropie-Term dominiert damit die Soft-Q-Werte, und der Gradient für den Actor trägt kaum Information über die Aufgabe. α fällt danach von selbst auf etwa 0,004.
   - Die stochastische BC-Policy kommt beim Erkunden nur auf etwa 6 % Erfolg, deterministisch auf 46 %. Die Online-Daten der Einlaufphase sind also fast nur Fehlschläge.
4. **SAC verschiebt die Fehler.** Gegenüber BC lernt SAC Phase 2 besser (16 % statt 27 % Fehler), verliert aber Phase 1 (43 % statt 29 %). Das spricht dafür, dass der unkontrollierte Actor-Gradient gelerntes Verhalten überschreibt.
5. **Bestwerte sind optimistisch.** Die Spitzen von bis zu 90 % wurden auf denselben Szenarien ausgewählt, auf denen gemessen wird. Für den Bericht taugen die End- bzw. Letzte-5-Werte, oder eine Nachevaluation auf frischen Szenarien.
6. **RL braucht viele Daten.** Residual-SAC brauchte etwa 100k Schritte, um BC zu überholen. Das entspricht knapp 3 Stunden Robotersteuerung bei 10 Hz. Am echten Arm wäre das kaum machbar, deshalb wird im Zwilling trainiert.

## 6. Absturzschutz für Vision-SAC (eingebaut, noch nicht trainiert)

Die Änderungen sind in `rl/qk_vision_models.py` und `rl/qk_train.py`. Ohne die neuen Parameter verhält sich alles wie im Lauf vom 16.12.

1. **BC-Regularisierer im Actor-Loss** (nach TD3+BC, Fujimoto & Gu 2021, mit abklingendem Gewicht wie bei DAPG, Rajeswaran et al. 2018):

   `L_actor = mean(α · log π − min Q) + w(t) · max(1, mean|Q|) · mean_b Σ_j (tanh(μ)_j − a_clean,j)²`

   - Der Zusatzterm wirkt nur auf die Demo-Hälfte des Batches, und dort nur auf Frames **erfolgreicher** Demos mit dem sauberen DART-Label.
   - Der Faktor mean|Q| macht das Gewicht unabhängig von der Belohnungsskala; die Untergrenze 1 verhindert, dass der Term bei Q ≈ 0 verschwindet.
   - w startet bei 1,0, sobald der Actor freigegeben ist, und sinkt über 100k Schritte linear auf 0,1.
2. **Längere Critic-Einlaufphase:** `--actor-delay` 4000 → 20 000 Online-Updates, damit der Actor erst einem eingeschwungenen Critic folgt.
3. **Kleinere Entropie-Temperatur:** `--init-alpha` 0,1 → 0,01, passend zur Belohnungsskala.

Parameter: `--bc-reg 1.0 --bc-reg-end 0.1 --bc-reg-steps 100000 --actor-delay 20000 --init-alpha 0.01`. `rl/slurm/qk_submit_all.sh` übergibt sie automatisch an die SAC-Jobs; Residual-SAC behält die bisherigen Einstellungen. `hist.json` protokolliert zusätzlich `bc_weight` und `bc_loss`.

Geprüft:
- `tests/test_qk_rl.py`: 14 bestanden, darunter neue Tests für Abklingkurve, Maskierung auf erfolgreiche Demos, Zug des Actors zu den Demo-Aktionen und Rückgabe der Frame-Indizes.
- ein lokaler Mini-Lauf (Demos → BC → SAC mit Schutz) über den kompletten Trainingspfad.

Ob der Schutz den Einbruch tatsächlich verhindert, zeigt erst der nächste volle Lauf.

## 7. Echte Demonstrationen

- Es gibt **50 echte Teleoperations-Episoden** (`F:\queens kiss\nexarm_queens_kiss_20261216_162944`). Den Import mit 10 Hz und das ACT-Training hat die parallele Session gemacht (Commit `1213e4b`).
- In der RL-Pipeline stecken sie bisher **nur als Bewegungsbahnen**: Ihre Gelenkbefehle dienen dem Experten in Phase 1 als Vorlage und dem Residual als Basis. Beim Lauf vom 16.12. waren es 22 Bahnen, davon 20 nutzbar. Nach dem Drehachsen-Versatz bestehen 41/50 Bahnen Phase 1, und `qk_tracks.npz` enthält jetzt 41 Bahnen.
- Kamerabilder und Aktionen der echten Episoden fließen **nicht** ins Training ein. Das optionale Beimischen ist nicht umgesetzt.
- Nachtrag vom 16./17.12.: Eine zweite Serie mit 45 Episoden (`nexarm_queens_kiss_20261216_172134`) wurde mit der ersten zu **95 Episoden** zusammengeführt. Das geschah ohne Neukodierung und wurde gegen die Quellen geprüft (`tools/build_qk_dataset.py`). Der Datensatz ist öffentlich als [`ma2435/nexarm_queenskiss_v1`](https://huggingface.co/datasets/ma2435/nexarm_queenskiss_v1) verfügbar (Tag `v3.0`, Commit `70e91070`). Im offenen Replay schaffen 74 von 95 Episoden Phase 1 in der Simulation.
- Etwa 100 weitere echte Demos würden vor allem zweierlei bringen:
  - mehr Bahnen, also mehr Vielfalt für Experte und Residual-Basis;
  - echte Bilder, um die BC-Policy gemeinsam auf Sim- und Real-Daten zu trainieren (Co-Training). Das zielt auf die Übertragung auf den echten Arm.

  Für die Erfolgsrate in der Simulation ist der zusätzliche Nutzen vermutlich gering, weil 41 Bahnen schon viel abdecken.

## 8. Einschränkungen

- Alter Physikstand (siehe Abschnitt 2): Absolute Zahlen gelten nicht für die finale Physik.
- Nur 3 Seeds und 50 Szenarien pro Evaluation.
- Nur Simulation. Die Policies lassen sich über `QKVisionPolicyRunner` bzw. `cloud/server.py --qk-policy` laden, wurden am echten Arm aber nicht getestet.

## 9. Nächste Schritte

1. Die komplette Pipeline auf der finalen Physik neu laufen lassen: Demos, BC (3 Seeds), Vision-SAC **mit** Absturzschutz (3 Seeds), Residual-SAC (3–5 Seeds). Etwa 3–6 h auf gpu0.
2. Letzte und beste Checkpoints auf frischen Szenarien nachevaluieren (z. B. 200 Episoden mit einem anderen `--eval-seed`), damit der Auswahleffekt wegfällt.
3. Optional Vergleichsläufe ohne einzelne Bausteine: Residual ohne Demos im Replay, Residual mit BC-Regularisierer, SAC nur mit einzelnen Schutzbausteinen.
4. Die beste Residual-Policy am echten Arm testen.

## 10. Reproduzieren

```bash
# lokal (Git Bash, Repo-Wurzel): Code auf den Server kopieren / Ergebnisse holen
bash nexarm-f3a/rl/slurm/sync_to_sztu.sh
bash nexarm-f3a/rl/slurm/sync_to_sztu.sh --pull

# Server (Login-Knoten): komplette Pipeline mit Abhängigkeiten
bash /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm/qk_submit_all.sh 300000
squeue -u $USER -o '%.12i %.14j %.2t %.10M %.12l %R'
grep -h 'eval success' /data/keckmarius/queens_kiss/logs/qk_{sac,residual}_*.log | tail
```

```powershell
# Abbildungen dieses Dokuments neu erzeugen (aus nexarm-f3a)
uv run --project plugin --no-sync --with matplotlib python simulation_data/06_queens_kiss_rl/make_figures.py
```

Jobs vom 16.12.:

| Job | Inhalt | Dauer |
|---|---|---|
| 322 | Smoke-Test auf der Debug-Partition | 149 s |
| 323 / 324 | Demos sammeln (SAC / Residual) | 3:23 / 2:05 min |
| 325_0–2 | Vision-BC | je etwa 2:10 min |
| 326_0–2 | Vision-SAC, 300k Schritte | je etwa 3:01 h |
| 327_0–2 | Residual-SAC, 300k Schritte | 3:02 / 3:10 / 3:01 h |
| 328 | Diagramme und GIFs | 41 s |

Alle Jobs liefen auf gpu0 (L20).

## Dateien in `06_queens_kiss_rl/`

| Datei | Inhalt |
|---|---|
| `qk_learning_curves.png` | Erfolg und Return, Mittelwert ± Standardabweichung über Seeds, mit BC-Linie |
| `qk_per_seed.png` | Erfolg und Phase 1 pro Seed |
| `qk_outcomes.png` | Ausgang der Evaluationsepisoden nach Phase |
| `qk_bc_curve_seed0.png` | BC-Lernkurve (Training und zurückgehaltene Episoden) |
| `qk_bc_vs_sac_seed0.gif`, `qk_bc_vs_residual_seed0.gif` | Episoden-Vergleiche nebeneinander |
| `qk_bc_vs_residual_keyframes.png`, `qk_bc_vs_sac_end.png` | Standbilder daraus für den Bericht |
| `data/` | `hist.json`, `args.json`, BC-Verlauf und -Evaluation, Evaluationen bei 0 und 300k Schritten pro Seed, Demo- und Screening-Zusammenfassungen, `qk_results.json` / `.md`, `qk_outcomes.json` |
| `make_figures.py` | erzeugt `qk_per_seed.png`, `qk_outcomes.png` und die Standbilder aus `data/` |
