# Queens Kiss · Testprotokoll am echten NexArm

Ziel: die im Simulator trainierten Policies aus Lauf V2 am echten Arm vergleichen (Kurs-Punkt 4: feinjustierte Policy am realen Roboter). Gemessen wird mit denselben Kriterien wie im Simulator, damit sich Sim und Realität direkt gegenüberstellen lassen.

**Verglichen werden** (Auswahl in Abschnitt 1, eingetragen am 17.12.):
- **Vision-BC:** vor dem RL;
- **Vision-Residual-SAC:** nach dem RL, 600k Schritte;
- **Vision-BC → Vision-SAC:** nach dem RL, Variante mit BC-Anker 0,5.

Jede Policy bekommt **10 Versuche**. Die Versuche laufen reihum: A, B, C, A, B, C … So verteilen sich Licht-, Akku- und Verschleißeffekte gleichmäßig auf die Methoden. Reicht die Zeit nur für zwei Policies, zuerst Residual und SAC testen.

## 1. Policies auswählen

1. ~~Ergebnisse holen~~ – erledigt am 17.12. Die finalen Policies sind im Repo unter `policies/queens_kiss_v2/`, mit Übersicht in der dortigen `README.md`. Die Checkpoints liegen nur auf dem Server. Zum Abholen nach `outputs/rl_v2/`:
   ```
   cd nexarm-f3a
   uv run --offline --project plugin --no-sync python simulation_data/07_queens_kiss_rl_v2/make_figures.py fetch
   ```
   Danach liegen auch alle Checkpoints unter `outputs/experiments/2026-12-17_qk_v2_vision_rl/qk_<methode>/seed<k>/ckpt/`.
2. Pro Methode den Seed mit der **höchsten frischen Nachevaluation** der finalen Policy nehmen. Die Werte stehen in `simulation_data/07_queens_kiss_rl_v2/data/qk_reeval.md`, Zeile „final“, Spalte „success per seed“.
   - Nicht nach dem besten Checkpoint auf den 50 festen Szenarien auswählen: Dieser Wert ist durch die Auswahl geschönt.
   - Wenn ein „best“-Checkpoint frisch deutlich besser abschneidet als „final“, darf stattdessen `ckpt/step_XXXXXX.pt` verwendet werden. Den Grund ins Protokoll schreiben.
3. Gewählte Dateien (Werte aus `qk_reeval.md` bzw. `qk_v2_results.md`; Phase 1 in Klammern):

| Methode | Datei | frische Nachevaluation im Sim |
|---|---|---|
| A: Vision-BC | `policies/queens_kiss_v2/qk_bc/seed2/policy.pt` | 60,5 % (Phase 1: 81 %) |
| B: Vision-Residual-SAC, 600k | `policies/queens_kiss_v2/qk_residual/seed4/policy.pt` | 76,0 % (Phase 1: 87 %) |
| C: Vision-BC → Vision-SAC, Anker 0,5 | `policies/queens_kiss_v2/ablation_sac_anchor05/seed1/policy.pt` | 86,0 % (Phase 1: 92 %) |
| Ersatz für C: Vision-BC → Vision-SAC, Hauptlauf | `policies/queens_kiss_v2/qk_sac/seed1/policy.pt` | 72,0 % (Phase 1: 83 %) |

   Warum diese Auswahl:
   - **Residual:** Der Seed mit 600k Schritten schlägt alle 300k-Seeds; die besten von diesen erreichen 66 und 62 %.
   - **SAC:** Die Anker-Variante war im Simulator die beste SAC-Variante.
   - **Auswahleffekt:** Der beste von drei Seeds ist leicht geschönt. Ehrlicher ist der Mittelwert über die Seeds (73 / 73 / 52 % für SAC-Anker-0,5 / Residual-600k / BC).

   Alle vier Dateien wurden am 17.12. mit `rl/qk_runtime.py` geladen und ausgeführt: Pläne mit 3 × 6 Befehlen, je Schritt etwa 10 ms auf der CPU. Die Residual-Policy wählt beim Start ihre Basisbahn selbst.

Die Policies brauchen die Aufgabendateien von V2 im Repo: `rl/qk_task.json` mit Horizont 334 und `rl/qk_tracks.npz` mit 75 Bahnen; beide sind seit Commit `0694827` im Repo. Ältere Policies aus V1 passen **nicht** zu diesen Dateien.

## 2. Aufbau (wie bei den Aufnahmen am 16.12.)

- **Figuren:**
  - weiße Dame (die gegriffene Figur) auf **d5**;
  - schwarzer König auf **e5**;
  - Unbeteiligte: weißer Turm auf **d2**, weißer König auf **g1**, schwarzer Bauer auf **g3**.
- **Ziel:** Die rote Kiste steht rechts neben dem Brett an derselben Stelle wie bei den Aufnahmen.
- **Markierungen:** Brett, Kiste und Figurenpositionen dezent markieren, zum Beispiel mit Bleistift oder Klebepunkten unter dem Brettrand. So steht nach jedem Versuch alles wieder gleich.
- **Licht:** wie bei den Aufnahmen, also gleiche Lampe und Vorhänge. Die Policy hat nie echte Bilder gesehen, deshalb ist das Licht der empfindlichste Punkt.
- **Kameras:**
  - Szene-Kamera auf DirectShow-Index 0, Handgelenk-Kamera auf Index 2; beides steht so in `config/inference.yaml`.
  - Mit `check-cameras.cmd` prüfen, dass beide Bilder kommen und die Szene-Kamera nicht verrutscht ist. Zum Vergleich dient das erste Bild einer Aufnahme aus `F:\queens kiss\nexarm_queenskiss_v1`.
- **Ports:** `_env.cmd` mit Follower COM24 und Leader COM25 prüfen. Der Leader wird nicht gebraucht.

## 3. Sicherheit

- Eine Person steht **während jedes Versuchs am Netzschalter** des Arms.
- Der Arbeitsbereich bleibt frei: keine Hände im Bereich, solange der Client läuft.
- Abbrechen: im Client-Fenster `Strg+C`, im Notfall Netzschalter.
- **Begrenzungen durch den Client:**
  - Er fährt nur im Bereich der Aufnahmen plus 5° (`config/joint_limits_qk.json`).
  - Er stoppt bei Sprüngen: über 15° beim ersten Befehl, über 10° zwischen zwei Befehlen.
  - Pro 0,1 s bewegt die Policy jedes Gelenk höchstens um `max_delta`.
- Vor dem ersten echten Versuch je Policy einen **Trockenlauf ohne Bewegung** machen (Abschnitt 4, Schritt 2).

## 4. Ablauf

**Fenster 1, Server mit der Policy** (läuft lokal auf der CPU, kein GPU-Server nötig):
```
cd nexarm-f3a
uv run --project plugin --with mujoco --with fastapi --with uvicorn --with opencv-python-headless python cloud/server.py --qk-policy policies/queens_kiss_v2/qk_residual/seed4/policy.pt
```
Warten, bis der Server fertig geladen hat: `http://127.0.0.1:8000/health` zeigt `"status": "ready"`. Für jede andere Policy den Server beenden und mit dem anderen Pfad neu starten.

**Fenster 2, Client.** Er fährt mit `--home` zuerst langsam mit 15°/s in die mittlere Startpose der Aufnahmen:

1. **Trockenlauf** (einmal pro Policy, keine Bewegung). Prüfen: keine Warnungen des Range-Guards, Pläne bleiben plausibel.
   ```
   7-inference-dryrun.cmd --task "Queens Kiss" --joint-limits config\joint_limits_qk.json --duration 45
   ```
2. **Versuch mit Bewegung**. Die Nummer im Ordnernamen hochzählen:
   ```
   8-inference-execute.cmd --task "Queens Kiss" --joint-limits config\joint_limits_qk.json --duration 45 --record-dir outputs\runs\qk_real_residual_01
   ```
   Eine Episode dauert in der Policy 334 Schritte, also 33,4 s. `--duration 45` lässt Spielraum für langsamere Zyklen.
3. **Nach jedem Versuch:**
   - Ergebnis in die Tabelle unten eintragen;
   - Figuren auf die Markierungen zurückstellen.

   Der Arm fährt beim nächsten Start selbst in die Startpose zurück.

Jeder Client-Start ist eine neue Episode: Der Server setzt die Policy beim ersten Plan zurück.

## 5. Bewertung pro Versuch

Die Kriterien sind dieselben wie im Simulator:

| Stufe | bestanden, wenn |
|---|---|
| Dame gegriffen | Die Dame wird angehoben und nicht sofort fallen gelassen. |
| König umgestoßen | Der König liegt, nachdem die Dame ihn getroffen hat. |
| **Phase 1** | Die Dame steht am Ende **aufrecht auf e5** (höchstens etwa drei Viertel Feld neben der Mitte), der König liegt. |
| König gegriffen | Der König wird vom Brett angehoben. |
| **Erfolg** | Phase 1 bestanden **und** der König liegt am Ende **in der Kiste**. |
| Unbeteiligte | Turm, König und Bauer stehen noch auf ihren Feldern und nicht umgekippt. |

**Ergebnistabelle** (ein Ausdruck pro Testtag):

| # | Policy | Dame gegriffen | König um | Phase 1 | König gegriffen | König in Kiste | Unbeteiligte ok | Abbruch durch Guard / Person | Bemerkung | Record-Ordner |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Residual | | | | | | | | | qk_real_residual_01 |
| 2 | BC | | | | | | | | | qk_real_bc_01 |
| 3 | Residual | | | | | | | | | |
| … | | | | | | | | | | |

Bei jedem Fehlschlag kurz notieren, **wo** es scheitert. Typisch sind:
- Griff daneben;
- Dame kippt beim Absetzen;
- König nicht gefunden;
- Wurf zu kurz oder zu weit;
- Pendeln oder Stillstand.

Daraus wird im Bericht die Fehleranalyse.

## 6. Auswertung

- Raten pro Policy: Phase 1, Erfolg und „König in Kiste, wenn Phase 1 bestanden“.
- **Gegenüberstellung Sim gegen Real:** frische Nachevaluation im Simulator neben die Rate am echten Arm. Der Abstand ist die Lücke zwischen Simulator und Realität.
- **Statistik ehrlich angeben:** 10 Versuche sind wenig.
  - Bei 5/10 reicht das 95-%-Konfidenzintervall von etwa 19 bis 81 %.
  - Unterschiede zwischen zwei Policies werden erst ab etwa 5–6 Treffern Abstand bei 10 Versuchen signifikant (Fisher-Test).
  - Wenn Zeit bleibt: 20 Versuche pro Policy.
- Einzelne Läufe nachsehen:
  ```
  uv run --offline --project plugin --no-sync python cloud/review_run.py outputs/runs/qk_real_residual_01
  ```
  Das Skript fasst den Lauf zusammen: Latenz pro Plan und eingefrorene Kamerabilder. Außerdem erstellt es ein Video (`review.mp4`) mit Szene- und Handgelenk-Kamera nebeneinander.

## 7. Was man erwarten sollte

- **Residual:** Phase 1 hat die besten Chancen, weil der Basisregler deine echten Bahnen nachfährt. Der Wurf hängt dagegen an den Kamerabildern, und die hat die Policy nur aus dem Simulator gesehen. Dort sind die meisten Fehlschläge zu erwarten.
- **BC und SAC:** Sie steuern alles aus den Bildern und trifft der Unterschied zwischen Simulator- und Kamerabildern deshalb schon in Phase 1.
- Die Simulator-Zahlen sind eine Obergrenze. Ein deutlich niedrigeres Ergebnis am Arm ist zu erwarten und mit der Bildlücke gut erklärbar.
