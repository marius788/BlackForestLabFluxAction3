# RL-Pipeline: Bauernzug mit Residual-SAC im MuJoCo-Zwilling

**Übergabe vom 15.12.2026** · [RL-Ideen, Messwerte, Fehleranalyse und nächste Experimente](RL_Ideen_und_Erkenntnisse.md)

Diese Anleitung beschreibt die implementierte Pipeline. Die Messwerte stammen vom Laptop
(Snapdragon X, x64-Emulation), sofern nicht anders markiert. Der ursprüngliche Kursplan
liegt lokal unter `../../Paper/RL_Plan.md`. Für den Einstieg reicht diese Anleitung.

## Die Idee in drei Sätzen

1. Ein **Basis-Controller** sucht für den befohlenen Zug (d2-d4, e2-e4, f2-f4) die echte Demo, deren
   Startpose der aktuellen Armpose am nächsten liegt, und fährt sie Schritt für Schritt nach
   (Trajektorien-Retrieval, eine nicht-parametrische Form von Behaviour Cloning).
2. **SAC** lernt eine kleine, begrenzte **Korrektur (Residual)**, die auf jeden Schritt des Basis-Controllers
   addiert wird (Residual Policy Learning, Silver et al. 2018; Johannink et al. 2019).
3. Trainiert wird im kalibrierten Zwilling mit **Domain Randomization**. Die Policy soll also robuster
   werden gegen das, was in der Realität schwankt: Bauernposition, Brettlage, Reibung, Masse, Latenz.

## Stand nach der Physikkorrektur

Nach jeder Änderung der Masse und Trägheit berechnet `mj_setConst` die Modellkonstanten neu.
In `outputs/rl/evaluation3.log` erreicht der reine Tracker damit **244/250 (97,6 %)**.
Die drei zuvor trainierten SAC-Modelle erreichen bei der erneuten Auswertung 94,8 %, 80,0 % und
80,8 %. Dieser Vergleich lief vor der neuen Begrenzung der Sollbahn. Ein Vorteil von RL ist offen.
Die früheren 72,8 % des Trackers enthielten numerische Fehler und eignen sich nicht als Referenz.

Die neue Datenversion 2 enthält zusätzlich eine begrenzte Sollbahn und geänderte Rewards.
`collect_demos.py` schreibt `outputs/rl/residual_demos_v2.npz`, der Modus `--no-dr` schreibt
`residual_demos_v2_nodr.npz`. Der erste randomisierte Puffer umfasst 60 Erfolge und 4 reguläre
Fehlversuche, insgesamt 14.720 Übergänge ohne Physikabbruch. `train_sac.py` prüft die Version,
Dimensionen, Episodenfolge, endliche Werte und plausible Bauernpositionen. Für SAC im Modus
`--mode bc` muss auch `demos.npz` mit der neuen Version von `make_demos.py` erzeugt werden.
Alte Gewichte lassen sich auswerten. Simulation und Laufzeit begrenzen dabei die Sollbahn nach
den aktuellen Regeln. Für einen Vergleich alle Modelle und `base` erneut auswerten.

## Frühere Versuche vor der Physikkorrektur

| Policy | Erfolg im Zwilling | Messung |
|---|---|---|
| Kleines MLP, Behaviour Cloning auf 64 Demos | **0 %** (auch ohne Randomization) | 20 Episoden, `rl/evaluate.py` |
| Basis-Controller (nächste Demo nachfahren) | **72,8 % ± 3,9 %** | 5 Seeds × 50 Episoden, mit Randomization |
| Zufällige Demo ab ihrer eigenen Startpose abspielen | 73,6 % ± 6,1 % (100 % ohne Randomization) | 5 × 50 bzw. 20 Episoden |

Diagnose für BC (siehe Verlauf in diesem Abschnitt):
- Das MLP greift den Bauern sogar und hebt ihn an. Es weicht aber schon nach 3 Schritten > 5° von der
  Demo-Bahn ab und findet nicht zurück (Compounding Error). Typisch: Es hebt den Bauern 6–7 cm hoch und
  setzt ihn danach falsch ab.
- Die Aufgabe verlangt Millimeter-Präzision im Gelenkraum. Test mit DART-Rauschen (Laskey et al. 2017):
  Schon 0,2 × Schrittweite Rauschen pro Schritt, also gut 2° an der Schulter, lässt **jedes** der
  6 getesteten Demo-Replays scheitern. 0,1 × Schrittweite bestehen noch 4 von 6. Die Fehler eines
  MLP aus 64 Demos sind größer.
- Der Tracker ist die Referenz für den zusätzlichen Nutzen der RL-Korrektur. Das BC-MLP bleibt
  ein separater Vergleich.

## Dateien

| Datei | Was sie tut |
|---|---|
| `common.py` | Pfade, Demo-/Eval-Episoden-IDs (Eval-IDs 40–45, 70–75, 83–89 werden nie Demos), Kurs-Code laden, schneller Demo-Loader |
| `move_checker.py` | Die 10 Erfolgsprüfungen von `cloud/check_pawn_replays.py` als Live-Checker pro Physikschritt (Regressionstest: identische Ergebnisse) |
| `pawn_env.py` | `PawnMoveEnv`: die RL-Umgebung mit Kurs-Schnittstelle (`reset`, `step` → `obs, r, done, info`) |
| `make_demos.py` | Leitet die Aufgabenparameter aus den 66 Demos ab (`pawn_task.json`), prüft jede Demo in der Physik, schreibt `outputs/rl/demos.npz` (für BC). Optional DART-Kopien |
| `base_policy.py` | Basis-Controller (`DemoTracker`) und Export der 64 bestandenen Demos nach `demo_tracks.npz` (danach kein Datensatz mehr nötig) |
| `residual_env.py` | `ResidualPawnEnv`: Basis + Residual, bietet dem Kurs-Code `scripted_action` an |
| `collect_demos.py` | Sammelt vollständige Episoden im Kursformat mit dem Basis-Controller und Rauschen 0,06 |
| `replay.py` | Verwirft numerisch ungültige Episoden und berechnet mit Lab 12 die n-Schritt-Returns |
| `agents.py` | Gauß-Policy, BC-Training, `SACAgent` nach Kurs-Rezept (+ Critic-Burn-in) |
| `train_bc.py` | BC-Baseline (Early Stopping auf zurückgehaltenen Demos) |
| `train_sac.py` | Lokale Trainingsschleife mit Lab-12-Replay und separater Validierung, Modus `residual` (Standard) oder `bc` |
| `evaluate.py` | Auswertung: N Episoden × Seeds parallel, identische Startbedingungen für alle Policies, CSV pro Episode + JSON-Zusammenfassung |
| `runtime.py` | Führt eine trainierte Policy außerhalb der Sim aus (für `cloud/server.py --rl-policy`), schreibt `config/joint_limits_rl.json` |
| `check_deployment.py` | Generalprobe: echte Client-Schleife + Server, der Zwilling spielt den Arm, danach die 10 Prüfungen |
| `pawn_task.json`, `demo_tracks.npz` | Erzeugte Aufgabenparameter und Demo-Bahnen (klein, gehören ins Repo) |

Ergebnisse landen in `outputs/rl/` (git-ignoriert).

## Reihenfolge der Befehle

Alle Befehle im Ordner `nexarm-f3a/`. Beim ersten Start [Plugin und MuJoCo-Arm einrichten](RL_Ideen_und_Erkenntnisse.md#5-so-lässt-sich-die-neue-messung-wiederholen).
Für `--policy base` und Residual-SAC sind die exportierten Bahnen im Repo enthalten.
Schritt 1 ist nur zum Neuerzeugen der Bahnen und des BC-Puffers nötig.
Den V2-Datensatz über `NEXARM_V2_SOURCE` und den Ordner mit `lab12_util.py` über
`LAB12_DIR` angeben. Für die reine Basismessung ist beides entbehrlich.

```powershell
# 1. Aufgabe ableiten + Demos prüfen (~6 min) und Demo-Bahnen exportieren
uv run --project plugin --with mujoco python rl/make_demos.py --copies 0
uv run --project plugin --with mujoco python rl/base_policy.py
# 2. Demo-Puffer für SAC sammeln
uv run --project plugin --with mujoco python rl/collect_demos.py
# 3. Baselines
uv run --project plugin --with mujoco --with matplotlib python rl/train_bc.py --seed 0
uv run --project plugin --with mujoco python rl/evaluate.py --policy base replay outputs/rl/bc/seed0/policy.pt
# 4. RL (für weitere Trainingsläufe --seed 1 und --seed 2)
uv run --project plugin --with mujoco python rl/train_sac.py --seed 0
# 5. Endmodell und Checkpoints mit je 5 × 50 Episoden auswerten
uv run --project plugin --with mujoco python rl/evaluate.py --policy outputs/rl/sac_v2/residual_seed0/policy.pt "outputs/rl/sac_v2/residual_seed0/ckpt/*.pt"
uv run --project plugin --with matplotlib python rl/plot_results.py
```

Für die Ablation ohne Randomisierung bei Schritt 2 und 4 jeweils `--no-dr` ergänzen.
Die Kurztests während des Trainings nutzen separate, feste Szenarien. Die Diagramme übernehmen
die tatsächliche Episodenzahl aus den JSON-Dateien und prüfen die Übereinstimmung der Seeds.

Die Tests laufen unter PowerShell mit
`uv run --project plugin --with mujoco --with pytest --with fastapi --with httpx --with uvicorn python -m pytest tests -k test_rl_ -q`.

## Das MDP

- **Schritt:** 10 Hz. Ein Schritt = 3 Simulator-Frames à 30 Hz = 51 Physikschritte.
  Episodenlänge 230 Schritte (längste Demo + 3 s).
- **Aktion (6):** Änderung des Gelenk-Sollwerts in Einheiten von `max_delta` (99,5-Perzentil der
  Demo-Schritte pro Gelenk). Die Sollwerte werden auf die Gelenkgrenzen des echten Clients
  (`config/joint_limits.json` ± 5°) begrenzt. Der echte Client prüft jeden Plan zusätzlich.
- **Residual** — Eine eigene Referenz verfolgt die gewählte Demo ab derselben Startpose ohne Korrekturen.
  Der korrigierte Sollwert bleibt pro Gelenk höchstens 0,5 · `max_delta` von dieser Referenz entfernt.
  Die Schrittgrenze gilt gleichzeitig. Die tatsächliche Gelenkposition kann dem Sollwert nachlaufen.
- **Beobachtung:** 23 Werte für den Actor: gemessene Gelenke (mit Latenz/Rauschen), Sollwerte,
  Start-/Zielfeld, Zeit und die Basis-Aktion. Das gibt es alles auch am echten Arm. Der Critic sieht
  zusätzlich 12 privilegierte Werte aus der Sim (Bauernposition relativ zum Greifer und zum Ziel,
  Neigung, Backenkontakte, gehalten/abgesetzt). Das ist ein **asymmetrischer Actor-Critic**
  (Pinto et al. 2018).
- **Reward** — Der Fortschritt bei Annäherung, Greifen, Anheben, Transport und Platzierung zählt
  als Differenz zum vorigen Schritt. Beim ersten Bestehen aller zehn Prüfungen gibt es einmalig
  +10. Bei einem gescheiterten Endzustand wird der Bonus wieder abgezogen. Kontakt mit einer
  anderen Figur kostet 5 je Schritt, verschobene Nachbarn oder Brettdurchdringung je 5 einmalig.
  Der gesamte Reward wird mit 0,1 skaliert.
- **Erfolg** = alle 10 Prüfungen aus `cloud/check_pawn_replays.py`: gegriffen, angehoben, losgelassen,
  auf dem Zielfeld, richtige Höhe, aufrecht, Nachbarn unberührt, keine Brettdurchdringung, kein
  ungewollter Kontakt. Das ist derselbe Maßstab, mit dem wir die echten Demos geprüft haben.
- **Domain Randomization:** Bauer ±3 mm, Brett ±3 mm, Reibung 0,6–1,2, Figurenmasse 0,67–1,33,
  Latenz der Gelenkmessung 0–2 Frames, Messrauschen 0,3°, Startpose ±2°. Die Startpose ist in 25 %
  der Fälle die Home-Pose, sonst eine echte Demo-Startpose des Zugs.

## SAC und Lab 12

Die Kursdateien bleiben unverändert. Die lokale Schleife verwendet `NStepReplayBuffer`,
`nstep_transitions` und `evaluate` aus Lab 12. Sie stellt erst nach dem Ende einer Episode
deren Übergänge zum Lernen bereit. Bei einem Solver-Abbruch wird die gesamte Episode verworfen.
Reguläre Fehlversuche bleiben erhalten. Am Zeitlimit bleibt der Folgewert aktiv.
Sobald mindestens ein Batch eigene Daten verfügbar ist, besteht jeder Batch zur Hälfte aus Demos.
Der Critic erhält 3000 Warm-up-Updates. Beide Q-Netze nutzen LayerNorm, die Entropie-Temperatur
wird automatisch mit Ziel-Entropie −6 angepasst.

Weitere Einstellungen
1. **Critic-Burn-in:** Die ersten 5000 Online-Updates lernt nur der Critic. Ohne das fiel der Actor im
   Rauchtest innerhalb von 600 Schritten von 60 % auf 13 % (und erholte sich danach wieder).
2. **Schneller Demo-Loader:** `collect_demos` aus dem Kurs liest pro Übergang `z["s"][i]` aus der
   komprimierten `.npz`. NumPy entpackt dabei jedes Mal das ganze Array: 15 Minuten Laden.
   `common.load_demo_cache` füllt dieselben Puffer in 3 s (Test: `tests/test_rl_demo_cache.py`, bitgleich).

## Rechenzeit (gemessen)

- Umgebung: ~21 Schritte/s pro Kern (nach Optimierung des Checkers; vorher 14).
- Residual-SAC, 1200 Schritte inkl. Updates und 4 Auswertungs-Episoden: 69 s.
- Auswertung 5 × 50 Episoden mit 5 Prozessen: ~6 min pro Policy.

## Einsatz am echten Arm

Die trainierte Policy läuft über den normalen Weg `cloud/server.py` → `cloud/client.py`, auf dem
Laptop-Prozessor. Eine GPU, eine Cloud oder ein SSH-Tunnel sind nicht nötig.

```powershell
# Terminal 1: Server mit der RL-Policy (Roboter-Frame, keine Bilder, ~1 ms pro Schritt)
uv run --project plugin --with mujoco --with fastapi --with uvicorn python cloud/server.py `
    --rl-policy outputs/rl/sac_v2/residual_seed0/policy.pt
# Terminal 2: Generalprobe mit dem Zwilling als Arm (echte Client-Schleife mit allen Guards)
uv run --project plugin --with mujoco python rl/check_deployment.py --move e2-e4 --episodes 3
# Terminal 2: echter Arm, erst ohne --execute (Trockenlauf), dann mit
python cloud/client.py --task "move the white pawn from e2 to e4" --config config/inference.yaml `
    --joint-limits config/joint_limits_rl.json --home --duration 60 --execute
```

So funktioniert es:
- `rl/runtime.py` (`PolicyRunner`) baut aus den gemessenen Gelenken dieselbe Beobachtung wie die Sim.
  `tests/test_rl_runtime.py` prüft über 25 Schritte, dass die Befehle bitgleich zur Sim sind,
  für Residual- und BC-Policies.
- Jeder Plan ist ein 10-Hz-Schritt, also 3 Befehle bei 30 Hz. Der Server merkt sich den Episodenzustand
  (Schrittzähler, Sollpose, gewählte Demo). Ein Request mit nur einem Frame, also der erste Plan des
  Clients, oder ein neuer Task startet eine neue Episode. Nach 230 Schritten hält er die Pose.
- Die Policy kennt nur `move the white pawn from {d2,e2,f2} to {d4,e4,f4}`. Andere Tasks beantwortet
  der Server mit HTTP 422.
- `config/joint_limits_rl.json` = `config/joint_limits.json` ohne die Markierung `converted_from`. Sonst
  verweigert der Client `--execute`, weil er einen SO-101-Frame-Server erwartet. Die RL-Policy ist aber
  im Roboter-Frame trainiert. Bereiche und Startpose sind identisch, die Datei wird mit
  `rl/runtime.py --write-client-limits` erzeugt.

Generalprobe (gemessen, Basis-Checkpoint `step_000000.pt`): ohne Randomisierung ab Home-Pose 3/3
erfolgreich (e2-e4). Mit Randomisierung 1/3 (d2-d4), darunter ein Abbruch durch den Sprung-Guard des
Clients: Der Arm drückte gegen das Brett, und die Schulter lag 18° hinter dem Befehl. Am echten Arm
hätte der Client genauso gestoppt. Mit Kamerabildern (`--render`) dauert eine Episode ~13 min statt 26 s
und war ebenfalls erfolgreich.

## Offene Punkte

- [ ] Mit dem neuen Replay-Puffer drei Trainingsläufe auswerten und mit `base` vergleichen.
- [ ] Ablationen: ohne Domain Randomization trainieren (`--no-dr`), ohne Burn-in, Robustheitskurve
      über den Bauernversatz (`evaluate.py --pawn-offset-mm 0 2 4 6`).
- [x] `cloud/server.py --rl-policy` (Klasse `RLStateModel`) und `config/joint_limits_rl.json`, siehe oben.
- [ ] Echter Arm: je 10 Versuche Basis, Basis + RL, FLUX (Video + Log).
      Zuerst eine echte Nullkorrektur für den Basisvergleich im Server vorsehen.
      `ckpt/step_000000.pt` kann schon kleine Korrekturen enthalten.
      Vorher pro Termin `rl/check_deployment.py` laufen lassen.
- [ ] Vor der Abgabe bei der Professorin klären: Regel 2.1(2) schließt Grasp/Relocate-Aufgaben aus.
