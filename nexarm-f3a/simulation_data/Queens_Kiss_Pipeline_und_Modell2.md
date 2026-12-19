# Queens Kiss · Pipeline, Modelle, Training und Umbau auf Modell 2

Stand 18.12.2026. Das Dokument beschreibt die heutige RL-Pipeline von den echten Daten bis zum Roboter, die Netze und das Training. Danach folgen das Problem, das wir mit dem Umbau lösen wollen, der neue Code für „Modell 2“ und die vorab festgelegten Erwartungen an den Nachtlauf.

- **Zahlen:** Jede Zahl stammt aus der genannten Datei.
- **Folgerungen:** Aussagen mit **(Folgerung)** sind aus dem Code oder aus Zahlen abgeleitet und nicht gemessen.
- **Code-Stand Modell 2:** [`rl/qk_phase2_env.py`](../rl/qk_phase2_env.py), [`rl/qk_phase2_train.py`](../rl/qk_phase2_train.py) und die zwei Slurm-Skripte sind noch nicht committet und werden parallel fertiggestellt. Beschrieben ist der Stand vom 18.12. abends.

## Kurzfassung

- **Aufgabe:** Phase 1 heißt Dame von d5 greifen, damit den König auf e5 umstoßen und die Dame aufrecht auf e5 abstellen. Phase 2 heißt den liegenden König aufnehmen und in die rote Kiste werfen. Eine Episode hat 334 Schritte bei 10 Hz.
- **Heute:** Ein einziges Vision-Netz lernt beide Phasen aus zwei 84 × 84-Bildern. Die echten Daten (95 Episoden, 93 genutzt) gehen nur als Gelenkbahnen für Phase 1 ein. Phase 2 kommt vollständig vom Simulationsexperten, weil der König im offenen Replay nie in der Kiste landet (0/93).
- **Ergebnis V2** (200 frische Szenarien je Seed): Vision-BC 51,7 %, Vision-SAC 65,5 %, Vision-Residual-SAC 60,6 %. Die Zusatzläufe erreichen 73,3 % (SAC mit Anker 0,5) und 73,0 % (Residual mit 600k Schritten).
- **Größtes Risiko am echten Arm:** Die Policy muss den weggerollten König in echten 84 × 84-Bildern finden. Echte Bilder hat sie nie gesehen.
- **Kernbeobachtung:** Mit der wahren Königspose aus dem Simulator schafft der geskriptete Griff mit Wurf Phase 2 etwa so oft wie die besten RL-Policies, nämlich rund 80 % gegen 82–85 % bei bestandener Phase 1. Phase 2 ist damit vor allem ein **Messproblem**.
- **Umbau:** Modell 1 (eine bestehende Policy) läuft bis zum Ablegen der Dame. Danach messen Brettkamera und OpenCV Griffpunkt und Längsachse des Königs. Modell 2 greift und wirft auf Basis dieser Messung: geskripteter Ablauf plus eine gelernte, begrenzte Korrektur (Residual-SAC ohne Bilder, 38 Eingaben).
- **Messfehler:** Den Kamerafehler bildet der Simulator als Zufallsfehler nach, mit σ bis 12 mm und bis 15°. Die Spanne gilt, bis der echte OpenCV-Fehler gemessen ist.
- **Nachtlauf:** Basis allein, 5 Residual-Seeds mit Messfehler und 3 Seeds ohne Messfehler als Ablation. Bewertet wird jeweils auf 200 frischen Szenarien bei 0, 5, 10 und 15 mm. Die Erwartungen H1–H5 stehen in Abschnitt 8 vorab fest.
- **Offen:** den echten OpenCV-Fehler messen, die Laufzeitumgebung für Modell 2 am Arm schreiben, die Kursregel „no throwing“ klären.

## 1. Die Aufgabe

Auf dem kalibrierten V3-Brett stehen fünf Figuren, daneben die rote Auffangkiste ([`Queens_Kiss_RL_2026-12-16.md`](Queens_Kiss_RL_2026-12-16.md), Abschnitt 1).

| Figur | Startfeld | Soll |
|---|---|---|
| Weiße Dame `w_queen_d1` | d5 | greifen, den König auf e5 umstoßen, aufrecht auf e5 abstellen |
| Schwarzer König `b_king_e8` | e5 | wird umgestoßen, danach aufgenommen und in die Kiste geworfen |
| Turm `w_rook_a1` (d2), König `w_king_e1` (g1), Bauer `b_pawn_g7` (g3) | – | dürfen nicht bewegt werden |

Der `QueensKissChecker` in [`rl/qk_env.py`](../rl/qk_env.py) prüft jeden Physikschritt. Am Episodenende zählen sieben Prüfungen:

| Prüfung | bestanden, wenn |
|---|---|
| `queen_grasp` | Die Dame liegt mindestens 30 ms zwischen beiden Backen und ist mindestens 10 mm angehoben. |
| `queen_lift` | Die Dame war mindestens 10 mm über dem Brett. |
| `king_toppled` | Der König war mehr als 42° gekippt oder mindestens 22 mm verschoben. |
| `queen_on_e5` | Die Dame steht seit mindestens 80 ms ruhig. Dabei steht sie höchstens 27 mm von der Mitte von e5 entfernt und ist höchstens 20° geneigt. Ihre Höhe weicht höchstens 5 mm ab, und der Arm berührt sie nicht. |
| `king_in_box` | Der König liegt mindestens 50 ms im Innenraum der Kiste, ohne Armkontakt. |
| `bystanders` | Keine Nachbarfigur ist 18 mm oder weiter verschoben oder mehr als 25° gekippt. |
| `board_penetration` | Keine Figur sinkt 5 mm oder tiefer ins Brett ein. |

- **Phase 1** ist bestanden, wenn `queen_grasp`, `king_toppled` und `queen_on_e5` erfüllt sind (`phase1_done()`).
- **Erfolg** heißt, dass alle sieben Prüfungen bestehen (`success()`). Phase 2 ist praktisch „König in die Kiste“, ohne dabei Phase 1 oder die Nachbarn zu zerstören.
- Gesteuert wird mit 10 Hz. Jeder Schritt wird auf 3 Physik-Frames mit 30 Hz interpoliert. Eine Episode hat **334 Schritte (33,4 s)** und endet nur durch dieses Zeitlimit ([`rl/qk_task.json`](../rl/qk_task.json)).

## 2. Die aktuelle Pipeline

```mermaid
flowchart TD
    A["95 echte Teleop-Episoden<br/>HF ma2435/nexarm_queenskiss_v1"] -->|"93 genutzt, Episoden 50 und 80 ausgelassen"| B["check_qk_replays.py<br/>offener Replay im MuJoCo-V3-Zwilling"]
    B --> C["qk_task.json<br/>Horizont 334, 10 Hz, Grenzen, max_delta"]
    B --> D["qk_tracks.npz<br/>75 Bahnen, die Phase 1 bestehen"]
    D -->|"Screening: 68 von 75"| E["Geskripteter Experte qk_expert.py<br/>Phase 1: Bahn nachfahren<br/>Phase 2: IK-Griff und Wurf mit wahrer Königspose"]
    C --> E
    E -->|"DR + DART 0,05"| F["Vision-Demos qk_collect_demos.py<br/>gespeichert nur Bilder + prop"]
    F --> G["Vision-BC"]
    G --> H["Vision-SAC mit BC-Anker"]
    F --> I["Vision-Residual-SAC<br/>Basis = echte Bahn"]
    G & H & I --> J["qk_evaluate.py<br/>50 feste Szenarien (7000), 200 frische (9000)"]
    J --> K["Auswahl je Methode<br/>policies/queens_kiss_v2/"]
    K --> L["Echter Arm<br/>cloud/server.py --qk-policy, qk_runtime.py"]
```

### 2.1 Echte Daten → Aufgabe und Bahnen

- **Datensatz:** 95 Teleoperations-Episoden aus zwei Serien (50 + 45), zusammengeführt mit `tools/build_qk_dataset.py`. Öffentlich als [`ma2435/nexarm_queenskiss_v1`](https://huggingface.co/datasets/ma2435/nexarm_queenskiss_v1), Tag `v3.0` ([`Queens_Kiss_RL_2026-12-16.md`](Queens_Kiss_RL_2026-12-16.md), Abschnitt 7).
- **Ausgelassen:** Episode 50 (8,5 s, unvollständig) und Episode 80 (45,5 s, zweiter Anlauf). Mit Episode 80 wäre der Horizont auf 480 Schritte gesprungen ([`Queens_Kiss_Training_V2.md`](Queens_Kiss_Training_V2.md), Abschnitt 2).
- **[`rl/check_qk_replays.py`](../rl/check_qk_replays.py)** leitet daraus `rl/qk_task.json`, `rl/qk_tracks.npz` und `config/joint_limits_qk.json` ab. Danach spielt es jede Episode blind mit 10 Hz im nominalen Zwilling ab.

| Größe | Wert | Quelle |
|---|---|---|
| Phase 1 im offenen Replay | 75 von 93 | `Queens_Kiss_Training_V2.md`, 2a |
| König im offenen Replay in der Kiste | 0 von 93 | ebd. |
| Bahnen in `qk_tracks.npz` | 75 | `qk_task.json`, `qk_tracks.npz` |
| Bahnen nach dem Experten-Screening | 68 von 75 (raus: 50, 63, 70–74) | `07_queens_kiss_rl_v2/data/qk_track_screen.json` |
| Horizont | 334 Schritte (längste Episode 30,9 s) | `qk_task.json`, `Queens_Kiss_Training_V2.md` A4 |
| `phase2_split_step` | 98 | `qk_task.json` |
| `max_delta` je Schritt | 6,15 / 13,63 / 19,69 / 24,97 / 13,46° und Greifer 42,98 (Skala 0–100) | `qk_task.json` |

Warum 18 Episoden Phase 1 nicht bestehen, steht in [`Queens_Kiss_Training_V2.md`](Queens_Kiss_Training_V2.md), Abschnitt 2a. Meist kippt die Dame beim Absetzen (7) oder in der Greiferhand (4), oder der Griff geht daneben (4). Der Bediener hat kleine Abweichungen per Auge ausgeglichen, der blinde Replay kann das nicht.

### 2.2 Geskripteter Experte

[`rl/qk_expert.py`](../rl/qk_expert.py), Klasse `QKScriptedExpert`. Der Experte darf den Simulator lesen. Gespeichert wird aber nur, was die Policy sieht.

- **Phase 1:** Er wählt die Bahn, deren Start der aktuellen Pose am nächsten liegt, und fährt sie nach. Das geht bis 4 Schritte nach dem Loslassen der Dame (`RELEASE_HOLD = 4`).
- **Phase 2**, in dieser Reihenfolge:
  1. 60 mm anheben, dann warten, bis der König langsamer als 0,01 m/s rollt, höchstens 15 Schritte.
  2. Griffpunkt (Mitte des Schafts) und Längsachse des Königs **direkt aus MuJoCo lesen** (`_king()`).
  3. Die Backen quer zur Achse drehen und per inverser Kinematik in drei Stufen absenken: +65 / +26 / +13 mm über der Auflagefläche.
  4. Schließen, auf 210 mm anheben.
  5. Ballistischer Wurf: Ausholpose `TOSS_WINDUP`, Schwung zu `TOSS_FOLLOW` mit `TOSS_SPEED = 0,58`, Öffnen mitten im Schwung.
- **Neu planen:** Wird der König vor dem Schließen um mehr als 8 mm angestoßen, plant der Experte den Abstieg neu (`MAX_REPLANS = 2`).
- **Abbruch**, wenn der König vom Tisch gefallen ist, weiter als 0,47 m entfernt liegt oder die IK mehr als 6 mm Fehler hat.

| Experte | Erfolg | Quelle |
|---|---|---|
| nominal, ohne Störungen, 68 Bahnen | 84 % (57/68) | `Queens_Kiss_Training_V2.md`, 2a |
| DR + DART 0,05, lokal ohne Bilder | 65 % (78/120) | ebd. |
| DR + DART 0,05, Vision-Demos (Server) | 64 % (120/187), Phase 1 80 % | `07_queens_kiss_rl_v2/data/qk_demos_vision.json` |

### 2.3 Demonstrationen

[`rl/qk_collect_demos.py`](../rl/qk_collect_demos.py) sammelt Episoden mit dem Experten unter Domain Randomization (Abschnitt 3.5) und DART-Rauschen 0,05:
- Ausgeführt wird die verrauschte Aktion; sie geht in den Replay des Critics.
- Gespeichert wird zusätzlich die rauschfreie Aktion `clean`; sie ist das BC-Label.
- Alle Episoden bleiben drin, auch Fehlschläge. Nur physikalisch instabile werden verworfen.

| Demo-Satz | Aktion | Episoden | erfolgreich | Phase 1 |
|---|---|---|---|---|
| `qk_demos_vision.npz` | Befehlsschritt | 187 | 120 (64 %) | 80 % |
| `qk_demos_residual.npz` | Residual, das den Expertenschritt nachbildet | 123 | 80 (65 %) | 84 % |

Quelle: `07_queens_kiss_rl_v2/data/qk_demos_*.json`. Gesammelt wurde, bis 120 bzw. 80 Erfolge erreicht waren ([`rl/slurm/qk_collect.sbatch`](../rl/slurm/qk_collect.sbatch)).

### 2.4 Training und Evaluation

- **Training:** [`rl/qk_train.py`](../rl/qk_train.py) mit den Modi `bc`, `sac` und `residual`. Details in Abschnitt 4.
- **Evaluation:** [`rl/qk_evaluate.py`](../rl/qk_evaluate.py). Szenario k läuft immer mit dem Zufallsstrom `[eval_seed, k]`. Startpose, DR, Latenz und Rauschen sind damit für alle Methoden und Checkpoints gleich. Die Policy handelt deterministisch (tanh(μ)).
  - Während des Trainings: alle 5000 Schritte auf **50 festen Szenarien** (Seed 7000), jeweils mit Checkpoint.
  - Am Ende: die finale und die beste Policy auf **200 frischen Szenarien** (Seed 9000). Dieser Seed wird nie für die Auswahl genutzt.

### 2.5 Server-Ablauf

- **Hardware:** `sztu-gpu`, Partition `gpu0` mit 7 L20.
- **Code hochladen:** [`rl/slurm/sync_to_sztu.sh`](../rl/slurm/sync_to_sztu.sh). Ergebnisse holt `--pull` zurück (`outputs/rl/qk_*`, ohne `.npz`).
- **Start:** [`rl/slurm/qk_submit_all.sh`](../rl/slurm/qk_submit_all.sh) auf dem Login-Knoten. Die Jobs hängen voneinander ab: Demos → BC ×3 → SAC ×3, parallel dazu Demos → Residual ×4 und ein fünfter Residual-Seed in einer zweiten Welle; danach Report-Jobs.
- **Je Trainingsjob:** [`rl/slurm/qk_train.sbatch`](../rl/slurm/qk_train.sbatch) trainiert und evaluiert am Ende frisch nach.
- **Dauer:** Ein Lauf mit 300k Schritten dauert etwa 3–3,5 h auf einer L20 ([`Queens_Kiss_Training_V2.md`](Queens_Kiss_Training_V2.md), Abschnitt 6).

### 2.6 Echter Arm

- **Server:** `cloud/server.py --qk-policy <policy.pt>` lädt die Policy, [`rl/qk_runtime.py`](../rl/qk_runtime.py) (`QKVisionPolicyRunner`) baut die Beobachtung wie im Simulator.
  - Bilder: die 640 × 480-Kamerabilder werden mit `cv2.INTER_AREA` auf 84 × 84 verkleinert.
  - prop: dieselbe Normierung wie im Simulator.
  - Ausgabe: jeder Schritt als drei 30-Hz-Befehle, etwa 10 ms pro Schritt auf der CPU.
- **Client-Grenzen:** Gelenkbereich der Aufnahmen + 5°. Der Client stoppt bei Sprüngen über 15° beim ersten Befehl und über 10° zwischen zwei Befehlen.
- **Protokoll:** 10 Versuche je Policy, reihum ([`Queens_Kiss_Robot_Test_Protocol.md`](Queens_Kiss_Robot_Test_Protocol.md)).

## 3. Die Modelle

### 3.1 Beobachtung

| Teil | Form | Inhalt |
|---|---|---|
| `img` | `uint8` (6, 84, 84) | Szenen- und Handgelenkkamera, gestapelt. Gerendert mit Fischauge, Farbmatrix und Tonkurve der echten Kameras (`FastFisheye84`) |
| `prop` | 13 Werte | gemessene Gelenke (6, mit Latenz und Rauschen), befohlene Gelenke (6), Zeit t/T (1); normiert mit Mitte und halber Spannweite des Befehlsbereichs |
| `prop` beim Residual | 19 Werte | zusätzlich die Basisaktion (6) |

Es gibt **keine** privilegierten Objektkoordinaten. Wo der König liegt, muss die Policy in den Bildern sehen ([`rl/qk_env.py`](../rl/qk_env.py), Kopfkommentar).

### 3.2 Netze

[`rl/qk_vision_models.py`](../rl/qk_vision_models.py), Aufbau wie in Lab 12 Vision:

| Netz | Aufbau |
|---|---|
| `Encoder` | 4 Faltungen mit je 32 Kanälen (Schrittweite 2/2/2/1), dann Linear auf 50, LayerNorm, tanh. Augmentierung: DrQ-`random_shift` mit Pad 4 |
| `PixelPolicy` | Encoder ++ prop → MLP 2 × 256 (ReLU) → μ und log σ (Start −2,4). Aktion: tanh(μ) bzw. tanh-Gauß beim Erkunden |
| Residual-Actor | `PixelPolicy` mit μ-Gewichten ±1e-3 und σ = 0,2: startet bei „keine Korrektur“ |
| `PixelQ` | eigener Encoder (beim Start vom Actor kopiert), 2 Q-Köpfe mit je 2 × 256 und LayerNorm (RLPD) |
| `PixelReplay` | komplett auf der GPU; ganze Episoden; n-Schritt-Returns beim Sampeln; kein Done-Flag am Zeitlimit |

### 3.3 Aktion

- Die Aktion besteht aus 6 Werten in [−1, 1].
- Der Befehl wird um `a · max_delta` verschoben und auf `cmd_low … cmd_high` begrenzt ([`rl/qk_env.py`](../rl/qk_env.py), `step`). Die Werte von `max_delta` stehen in Abschnitt 2.1.
- Beim Residual ist die Aktion die Korrektur auf die Basisaktion (Abschnitt 3.6).

### 3.4 Belohnung

`QueensKissEnv.step` in [`rl/qk_env.py`](../rl/qk_env.py), am Ende mit 0,1 skaliert:

- **Formung:** 3 · (Φ_t − Φ_t−1) mit dem gestuften Potenzial `_potential()`.
  - Solange Phase 1 offen ist, ergibt sich Φ als Summe aus:
    - Annähern an die Dame (bis 0,8);
    - Berühren (0,25 je Backe);
    - Anheben (bis 1,0);
    - Tragen nach e5 (bis 1,2);
    - Bonus „König umgestoßen“ (1,2);
    - Bonus „Dame steht“ (0,8).
  - Nach Phase 1: Sockel 4,5 plus:
    - Annähern an den König (bis 0,9);
    - Berühren (0,3 je Backe);
    - Anheben (bis 1,2 über 80 mm);
    - Tragen zur Kiste (bis 1,4).
    
    Liegt der König in der Kiste, ist Φ = 8,5.
- **Erfolg:** +10 einmalig, danach +1,5 pro Schritt, solange der Erfolg gehalten wird.
- **Strafen:**
  - −2 pro Schritt mit Kontakt zu einer Nachbarfigur;
  - −5 einmalig, wenn eine Nachbarfigur verschoben ist oder umfällt;
  - −5 einmalig bei Brettdurchdringung;
  - −5 bei instabiler Physik;
  - −10, wenn der Erfolg bis zum Ende wieder verloren geht.

### 3.5 Domain Randomization

`DEFAULT_QK_DR` in [`rl/qk_env.py`](../rl/qk_env.py), gilt bei Training und Evaluation:

| Größe | Bereich |
|---|---|
| Versatz Dame / König | je ±2,5 mm |
| Versatz Brett | ±2 mm |
| Reibung | × 0,7–1,2 |
| Masse der Figuren | × 0,8–1,2 in V1/V2; **seit Commit `af2be6e` (18.12.) × 0,95–1,05** |
| Beobachtungslatenz | 0–2 Frames |
| Gelenkrauschen / Startrauschen | 0,3° / 1,5° |
| Helligkeit | ±6 % |
| Rolldämpfung des Königs | 3e-6 bis 8e-6 N·m·s/rad, log-gleichverteilt |
| Startpose | Home-Pose mit 30 %, sonst eine der 93 echten Startposen |

Derselbe Commit setzt die Königsmasse auf den gemessenen Wert von 11,3 g; vorher waren es 12 g (`config/sim_camera_detail.json`). **Der Nachtlauf für Modell 2 läuft damit auf einer leicht anderen Physik als V2.** Absolute Zahlen sind deshalb nur bedingt mit V2 vergleichbar (Folgerung).

### 3.6 Residual-Bänder

[`rl/qk_residual_env.py`](../rl/qk_residual_env.py), `QKResidualController`. Die Bänder sind in Einheiten von `max_delta` angegeben, gemessen um die Referenzbahn ohne Korrektur.

| Phase | Basisaktion | Schrittskala | Band |
|---|---|---|---|
| 1, t < split | Rückkopplung auf die echte Bahn | 0,5 | ±1,5 |
| 2, t ≥ split | eigener Schritt der Referenz (Vorsteuerung) | 1,0 | ±8, danach Befehlsbereich |

- **split** ist pro Bahn der Loslass-Schritt der Dame + 5.
- **Warum das breite Band in Phase 2:** Der König rollt jedes Mal woandershin, bis zu ±25° `shoulder_pan` weg.
- **Basis allein:** Sie schafft 0 % Erfolg bei 94 % Phase 1 ([`Queens_Kiss_Training_V2.md`](Queens_Kiss_Training_V2.md), H5).

## 4. Das Training

### 4.1 Rezept (Lauf V2)

Lab-12-Rezept mit RLPD-Details. Die Werte stehen in [`rl/qk_train.py`](../rl/qk_train.py) und [`rl/slurm/qk_submit_all.sh`](../rl/slurm/qk_submit_all.sh).

| | Vision-BC | Vision-BC → Vision-SAC | Vision-Residual-SAC |
|---|---|---|---|
| Start | zufällig | Actor = BC-Policy desselben Seeds | μ ≈ 0, σ = 0,2 |
| Daten | erfolgreiche Episoden aus `qk_demos_vision.npz`, 10 % zurückgehalten | `qk_demos_vision.npz` (alle) + online | `qk_demos_residual.npz` + online |
| Länge | 20 000 Gradientenschritte, Early Stopping auf zurückgehaltenen Episoden | 300k Umgebungsschritte | 300k (Zusatz: 600k) |
| Batch | 256 | 256, halb Demos, halb online | wie SAC |
| Lernraten | 1e-3 mit Cosinus-Abfall | Actor 1e-4, Critic 3e-4, α 3e-4, τ 0,005 | wie SAC |
| n-Schritt / γ | – | 3 / 0,99, kein Done-Flag am Zeitlimit | wie SAC |
| Critic-Einlauf | – | 3000 Updates nur auf Demos, dann 20 000 Online-Updates mit eingefrorenem Actor | 3000 / 4000 |
| Start-α | – | 0,01 | 0,1 |
| BC-Anker | – | Gewicht 1,0 → 0,1 über 100k Schritte (Ablation: 1,0 → 0,5) | keiner |
| Seeds | 3 | 3 + 3 (Ablation) | 7: Seeds 0–3 mit 300k, Seeds 4–6 bis 600k |

- **BC-Anker** (Absturzschutz nach TD3+BC): Zum Actor-Loss kommt w · max(1, mean|Q|) · ‖tanh(μ) − a_clean‖². Der Term wirkt nur auf die Demo-Hälfte des Batches und dort nur auf Frames erfolgreicher Demos ([`rl/qk_vision_models.py`](../rl/qk_vision_models.py), `VisionSAC.update`).
- **Instabile Episoden** werden vor dem Einfügen in den Replay verworfen.

### 4.2 Was sich von V1 zu V2 geändert hat

Kurzfassung von [`Queens_Kiss_Training_V2.md`](Queens_Kiss_Training_V2.md), Abschnitt 2:

| | V1 (16.12.) | V2 (17.12.) |
|---|---|---|
| Physik | vor der Kalibrierung | Stand `607f71b`: Wände mit Kollision, richtige Skalierung von Dame und König, Brettreibung 0,4, Drehachsen-Versatz |
| Experte | König über der Kiste fallen lassen | ballistischer Wurf; mit DR + DART 64 % statt 51 % |
| Echte Daten | 50 Episoden, 20 nutzbare Bahnen | 95 Episoden, 68 nutzbare Bahnen |
| Horizont | 273 | 334 |
| Vision-SAC | ohne Schutz, brach auf 0 % ein | mit BC-Anker, längerer Critic-Einlaufphase, α = 0,01 |
| Evaluation | nur 50 feste Szenarien | zusätzlich 200 frische Szenarien |

### 4.3 Ergebnisse

Frische Nachevaluation: 200 neue Szenarien je Seed (Seed 9000), finale Policies, Episoden über die Seeds zusammengefasst ([`Queens_Kiss_Training_V2.md`](Queens_Kiss_Training_V2.md), Abschnitt 7):

| Methode | Seeds | Erfolg | Mittel ± Std. über Seeds | vs. Vision-BC |
|---|---|---|---|---|
| Vision-BC | 3 | **51,7 %** (310/600) | 52 ± 7 % | – |
| Vision-BC → Vision-SAC (Anker 1,0 → 0,1) | 3 | **65,5 %** (393/600) | 66 ± 5 % | z = 4,9, p < 0,001 |
| Vision-Residual-SAC, 300k | 7 | **60,6 %** (849/1400) | 61 ± 4 % | z = 3,7, p < 0,001 |
| *Zusatz:* SAC, Anker 1,0 → 0,5 | 3 | **73,3 %** (440/600) | 73 ± 10 % | z = 7,8, p < 0,001 |
| *Zusatz:* Residual, 600k (Seeds 4–6) | 3 | **73,0 %** (438/600) | 73 ± 3 % | z = 7,6, p < 0,001 |

- **Hypothesen von V2:** H1, H2 und H6 sind eingetreten. H3, H4 und H7 sind nicht eingetreten, H5 knapp nicht (Tabelle in [`07_queens_kiss_rl_v2/qk_v2_results.md`](07_queens_kiss_rl_v2/qk_v2_results.md)).
- **SAC-Einbruch:** SAC brach ein, sobald das Anker-Gewicht unter etwa 0,3 fiel, und erholte sich bis 300k. Die Ablation mit Anker 0,5 brach nicht ein.
- **Residual:** Es gelingt bis etwa 80k kein Wurf; danach steigt die Kurve stetig. Mit 600k statt 300k verbessern sich dieselben Seeds von 62 auf 73 %.

### 4.4 Wo es scheitert

Erste verfehlte Stufe je Episode, als Anteil aller frischen Episoden ([`Queens_Kiss_Training_V2.md`](Queens_Kiss_Training_V2.md), Abschnitt 7, Punkt 5):

| Fehlerart | BC | SAC (0,1) | SAC (0,5) | Residual 300k | Residual 600k |
|---|---|---|---|---|---|
| Dame nicht gegriffen | 10 % | 4 % | 3 % | 4 % | 3 % |
| Dame kippt auf e5 | 1 % | 2 % | 1 % | 4 % | 4 % |
| Dame neben e5 (> 27 mm) | 4 % | 7 % | 7 % | 9 % | 7 % |
| König nicht aufgenommen (≤ 5 cm angehoben) | **23 %** | 4 % | 2 % | 8 % | 3 % |
| König aufgenommen, Kiste verfehlt | 8 % | 17 % | 13 % | 15 % | 9 % |
| Sonstiges | 1 % | 0 % | 1 % | 0 % | 0 % |
| **Fehlschläge gesamt** | **48 %** | **34 %** | **27 %** | **39 %** | **27 %** |

- **Größter Gewinn durch RL:** Der König wird aufgenommen. BC lässt ihn in 23 % der Episoden liegen.
- **Treffsicherheit des Wurfs:** RL ändert sie kaum. Ist der König aufgenommen, landet er in 80–89 % der Fälle in der Kiste.

### 4.5 Gewählte Policies für den Roboter

Gewählt wurde pro Methode der Seed mit der besten frischen Nachevaluation ([`Queens_Kiss_Robot_Test_Protocol.md`](Queens_Kiss_Robot_Test_Protocol.md), Abschnitt 1; [`policies/queens_kiss_v2/README.md`](../policies/queens_kiss_v2/README.md)):

| Slot | Policy | Datei | frisch im Simulator (Phase 1) |
|---|---|---|---|
| A | Vision-BC, Seed 2 | `policies/queens_kiss_v2/qk_bc/seed2/policy.pt` | 60,5 % (81 %) |
| B | Residual 600k, Seed 4 | `policies/queens_kiss_v2/qk_residual/seed4/policy.pt` | 76,0 % (87 %) |
| C | SAC-Anker 0,5, Seed 1 | `policies/queens_kiss_v2/ablation_sac_anchor05/seed1/policy.pt` | 86,0 % (92 %) |
| Ersatz C | SAC-Hauptlauf, Seed 1 | `policies/queens_kiss_v2/qk_sac/seed1/policy.pt` | 72,0 % (83 %) |

## 5. Warum ein Datensatz und nicht zwei Phasen?

Die Pipeline ist in zwei Phasen gedacht, der Datensatz aber nicht geteilt. Dafür gibt es sechs Gründe. Alle sind **(Folgerung)** aus Code und Dokumenten; aufgeschrieben wurde die Entscheidung nirgends.

1. **Die echten Daten tragen nur Phase 1.** Sie gehen ausschließlich als Gelenkbahnen ein. Bilder und Aktionen der echten Episoden fließen nicht ins Training ([`Queens_Kiss_RL_2026-12-16.md`](Queens_Kiss_RL_2026-12-16.md), Abschnitt 7). Der Experte verlässt die Bahn 4 Schritte nach dem Loslassen der Dame. Was der Bediener danach getan hat, nutzt die Pipeline gar nicht.
2. **Echte Phase-2-Befehle passen nie.** Im offenen Replay landet der König in 0 von 93 Episoden in der Kiste, weil er jedes Mal woandershin rollt. Phase-2-Daten müssen deshalb im geschlossenen Regelkreis entstehen, also vom Simulationsexperten.
3. **Die Phasengrenze ist berechenbar.** `QKTracks._release_step` findet sie im Greifersignal: Der Greifer schließt sich (≥ 45), und frühestens 5 Schritte danach öffnet er sich wieder (< 40). Eine getrennte Aufnahme ist dafür nicht nötig.
   - Global steht die Grenze als `phase2_split_step = 98` in `qk_task.json`.
   - Pro Bahn liegt sie im Median bei Schritt 106. Das ist eine eigene Auswertung von `qk_tracks.npz` über die 68 Bahnen.
4. **Ein Netz lernt den Übergang selbst.** Die Vision-Policy erkennt am Bild, dass die Dame steht, und wechselt das Verhalten. Zwei Netze bräuchten einen Umschalter. Am echten Arm braucht der eine robuste Erkennung „Dame losgelassen“.
5. **Der Simulator konnte nicht direkt in Phase 2 starten.** Wo der König liegt, ergibt sich erst aus dem Umstoßen. Einen Reset in den Zustand „König liegt, Dame auf e5“ gab es nicht. `Phase2Env` (Abschnitt 7) löst das, indem `reset()` Phase 1 jedes Mal nachspielt.
6. **Kursrezept.** Der Kurs verlangt eine BC-Policy, die mit RL feinjustiert wird (Bewertungspunkt 3, [`Course_Project_Introduction_and_Grading.docx`](../../Paper/Course_Project_Introduction_and_Grading.docx)). Ein durchgehendes Netz passt dazu direkt.

**Nachteil:** Jede Übungsepisode für Phase 2 kostet zuerst Phase 1.
- Bis zur Übergabe vergeht knapp ein Drittel der 334 Schritte (Median 106).
- Scheitert Phase 1, gibt es aus dieser Episode keine Phase-2-Erfahrung. Das betrifft 11–17 % der Episoden der RL-Policies (Tabelle 4.4).

## 6. Das Problem, das wir lösen wollen

### 6.1 Die Lücke am echten Arm

Am echten Arm muss die 84 × 84-Vision-Policy den weggerollten König in **echten** Bildern finden. Sie hat nur gerenderte Bilder gesehen.
- Das Testprotokoll nennt den Wurf deshalb als Stelle, an der die meisten Fehlschläge zu erwarten sind ([`Queens_Kiss_Robot_Test_Protocol.md`](Queens_Kiss_Robot_Test_Protocol.md), Abschnitt 7).
- In Phase 1 hilft der Residual-Policy die echte Bahn als Basis. In Phase 2 hat sie nur die Bilder.

### 6.2 Kernbeobachtung: Mit guten Koordinaten ist Phase 2 gelöst

Die Spalte rechts ist Erfolg geteilt durch die Phase-1-Quote, also näherungsweise der Phase-2-Erfolg bei bestandener Phase 1 **(Folgerung, eigene Rechnung)**. Die Phase-1-Quote ist 1 minus die drei Dame-Fehlerarten aus `07_queens_kiss_rl_v2/data/qk_v2_failure_modes.json`.

| Wer greift den König | Königspose aus | Erfolg | Phase 1 | Erfolg bei bestandener Phase 1 |
|---|---|---|---|---|
| Experte, nominal | MuJoCo (wahr) | 84 % | Screening 68/68 | ≈ 84 % |
| Experte, DR + DART 0,05 (Vision-Demos) | MuJoCo (wahr) | 64 % | 80 % | **≈ 81 %** |
| Experte, DR + DART 0,05 (Residual-Demos) | MuJoCo (wahr) | 65 % | 84 % | ≈ 78 % |
| Vision-BC | Bilder | 51,7 % | 84,0 % | ≈ 62 % |
| Vision-SAC (0,1) | Bilder | 65,5 % | 86,7 % | ≈ 76 % |
| Residual 300k | Bilder | 60,6 % | 83,1 % | ≈ 73 % |
| SAC-Anker 0,5 | Bilder | 73,3 % | 89,2 % | **≈ 82 %** |
| Residual 600k | Bilder | 73,0 % | 85,7 % | **≈ 85 %** |

- **Ergebnis:** Der geskriptete IK-Griff mit Wurf schafft mit der wahren Königspose Phase 2 etwa so oft wie die besten RL-Policies nach 300k–600k Schritten aus Bildern. Der Experte ist dabei sogar mit DART-Rauschen 0,05 auf jedem Schritt belastet.
- **Folgerung:** Phase 2 ist vor allem ein **Messproblem** (wo liegt der König?) und weniger ein Regelproblem.
- **Messung am Arm:** Eine feste Brettkamera mit OpenCV lässt sich am echten Aufbau prüfen und kalibrieren. Bei einer Pixel-Policy ist das nicht möglich.

### 6.3 Plan für die Brettkamera

Grundlage ist [`Queens_Kiss_OpenCV.md`](Queens_Kiss_OpenCV.md). Die Kürzel A1–A3 und D1–D3 sind in diesem Dokument eingeführt; die Inhalte stammen von dort.

**Erkennen:**

| Option | Idee | Stand |
|---|---|---|
| A1 Farbringe | zwei schmale, verschiedenfarbige Ringe um Fuß und Hals, außerhalb der Greiffläche; OpenCV trennt sie im HSV-Raum und liefert zwei Zentren | nur, falls Markierungen erlaubt sind; nicht getestet |
| A2 Keypoint-Modell | kleines Modell markiert Fuß, Schaft und Krone; Trainingsbilder auch mit Verdeckung, stehender Figur, leerem Brett | nicht begonnen |
| A3 Differenzbild | [`tools/qk_scene_probe.py`](../tools/qk_scene_probe.py) vergleicht mit einem Referenzfoto ohne König, grenzt das Brett über die inneren 7 × 7 Gitterpunkte ein und sucht neue dunkle Konturen | Probe am 17.12. mit dem schwarzen König (15 Fotos, 8 Clips à 100 Bilder) |

Gemessene Probleme von A3 ([`Queens_Kiss_OpenCV.md`](Queens_Kiss_OpenCV.md)):
- **Schatten:** Die Konturmitte liegt bei (385, 356) px, die Schaftmitte bei (385, 346) px. Rund 10 px Versatz entstehen, weil die Kontur Schatten enthält.
- **Achse:** Am Ende von Clip 05 schwankt die Mitte über 0,496 s um höchstens 2,2 px, die Achse um 6,9°. In Clip 03 ist die Mitte stabil, die Achse schwankt aber um 21,8°.
- **Fehlalarme und Grenzen:**
  - Foto 12: Auch der stehende König liefert eine längliche Kontur.
  - Fotos 9 und 10: Die Kontur berührt den Rand des Suchbereichs.
  - Probe mit heller Figur: Der Arm verdeckt die Figur (Bild 400), und es entstehen zwei längliche Bereiche (Bild 419).
- **Genauigkeit am Greifer:** offen.

**Umrechnen** von Pixeln in Roboterkoordinaten:
1. **Einmal pro Aufbau:** Kamera entzerren und eine Homographie von den Brettlinien auf das 36-mm-Raster schätzen.
   - Beispiel: 49 Gitterpunkte, `findHomography` mit RANSAC, 47 passende Punkte.
   - Die Zuordnung a–h / 1–8 muss stimmen.
   - Brett und Armbasis über mehrere Punkte einmessen und mit zurückgehaltenen Punkten prüfen.
2. **Höhenkorrektur:** Fuß- und Halspunkt auf die passende Höhe über dem Brett projizieren. Die schräge Kamera erzeugt sonst einen seitlichen Versatz.
3. **Pro Griff:** Griffpunkt `(x, y, z)` und Schließrichtung `(−b, a)` zur Schaftachse `(a, b)` bestimmen. Die IK rechnet mit der gemessenen Gelenkstellung als Startwert.

**Prüfen vor dem Griff:**
- Nur frische, unterschiedliche Bilder auswerten. Startwert: 5 Bilder über mindestens 0,3 s mit stabiler Position und Achse.
- Vor dem Schließen mit der Handkamera prüfen, ob der Schaft zwischen den Backen liegt.
- Nach dem Anheben prüfen, ob die Figur mitgekommen ist.
- Bei Verdeckung, zu großem Fehler oder unerreichbarer Ausrichtung verwerfen und neu beobachten.

**Wer greift und wirft:**

| Option | Ablauf | Einschätzung in `Queens_Kiss_OpenCV.md` |
|---|---|---|
| D1 | eigener Regler greift; separat getestete Wurfbewegung (`windup`, `swing`, `release`) | für den ersten Versuch, kein Training nötig |
| D2 | wie D1, dazu lernt eine kleine Policy ab der Ausholpose Korrekturen | erst, wenn die Trefferquote stark von der Lage im Greifer abhängt |
| D3 | die bisherige Vision-Policy setzt nach einem externen Griff fort | startet keinen verlässlichen Wurf, weil der Arm weit vom erwarteten Zustand ist |

Modell 2 (Abschnitt 7) nimmt D1 als Basis. Die gelernte Korrektur wirkt dabei über die ganze Phase 2 und nicht erst ab der Ausholpose. Es ist also eine Erweiterung von D2.

## 7. Der Umbau: Modell 1 → Kamera → Modell 2

```mermaid
flowchart LR
    M1["Modell 1<br/>bestehende V2-Policy<br/>Dame greifen, König umstoßen,<br/>Dame auf e5"] -->|"Dame losgelassen"| CAM["Brettkamera + OpenCV<br/>Griffpunkt x, y und Längsachse,<br/>einmal, wenn der König ruht"]
    CAM --> M2["Modell 2<br/>geskripteter Griff und Wurf auf der gemessenen Pose<br/>+ Residual-SAC, 38 Eingaben, keine Bilder"]
    M2 --> BOX["König in der roten Kiste"]
```

**Im Simulator** ist Modell 1 der Bahn-Replay des Experten mit DART 0,03. Die „Kamera“ liefert die wahre Pose plus einen Zufallsfehler. **Modell 1 bleibt unverändert**; trainiert wird nur Modell 2.

### 7.1 Umgebung `Phase2Env`

[`rl/qk_phase2_env.py`](../rl/qk_phase2_env.py)

- **`reset()`:** spielt Phase 1 mit dem Bahn-Replay (`PHASE1_NOISE = 0.03`) bis zur Übergabe.
  - Übergabe ist der Loslass-Schritt + `RELEASE_HOLD` + 1.
  - Besteht Phase 1 nicht, wird bis zu 5-mal neu gestartet (`max_phase1_tries = 5`). Scheitern alle 5 Versuche, läuft die Episode trotzdem weiter. Sie endet dann praktisch immer als Fehlschlag (Folgerung) und wird als `phase1_handover = False` protokolliert.
  - Danach wird der Messfehler gezogen, an einer Stelle des Zufallsstroms, die nicht von der Policy abhängt.
- **`step(residual)`:** Der ausgeführte Schritt ist `clip(base + RES_SCALE · r, −1, 1)`. Danach rechnet die Basis den nächsten Schritt.
- **Episodenende:** wie bisher bei Schritt 334. Phase 2 dauert im Median etwa 228 Schritte (eigene Rechnung: 334 − 106).
- Domain Randomization wie in Abschnitt 3.5. Bilder werden nicht gerendert (`render_images=False`).

### 7.2 Messfehler-Modell `KingMeasurementNoise`

Der Fehler wird **einmal pro Episode** gezogen:
- **Griffpunkt:** Gaußscher Versatz je Achse x und y.
- **Längsachse:** Gaußsche Drehung um die Hochachse.
- **Training:** Die Standardabweichungen selbst werden pro Episode gezogen: σ_pos ~ U(0, 12 mm), σ_Winkel ~ U(0, 15°). Eine Policy deckt so die ganze Spanne ab, solange der echte OpenCV-Fehler unbekannt ist.
- **Evaluation:** Feste Stufen über `KingMeasurementNoise.fixed()`.
- **Startwert 12 mm:** Die Einzelfoto-Probe lag rund 10 px (≈ 1 cm am Brett) neben der Schaftmitte (Kommentar im Code).
- **Höhe z:** Sie wird nicht verfälscht. Ob der König auf dem Brett oder auf dem Tisch liegt, entscheidet weiter die wahre Höhe.

### 7.3 Basisregler `QKPhase2Base`

Unterklasse von `QKScriptedExpert`. Es ist derselbe Griff mit Wurf wie in Abschnitt 2.2, mit drei Unterschieden:

1. **Geplant wird auf der gemessenen Pose.** `_plan_king()` nimmt die wahre Pose genau einmal, addiert den Fehler und speichert das als `measured`. Ab dann liefert `_king()` nur noch die Messung.
2. **Kein Neuplanen im Abstieg** (`MAX_REPLANS = 0`). Am echten Arm verdeckt der Arm beim Absenken den König vor der Brettkamera.
3. **Warten auf Stillstand:** Vor der Messung nutzt die Basis die wahre Pose nur, um zu warten, bis der König stillliegt. Am Arm übernimmt das die Stabilitätsprüfung der Kamera (mindestens 0,3 s stabil).

`stage()` meldet die aktuelle Stufe: `lift`, `down0–2`, `close`, `lift_king`, `windup`, `swing`, `release`, `hold` oder `abort`.

### 7.4 Beobachtung: Actor 38 Werte, Critic + 12

Asymmetrischer Actor-Critic: Der Actor sieht nur, was es auch am echten Arm gibt. Der Critic sieht zusätzlich Simulatorwissen.

| Teil | Werte | Inhalt |
|---|---|---|
| Actor | 12 | gemessene Gelenke (6) und letzter Befehl (6), normiert wie in `QueensKissEnv` |
| | 1 | Fortschritt in Phase 2: (t − t_Übergabe) / (334 − t_Übergabe) |
| | 1 | Messung vorhanden (0/1) |
| | 2 | gemessener Griffpunkt x, y im Roboterrahmen / 0,3 m |
| | 2 | gemessene Achse als (cos 2a, sin 2a); die Backen sind symmetrisch |
| | 3 | gemessener Griffpunkt − Greifer-Mittelpunkt, × 10, auf ±3 begrenzt |
| | 6 | Basisaktion |
| | 11 | Basis-Stufe, One-Hot |
| **Critic zusätzlich** | 3 | wahrer König − Greifer |
| | 2 | wahre Achse |
| | 2 | Kontakt linke / rechte Backe |
| | 1 | Höhe des Königs |
| | 1 | König in der Kiste |
| | 2 | König − Kistenmitte |
| | 1 | Dame steht |

Ein lokaler Kontrolllauf bestätigt die Größen: Beobachtung 50 Werte = 38 + 12.

**Wichtig (Folgerung):** Der Actor sieht den **wahren** König nie, nur die verrauschte Messung. Den zufälligen Messfehler einer Episode kann er daher nicht herausrechnen. Lernen kann er nur Verhalten, das gegen den Fehler robust ist, und Verbesserungen an Griff und Wurf. Ein Beispiel für ein Signal aus den gemessenen Gelenken: Der Greifer schließt nicht ganz, wenn der König zwischen den Backen liegt.

### 7.5 Aktion und Belohnung

- **Aktion:** Residual r in [−1, 1]^6.
  - Arm: `RES_SCALE` = 0,3 · `max_delta`. Eine konstante Korrektur hält damit einen Versatz von etwa 1,8° `shoulder_pan`, rund 1 cm am Brett (Kommentar im Code).
  - Greifer: volle Schrittweite 1,0, damit der Actor den Abwurfzeitpunkt verschieben kann.
- **Belohnung, Erfolg und Prüfungen:** unverändert aus `QueensKissEnv`. In Phase 2 wirken die Stufen 3 und 4 des Potenzials und der Erfolgsbonus +10.
- **Folgerung:** Weil Erfolg weiterhin alle sieben Prüfungen verlangt, bestraft die Belohnung auch, wenn Modell 2 die Dame umstößt oder Nachbarn verschiebt.

### 7.6 Training `qk_phase2_train.py`

[`rl/qk_phase2_train.py`](../rl/qk_phase2_train.py), zustandsbasiertes Residual-SAC mit dem `SACAgent` aus [`rl/agents.py`](../rl/agents.py). Das ist dasselbe Rezept wie beim Bauernzug, ohne Bild-Encoder.

| Parameter | Modell 2 | zum Vergleich: V2 Vision-Residual |
|---|---|---|
| Actor | MLP 2 × 256 auf 38 Werten, startet bei „keine Korrektur“ (σ = 0,2) | Encoder + MLP 2 × 256 auf Bildern + 19 Werten |
| Critic | 2 × MLP 2 × 256 mit LayerNorm auf 50 Werten + Aktion | `PixelQ` |
| Schritte | 300k **Phase-2**-Schritte | 300k Schritte über beide Phasen |
| Replay | `StateReplay`: ganze Episoden, n-Schritt-Returns beim Sampeln, kein Done-Flag | `PixelReplay` |
| Batch, Demo-Anteil | 256, 50 % Demos | gleich |
| n-Schritt / γ | 3 / 0,99 | gleich |
| Lernraten Actor / Critic | 1e-4 / 3e-4 | gleich |
| Start-α | 0,05 | 0,1 |
| Critic-Einlauf | 3000 Updates nur auf Demos, dann 5000 Online-Updates mit eingefrorenem Actor | 3000 / 4000 |
| Demos | 60 Episoden der Basis mit DART 0,05 auf dem ausgeführten Schritt; gespeichert als Residual, das ihn nachbildet; mit Messfehler U(0, max) | 123 Episoden des Experten |
| Evaluation im Training | alle 10 000 Schritte, 50 Szenarien, Seed 7100, Messfehler U(0, max) | alle 5000, 50 Szenarien, Seed 7000 |
| Abschluss | 200 frische Szenarien, Seed 9100, Stufen 0 / 5 / 10 / 15 mm und Grad, finale und beste Policy | 200 frische Szenarien, Seed 9000 |
| Parallel | Demos und Evaluation in 7 Worker-Prozessen | 8 Worker |

- **Bewertung bei Schritt 0:** Der Actor gibt anfangs fast null aus. Die Bewertung bei Schritt 0 ist also die Basis allein.
- **Kennzahlen je Episode:** Erfolg, König aufgenommen (> 5 cm), König in der Kiste, Kiste bei aufgenommenem König, Phase-1-Wiederholungen, Abbrüche und `failed_checks`.

### 7.7 Nachtlauf auf dem Server

[`rl/slurm/qk_phase2_submit.sh`](../rl/slurm/qk_phase2_submit.sh) startet drei Job-Gruppen. Jeder Job läuft über [`rl/slurm/qk_phase2.sbatch`](../rl/slurm/qk_phase2.sbatch) auf `gpu0` mit einem L20-Anteil (`shard:l20:1`), 8 CPUs, 24 GB und höchstens 12 h. Die Simulation läuft auf den CPUs.

| Gruppe | Jobs | Inhalt | Ergebnis |
|---|---|---|---|
| Basis | 1 (max. 3 h) | Basis allein, Sweep über die 4 Fehlerstufen, 200 frische Szenarien („vor RL“) | `outputs/rl/qk_p2_base/sweep200.json` |
| Hauptlauf | 5 Seeds (0–4) | Residual-SAC mit Messfehler σ ~ U(0, 12 mm), U(0, 15°); danach Sweep für finale und beste Policy | `outputs/rl/qk_p2_residual/seed<k>/` |
| Ablation | 3 Seeds (0–2) | wie Hauptlauf, aber **ohne** Messfehler trainiert; gleicher Sweep | `outputs/rl/qk_p2_residual_nonoise/seed<k>/` |

Start auf dem Login-Knoten nach `sync_to_sztu.sh`:

```
bash /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm/qk_phase2_submit.sh 300000
```

- **Laufzeit pro Seed:** noch nicht gemessen. Selbst wenn ein Server-Kern so schnell wie der Laptop ist (Abschnitt 7.8), braucht allein die Simulation für 300k Phase-2-Schritte mindestens etwa 3,5 h (Folgerung).
- **Episodenzahl:** Bei etwa 228 Phase-2-Schritten pro Episode entsprechen 300k Schritte rund 1300 Episoden (Folgerung).

### 7.8 Erster lokaler Test

Klein und nur zur Plausibilität, Basis allein, mit DR:

| Test | Fehlerstufe | Erfolg | Einzelne Messfehler | Tempo |
|---|---|---|---|---|
| Code-Session, 18.12. | 0 mm | 6/6 | – | etwa 24 Phase-2-Schritte/s |
| Code-Session, 18.12. | σ = 8 mm | 6/6 | bis 15 mm | – |
| Kontrolllauf für dieses Dokument, Szenarien `[9100, 0–2]` | 0 mm / 0° | 3/3 | 0 mm | 31–36 Phase-2-Schritte/s ohne Netz; Phase-1-Reset 2,7–3,2 s |
| Kontrolllauf für dieses Dokument | 10 mm / 10° | 3/3 | 5,3 / 14,2 / 21,9 mm | – |

Im Kontrolllauf wurde bei allen 6 Episoden der König aufgenommen, Phase 1 bestand jeweils im ersten Versuch, die Übergabe lag bei Schritt 96–104.

Einordnung:
- Die drei Szenarien des Kontrolllaufs sind die ersten drei des späteren Sweeps (Seed 9100). Sie sind also kein unabhängiger Beleg.
- n = 3 bzw. 6 ist viel zu klein für eine Quote.
- Auffällig ist trotzdem, dass die Basis auch mit 21,9 mm Fehler gegriffen und getroffen hat. Der Griff toleriert Fehler entlang der Schaftachse vermutlich gut (Folgerung). Das macht H2 unsicher.

### 7.9 Was sich am echten Arm ändert und was bleibt

**Bleibt:**
- Modell 1: eine der V2-Policies aus Abschnitt 4.5, unverändert;
- die Aufgabendateien `rl/qk_task.json` und `rl/qk_tracks.npz`;
- Client und Grenzen.

**Ändert sich** (alles **Folgerung**, noch nicht gebaut):
1. **Übergabe-Auslöser:**
   - Residual-Policy: `QKResidualController.is_phase2(t)` kündigt den Wechsel an.
   - BC- und SAC-Policies haben keine solche Anzeige. Dort braucht es einen Detektor auf dem Greifersignal, wie `_release_step`.
   - In beiden Fällen muss das Loslassen über die gemessene Greiferöffnung bestätigt sein. Der Phasenwechsel allein bestätigt nichts ([`Queens_Kiss_OpenCV.md`](Queens_Kiss_OpenCV.md)).
2. **Arm aus dem Bild:** Im Simulator hebt die Basis nur 60 mm an; Verdeckung ist nicht modelliert. Am Arm muss er vor der Messung aus dem Sichtfeld der Brettkamera fahren.
3. **Messung:** OpenCV liefert Griffpunkt und Achse statt MuJoCo. Die Höhe z misst eine Draufsicht nicht. Sie muss aus „Brett oder Tisch“ folgen, z. B. über die Lage im Brettbereich.
4. **Greifer-Mittelpunkt:** Der Simulator liest ihn aus der Pinch-Site von MuJoCo. Am Arm kommt er aus der Vorwärtskinematik der gemessenen Gelenke. Dafür reicht das kinematische MuJoCo-Modell; die IK der Basis (`solve_arm_ik`) braucht es ohnehin.
5. **Laufzeit für Modell 2 fehlt:** Gebraucht wird ein Gegenstück zu [`rl/qk_runtime.py`](../rl/qk_runtime.py), das Basis, Residual-Actor und Messung zusammenführt und dieselben 3 × 30-Hz-Befehle ausgibt.
6. **Sicherheit:** Der Kurs verlangt beim ersten Einsatz jeder Policy reduzierte Geschwindigkeit (Bewertungsdokument, Abschnitt 5). Ein langsamer Wurf erreicht die Kiste vermutlich nicht. Das ist vorab zu klären (Abschnitt 10).

## 8. Vorab festgelegte Erwartungen für den Nachtlauf

Festgelegt **vor** dem Lauf, wie Abschnitt 4 in [`Queens_Kiss_Training_V2.md`](Queens_Kiss_Training_V2.md).

**Datenbasis:**
- 200 frische Szenarien (Seed 9100) pro Fehlerstufe, finale Policies;
- Residual zusammengefasst über 5 Seeds (1000 Episoden pro Stufe), Ablation über 3 Seeds (600), Basis 200.
- Basis und Policies sehen pro Szenario k dieselbe Startpose, dieselbe DR, denselben Phase-1-Verlauf und denselben Messfehler. Der Vergleich ist also gepaart (Folgerung aus `Phase2Env.reset`).

| # | Erwartung | Erfüllt, wenn | Begründung |
|---|---|---|---|
| H1 | **Die Basis allein ist stark** | Erfolg der Basis ≥ 80 % bei 0 mm / 0° | Experte nominal 84 %, unter DR + DART ≈ 80 % bei bestandener Phase 1 (Abschnitt 6.2). `Phase2Env` wiederholt Phase 1, bis sie besteht. In Phase 2 handelt die Basis ohne DART. **Gegenrisiko:** kein Neuplanen (`MAX_REPLANS = 0` statt 2), neue Königsmasse und engere Massen-DR |
| H2 | **Die Basis leidet unter dem Messfehler** | Erfolg der Basis bei 15 mm / 15° mindestens 10 Pp. unter 0 mm | Quer zur Achse fassen die Backen bei großem Fehler den Schaft nicht mehr, und die Basis plant nicht neu. **Gegensignal:** Im Kontrolllauf gelang ein Griff mit 21,9 mm Fehler |
| H3 | **RL bringt bei großem Fehler etwas** | Residual ≥ Basis + 5 Pp. bei 10 mm **und** bei 15 mm; zusätzlich auf beiden Stufen bei mindestens 4 von 5 Seeds über der Basis | Der Actor kann robuster greifen (Greifersignal, Abwurfzeitpunkt). **Gegenrisiko:** Er sieht den wahren König nicht (Abschnitt 7.4). 15 mm liegt außerhalb der Trainingsspanne (bis 12 mm) |
| H4 | **Training mit Messfehler lohnt sich** | Hauptlauf ≥ Ablation + 5 Pp. bei 15 mm (1000 gegen 600 Episoden, etwa zwei Standardfehler) | Ohne Fehler im Training kann die Policy lernen, sich auf exakte Koordinaten zu verlassen |
| H5 | **Phase 1 bleibt heil** | Anteil der Episoden mit `queen_on_e5` oder `bystanders` in `failed_checks` beim Residual höchstens 2 Pp. über der Basis, auf jeder Fehlerstufe | Die Korrektur ist auf 0,3 · `max_delta` begrenzt, aber der Arm arbeitet nah an Dame und Nachbarn |

**Regeln:**
- Eine Hypothese gilt nur als bestätigt, wenn ihr Kriterium erfüllt ist.
- Verfehlte Hypothesen kommen mit Ursache in den Bericht.
- Der beste Checkpoint wird zusätzlich gesweept, zählt aber nicht für H1–H5. Seine Auswahl lief über die Szenarien mit Seed 7100.

**Zusätzlich protokolliert**, ohne Hypothese:
- König aufgenommen;
- Kiste bei aufgenommenem König;
- Phase-1-Wiederholungen;
- Abbrüche;
- Median des Messfehlers;
- Lernkurve ab der Basis bei Schritt 0.

**Wenn H1 scheitert:** Erst die Abbruchgründe (`abort`) und die Phase-1-Wiederholungen ansehen, bevor RL bewertet wird. Eine schwache Basis lässt zwar mehr Raum für RL, verschiebt aber die Frage.

**Wenn H2 scheitert:** Die Basis ist robuster als gedacht. Das ist ein gutes Ergebnis für den Arm. Die Brettkamera muss dann weniger genau sein, und H3/H4 haben wenig Spielraum.

## 9. Ergebnisse (folgt nach dem Nachtlauf)

*Noch leer. Ausfüllen nach `bash nexarm-f3a/rl/slurm/sync_to_sztu.sh --pull`.*

| Fehlerstufe | Basis | Residual (5 Seeds) | Ablation ohne Fehler (3 Seeds) |
|---|---|---|---|
| 0 mm / 0° | | | |
| 5 mm / 5° | | | |
| 10 mm / 10° | | | |
| 15 mm / 15° | | | |

| # | Ergebnis | gemessen |
|---|---|---|
| H1 | offen | |
| H2 | offen | |
| H3 | offen | |
| H4 | offen | |
| H5 | offen | |

## 10. Offene Punkte und nächste Schritte

1. **Den echten OpenCV-Fehler messen.** Erst dann steht fest, auf welcher Fehlerstufe Modell 2 bewertet werden muss.
   - **Option 1, Vorwärtskinematik im Griffmoment:** Im Moment des echten Königsgriffs gibt die Vorwärtskinematik der gemessenen Gelenke an, wo der König tatsächlich gegriffen wurde. Diese Position wird mit der Schätzung der Brettkamera verglichen; die Kamerabilder dafür stammen aus der Zeit, in der der König ruht und der Arm noch nicht im Bild ist. Daraus folgen Versatz und Streuung. Mit diesen Werten wird Modell 2 neu bewertet.
   - **Daten des Kollegen:** Ein Subagent hat die rund 20 Phase-2-Episoden des Kollegen am 18.12. weder lokal noch auf dem HF-Hub gefunden; Laufwerk F: war nicht verbunden.
   - **Start auf den Referenzdaten:** Laut derselben Auswertung enthalten 93 der 95 Referenzepisoden einen erkennbaren Königsgriff: Greiferaktion > 50, im Median bei 13,2 s, 2,8 s nach dem Loslassen der Dame. Diese Auswertung ist nicht als Datei abgelegt. Option 1 kann also auf den Referenzdaten beginnen.
   - **Einschränkungen (Folgerung):**
     - Der Bediener greift nicht immer genau die Schaftmitte.
     - Die Vorwärtskinematik trägt den Kalibrierfehler des Zwillings.
     - Die Bildauflösung der Datensatzvideos ist zu prüfen; die OpenCV-Probe nutzt 640 × 480.
2. **Option 2: den Wurf kalibrieren.** Die echten Phase-2-Befehle im Simulator abspielen, mit dem König an der gemessenen Pose. Dann vergleichen, wo er landet und wie die echte Wurfbewegung zu den Konstanten `TOSS_WINDUP`, `TOSS_FOLLOW` und `TOSS_SPEED` passt ([`rl/qk_expert.py`](../rl/qk_expert.py)). Die Episoden des Kollegen eignen sich außerdem als echte Testbilder für die Erkennung (A2/A3).
3. **Laufzeit für Modell 2 am Arm schreiben** (Abschnitt 7.9) und zuerst mit dem Zwilling als Arm prüfen. Für die Bauern-Policy gibt es dafür schon `rl/check_deployment.py`.
4. **Bewertung im Kurs** ([`Course_Project_Introduction_and_Grading.docx`](../../Paper/Course_Project_Introduction_and_Grading.docx)):
   - **Punkt 3**, 20 Punkte: BC-Policy mit RL feinjustiert, Vorher-Nachher-Vergleich im Simulator. V2 erfüllt das bereits. Modell 2 liefert einen zusätzlichen Vergleich „Basis gegen Basis + RL“, ist aber keine feinjustierte BC-Policy (Folgerung).
   - **Punkt 4**, 15 Punkte: Die feinjustierte Policy läuft am echten Arm, mit mindestens 10 Versuchen, Video und Erfolgsquote. Laut Abschnitt 2.3 (6) sollen BC und feinjustierte Policy je mindestens 10 Versuche bekommen.
   - **Regel 2.1 (5):** „no throwing, no fast sweeping motions near the table edge“. Der Wurf widerspricht dem wörtlich. Das ist vor dem Robotertest bei der Professorin zu klären, genauso wie Regel 2.1 (2) zu Greifaufgaben ([`rl/README.md`](../rl/README.md), offene Punkte). Eine mögliche Ausweichlösung ist das Fallenlassen über der Kiste wie beim V1-Experten (`BOX_DROP_XYZ` in `rl/qk_env.py`) (Folgerung).
5. **Generalisierung auf andere Felder.** Heute lernt die Pipeline genau einen Zug, d5 → e5. Variiert werden nur ±2,5 mm Figurenversatz und ±2 mm Brettversatz (Abschnitt 3.5). Für andere Felder bräuchte es (Folgerung):
   - **Zielvorgabe in der Beobachtung:** Start- und Zielfeld. Die Bauern-Policy hatte das schon ([`rl/README.md`](../rl/README.md), „Das MDP“).
   - **Phase 1 per IK geplant** statt Bahn-Replay; Bahnen gibt es nur für d5 → e5.
   - **Zufällige Felder im Training** und **zurückgehaltene Felder** für die Evaluation.
   - **Modell 2 ist hier schon allgemeiner:** Es plant aus der gemessenen Pose, wo immer der König in Reichweite (0,47 m) auf Brett oder Tisch liegt.
