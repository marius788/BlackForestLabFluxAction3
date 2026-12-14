# Training B1 auf `nexarm_chess_v2_so101` – Anleitung

Ziel: einen LoRA-Adapter für FLUX 3 Action (SO-101-Checkpoint) auf Marios 90 Schach-Episoden trainieren
(Plan B1, nur echte Daten), ihn offline prüfen und danach am Arm testen.

Ablauf: GPU-Instanz starten → `setup` → `train` → Log beobachten → `curves` und `fetch` → Server mit dem Adapter →
Offline-Auswertung → Realtest → Instanz beenden. **Die Instanz muss bis nach dem Realtest laufen.** Server,
Offline-Auswertung und Realtest brauchen die GPU.

---

## 0. Bevor du anfängst

1. **Review vom 12.12.:** Fünf Prüf-Agenten haben alle Änderungen durchgesehen. Die gefundenen Fehler sind behoben
   und mit Tests abgesichert. Die Einzelheiten stehen in der Commit-Beschreibung und im Übergabedokument der
   Claude-Sitzung (temporär, nicht im Repo). Für das Training brauchst du sie nicht.
2. **Änderungen sichern:** Alle Vorbereitungen liegen **uncommitted** auf dem Branch `feat/inference-safety-recording`.
   Im Repo-Ordner `git add nexarm-f3a`, dann committen. Ein `git commit -a` würde die neuen Dateien vergessen, und
   `Paper/` und `.vscode/` bleiben so draußen.
   Warum: Ohne diese Änderungen fehlen die Prüfungen der Checkpoint-Statistik und die Gelenk-Umrechnung im Server.
   Ohne sie liefe alles ohne Fehlermeldung, nur falsch.
3. **Zeit und Kosten:** Die Instanz rechnet pro Minute ab. Das Training dauert Stunden, die Evaluationen im Training
   dazu (siehe 2.3). Server und Offline-Auswertung brauchen danach noch einmal etwa eine halbe Stunde.

---

## 1. Wo was liegt

### Auf dem Laptop (Repo `C:\SZTU\Reinforcment Learning\LeRobot\nexarm-f3a\`)

| Was | Pfad | Wozu |
|---|---|---|
| Diese Anleitung | `TRAINING_nexarm_chess_v2_so101.md` | |
| Cloud-Werkzeuge | `cloud\galaxy.py`, `cloud\server.py`, `cloud\setup_remote.sh`, `cloud\joint_map.py` | Setup, Training, Server, Gelenk-Umrechnung |
| Allgemeine Cloud-Doku | `cloud\README.md` | Abschnitt „Training auf `nexarm_chess_v2_so101`“ |
| Zugangsdaten der Instanz | `cloud\.env` (geheim, nicht in Git) | `SSH_HOST`, `SSH_PORT`, `SSH_KEY_PATH`, `REMOTE_DIR`, `HF_TOKEN`, Mirror |
| SO-101-Umrechnung | `config\so101_mapping.json` | Kopie von Marios Datei, Grundlage der Gelenk-Umrechnung |
| Range Guard und Startpose | `config\joint_limits.json` | aus diesem Datensatz erzeugt, in NexArm-Grad |
| Follower-Kalibrierung | `calibration\follower\follower.json` | vom 13.11.; zu ihr passt Marios Umrechnung |
| Geholte Adapter | `outputs\lora\chess_v2_b1\pretrained_model\` und `…\pretrained_model_ema\` | nach `fetch`, mit `so101_mapping.json` daneben |
| Trainingslog (lokale Kopie) | `outputs\lora\chess_v2_b1\train.log` | nach `curves` |
| Client-Log | `outputs\cloud_client.jsonl` | jeder Plan im Realtest |
| Aufzeichnungen der Realtests | `outputs\runs\<Datum_Zeit>_<Modus>\` | `run.json`, `ticks.jsonl`, `plans.jsonl`, `ticks\*.jpg` |

### Auf Google Drive (`HF_LEROBOT_HOME` = `H:\Meine Ablage\01_STUDIUM_HKA\03_WS_26_27_Shenzhen\Reinforcement_Learning\FluxAction\lerobot`)

| Was | Pfad |
|---|---|
| Datensatz (geprüfte Kopie von HF-Revision `89341499`) | `local\nexarm_chess_v2_so101\` |
| … Metadaten | `meta\info.json`, `meta\stats.json`, `meta\so101_mapping.json`, `meta\episodes\…` |
| … Gelenkdaten | `data\chunk-000\file-000.parquet` |
| … Videos (AV1, 640×480) | `videos\observation.images.scene\…`, `videos\observation.images.wrist\…` (je 6 Dateien) |

### Auf der GPU-Instanz (`REMOTE_DIR`, z. B. `/root/flux3`)

| Was | Pfad |
|---|---|
| Checkpoint und Encoder | `REMOTE_DIR/lerobot/models/flux-3-action-so101/`, `…/flux-3-action-base/` |
| Hochgeladener Datensatz | `REMOTE_DIR/data/nexarm_chess_v2_so101/` |
| Trainingsskript und Log | `REMOTE_DIR/train.sh`, `REMOTE_DIR/train.log` (tmux-Session `train`). **Jedes `train` überschreibt `train.log`**, auch `--resume`. |
| Checkpoints | `REMOTE_DIR/lerobot/outputs/chess_v2_b1/checkpoints/000500/ … 010000/` und `last/` (bei Batch 1: `001000/ … 020000/`) |
| Server-Log | `REMOTE_DIR/server.log` (tmux-Session `f3a`) |

---

## 2. Schritt für Schritt

Alle Befehle laufen **auf dem Laptop** in der Projekt-Shell: **`nexarm-f3a\shell.cmd`** doppelklicken. Das öffnet eine
Eingabeaufforderung im Ordner `nexarm-f3a\` mit der richtigen Python-Umgebung. Auf der Instanz musst du nichts von Hand
eingeben, das erledigt `galaxy.py` per SSH.

### 2.1 Instanz starten und `cloud\.env` eintragen

- **GPU:**
  - A100/A800 mit 40 GB: Standard, Batch 2.
  - RTX 5090 mit 32 GB: `--batch-size 1`, Details in 2.3.
  - Der Treiber muss CUDA ≥ 12.8 können. Das Setup bricht sonst selbst ab.
- **Platte: mindestens 120 GB.**
  - Umgebung und Gewichte brauchen 45–60 GB.
  - Jeder der 20 Checkpoints kostet rund 2,4 GB: Adapter, EMA-Adapter (je 0,47 GB) und Optimizer-Zustand.
  - Gibt es noch die A100 mit reservierter Platte vom 10.12., liegen dort Umgebung und Gewichte schon. Das spart den
    Download von ~25 GB.
- **`cloud\.env`:**
  - `SSH_HOST` und `SSH_PORT` der neuen Instanz eintragen; sie ändern sich bei jeder Instanz.
  - `REMOTE_DIR` zeigt auf die große Platte (bei der A100 war es `/root/flux3`).
  - Neue Instanz: den öffentlichen Schlüssel einmal hochladen (`cloud\README.md`, Abschnitt 3). Zeigt `SSH_KEY_PATH`
    auf einen anderen Schlüssel als `id_ed25519`, dessen `.pub` hochladen.
- **Warum:** `galaxy.py` liest alles aus `.env`. Ein falscher Port endet in „SSH connection failed“.

```
python cloud\galaxy.py status
```
Erwartet: `SSH OK: root@…`, die GPU-Zeile aus `nvidia-smi`, `df -h` und die tmux-Sessions.
- **Vor dem Training müssen ≥ 55 GB frei sein.**
- Antwortet SSH sehr langsam, läuft die Verbindung über den VPN-Umweg. Die FlClash-DIRECT-Regel vom 10.12. deckt nur
  die IP-Bereiche der damaligen Instanzen ab. Beim Hochladen von ~1 GB macht das einen großen Unterschied.

### 2.2 Setup (auch auf einer Instanz, die schon eingerichtet ist)

```
python cloud\galaxy.py setup
```
Es lädt `server.py`, `joint_map.py` und `setup_remote.sh` hoch, installiert bzw. prüft die Umgebung und holt den
Checkpoint in **Revision `e2584b26`**. Am Ende stehen:
- `state.q01: [-37.969, -99.316, -45.78, 22.987, -68.712, 0.45]`
- **`statistics OK: current LeRobot calibration`**
- `== setup done (server not started)`

**Warum:** Beim Finetuning normalisiert LeRobot die Gelenkwerte mit den Statistiken des **Checkpoints**, nicht mit
denen des Datensatzes. Marios Datensatz ist genau gegen diese Statistiken (Revision `e2584b26`) umgerechnet. Die alte
Revision `c9e13b2a` hat die Statistiken der früheren LeRobot-Kalibrierung (shoulder_lift 85…184° statt −99…43°). Mit
ihr liefe das Training ohne jeden Fehler, würde aber verschobene Posen lernen. Die 14 GB Gewichte sind in beiden
Revisionen identisch und werden nicht neu geladen.

Bei `ERROR: shoulder_lift state.q01 is 84.814 …` (alte Version) oder `… (mixed revisions)` (teilweise aktualisiert):
1. Per SSH die Statistikdateien löschen. Die Platzhalter in `<…>` durch die Werte aus `cloud\.env` ersetzen,
   `<REMOTE_DIR>` z. B. durch `/root/flux3`:
   `ssh -i <SSH_KEY_PATH> -p <SSH_PORT> root@<SSH_HOST> "rm -f <REMOTE_DIR>/lerobot/models/flux-3-action-so101/policy_* <REMOTE_DIR>/lerobot/models/flux-3-action-so101/dataset_statistics.json"`
2. `setup` erneut starten.
3. Hilft das nicht, in `cloud\.env` testweise `HF_ENDPOINT=https://huggingface.co` setzen.

### 2.3 Training starten

```
python cloud\galaxy.py train --dataset "H:\Meine Ablage\01_STUDIUM_HKA\03_WS_26_27_Shenzhen\Reinforcement_Learning\FluxAction\lerobot\local\nexarm_chess_v2_so101" --run chess_v2_b1 --max-eval-samples 600
```

- **`--max-eval-samples 600`** (empfohlen): Ohne diese Option prüft das Rezept alle 500 Schritte **alle** rund
  4 950 Eval-Fenster. Die 20 Evaluationen können dann länger dauern als das Training selbst. Mit 600 Fenstern, auf die
  drei Befehle verteilt, bleibt der Eval-Loss als Verlauf aussagekräftig und kostet nur einen Bruchteil der Zeit.
- **RTX 5090:** zusätzlich `--batch-size 1`. Dann gelten 20 000 Microsteps statt 10 000, Accumulation 8, Eval und
  Checkpoint alle **1 000** Schritte, Ende bei `step 20K`, Ordner `001000/ … 020000/`.

Was passiert:
1. **Prüfung zuerst**, noch vor dem Hochladen und bevor ein laufender Server beendet wird: Die Statistik des
   Checkpoints wird mit `meta/so101_mapping.json` des Datensatzes verglichen.
   - Erwartet: **`OK: checkpoint statistics match the dataset (converted for revision e2584b26)`**.
   - Bei Abweichung startet nichts (`training not started: …`), dann zurück zu 2.2.
   - Bei `--resume` werden die gespeicherten Statistiken des Laufs geprüft.
2. Der Datensatz (~1 GB) wird nach `REMOTE_DIR/data/nexarm_chess_v2_so101` hochgeladen.
3. Das Training läuft in der tmux-Session `train` auf der Instanz. Das Fenster auf dem Laptop darf zu, das Training
   läuft weiter.

Rezept (BFL-Standard aus `examples/flux3/lora.json`):
- LoRA mit Rang 32, Batch 2 × Accumulation 4, **10 000 Microsteps = 2 500 Optimizer-Updates**.
- Das Log zeigt am Ende `epch:0.84`, weil es auf alle 23 935 Trainingsframes bezieht. flux3 nimmt pro Episode die
  ersten 8 und die letzten 42 Frames nicht als Startpunkt. Gemessen an den 20 385 nutzbaren Trainingsfenstern ist
  das ≈ 1 Durchgang.
- EMA-Kopie des Adapters, Caption-Dropout 10 %, keine Bildaugmentierung, Checkpoint und Eval alle 500 Schritte.

### 2.4 Training beobachten

```
python cloud\galaxy.py logs
```
Zeigt die GPU-Auslastung und folgt `REMOTE_DIR/train.log`. **Strg+C beendet nur das Mitlesen**, nicht das Training.

```
python cloud\galaxy.py curves --run chess_v2_b1
```
Speichert das Log nach `outputs\lora\chess_v2_b1\train.log` und druckt eine Loss-Tabelle samt aller Eval-Zeilen.
**Vor jedem neuen `train`, auch vor `--resume`, einmal `curves` laufen lassen.** Das neue `train` überschreibt das Log
auf der Instanz.

So sehen die Log-Zeilen aus:
- **Training, alle 20 Schritte:**
  `step:2K smpl:4K ep:… epch:0.17 loss:… grdn:… lr:… data_s:… prep_s:… updt_s:… step_s:… smp/s:… mem_gb:… video_mse:… action_mse:… n_valid_windows:…`
- **Evaluation:** `step 500: eval_loss=0.xxxx` (bei Batch 1 erst bei `step 1000`).
- **Ganz am Anfang:** `Train/eval split: 71 train, 19 eval (eval_split=0.2, 3 tasks)`

**Laufzeit abschätzen:** erst nach der ersten Eval-Zeile. Die Zeit von Trainingsbeginn bis `step 500: eval_loss`
umfasst Training und eine Evaluation. Mal 20 ergibt grob die Gesamtdauer.

### 2.5 Adapter holen

```
python cloud\galaxy.py curves --run chess_v2_b1
python cloud\galaxy.py fetch --run chess_v2_b1
```
`fetch` lädt den letzten Checkpoint nach `outputs\lora\chess_v2_b1\pretrained_model\` und `…\pretrained_model_ema\`.
Erwartete Zeile: **`Joint frame: SO-101 conversion from …; so101_mapping.json copied next to the adapter`**.
Warum: Der Adapter bekommt so seine Umrechnungsdatei mit, und der Server erkennt daran überall, dass er umrechnen muss.

Einen anderen Checkpoint, z. B. den mit dem besten Eval-Loss, in einen **eigenen** Ordner holen, sonst wird der letzte
überschrieben:
`python cloud\galaxy.py fetch --run chess_v2_b1 --step 6000 --out outputs\lora\chess_v2_b1_6000`

---

## 3. Worauf du beim Training achten musst – und warum

| Prüfen | Gut ist | Warum / was tun, wenn nicht |
|---|---|---|
| Setup-Ende | `statistics OK: current LeRobot calibration` | Sonst normalisiert das Training mit falschen Statistiken, ohne Fehlermeldung. → 2.2 |
| Prüfung beim `train` | `OK: checkpoint statistics match the dataset` | Dieselbe Falle; bei Abweichung startet nichts. → 2.2 |
| Split-Zeile am Anfang | `71 train, 19 eval … 3 tasks` | Bestätigt Datensatz und Befehle. Eval-Episoden: 40–45 (e2), 70–75 (d2), 83–89 (f2). Andere Zahlen bedeuten falscher Ordner oder veränderter Datensatz. |
| `mem_gb` bzw. `nvidia-smi` | deutlich unter dem GPU-Speicher | Kurz vor dem Limit droht ein Abbruch wegen Speichermangel. Auf 32 GB mit `--batch-size 1` neu starten. |
| Freier Platz (`df -h` in `status`) | bleibt über ~10 GB | Jeder Checkpoint kostet ~2,4 GB. Läuft die Platte voll, bricht das Training beim Speichern ab. |
| `loss`, `action_mse`, `video_mse` | fallen über Tausende Schritte; Rauschen zwischen Zeilen ist normal | `action_mse` ist der Fehler bei den Gelenkbefehlen und für den Arm entscheidend. `video_mse` ist der Fehler bei den vorhergesagten Kamerabildern. Steigt `loss` dauerhaft oder wird `nan`, Training beenden (s. u.) und das Log ansehen. |
| `step 500: eval_loss=…` usw. | sinkt von Messung zu Messung | Leistung auf 19 ungesehenen Episoden. Steigt der Wert 2–3 Messungen in Folge, während `loss` weiter fällt, lernt der Adapter auswendig. Dann den Checkpoint mit dem kleinsten `eval_loss` holen (2.5). Gemessen wird der Raw-Adapter, nicht die EMA-Variante. |
| Läuft es noch? | `galaxy.py status` zeigt die tmux-Session `train` | Der letzte Lauf brach bei 1 500 von 10 000 ab. Fehlt die Session vor dem Ende, `curves` laufen lassen und das Ende von `train.log` lesen. Dann fortsetzen, siehe unten. |
| Ende | `step 10K` (Batch 1: `20K`) und ein letzter Checkpoint | Fällt der Eval-Loss am Ende noch deutlich, lohnt ein längerer Lauf mit neuem Namen: `--run chess_v2_b1_20k --steps 20000` (Batch 1: `--steps 40000`). `--resume` übernimmt kein neues `--steps`. |

**Fortsetzen nach Abbruch:** erst `curves --run chess_v2_b1`, dann
`python cloud\galaxy.py train --dataset "H:\…\local\nexarm_chess_v2_so101" --run chess_v2_b1 --resume`.
`--dataset` ist auch hier Pflicht.

**Training absichtlich beenden:** Dafür gibt es keinen `galaxy.py`-Befehl.
`ssh -i <SSH_KEY_PATH> -p <SSH_PORT> root@<SSH_HOST> "tmux kill-session -t train"`

**Während des Trainings nicht tun:**
- Kein `galaxy.py up`, es verweigert ohnehin, weil der Server GPU-Speicher bräuchte.
- Kein `setup`, es installiert Pakete neu, während das Training läuft.
- Kein zweites `train` mit demselben `--run`.
- Den Datensatz auf `H:` nicht verändern.

---

## 4. Nach dem Training (Instanz läuft noch)

### 4.1 Server mit dem neuen Adapter (Fenster 1, bleibt offen)

```
python cloud\galaxy.py up --adapter-run chess_v2_b1
```
Alternativ den geholten Adapter: `up --adapter outputs\lora\chess_v2_b1\pretrained_model`, oder die EMA-Variante
`…\pretrained_model_ema`. Raw und EMA getrennt bewerten; bei SO-101 war mal das eine, mal das andere besser.

**Muss erscheinen:** `Joint frame: so101_mapping.json (sign flipped: shoulder_lift, elbow_flex, gripper)`

**Warum:**
- Der Adapter rechnet im SO-101-Frame. Bei shoulder_lift, elbow_flex und Greifer ist das Vorzeichen gegenüber dem
  NexArm gedreht.
- Der Server rechnet an seiner Schnittstelle um. Client, Range Guard, `--home` und Logs bleiben in NexArm-Grad.
- Steht dort „robot frame“, ist etwas falsch: **nicht** am Arm testen.
- Kann der Server den Frame nicht bestimmen, startet er nicht. `up` zeigt dann die letzten Zeilen von `server.log` und
  beendet sich.

### 4.2 Offline-Auswertung (Fenster 2)

```
python cloud\replay_eval.py --dataset "H:\Meine Ablage\01_STUDIUM_HKA\03_WS_26_27_Shenzhen\Reinforcement_Learning\FluxAction\lerobot\local\nexarm_chess_v2_so101" --episodes 40 45 70 75 83 89
```
- `--episodes` nimmt **einzelne** Episoden. Hier sind es die erste und letzte Eval-Episode jedes Befehls. Alle 19:
  `--episodes 40 41 42 43 44 45 70 71 72 73 74 75 83 84 85 86 87 88 89`.
- Jede Episode wird mit ihrem eigenen Befehl abgefragt.
- „model“ sollte **deutlich unter** „hold“ liegen. „hold“ ist der Fehler, wenn man einfach stillhält.
- Ein guter Wert beweist noch nicht, dass der Arm die Aufgabe löst. Ein schlechter spart dir aber den Realtest.

### 4.3 Realtest (erst nach 4.1 und 4.2)

```
7-inference-dryrun.cmd --task "move the white pawn from d2 to d4"
8-inference-execute.cmd --task "move the white pawn from d2 to d4"
```
- **Der Dry-Run bewegt nichts**, auch nicht in die Startpose. Er zeigt nur, wie weit der Arm davon entfernt ist, und die
  Pläne starten an der aktuellen Pose.
- **`8-inference-execute.cmd`** fährt zuerst langsam (15°/s) in die Startpose `[-2.4, 44.2, -35.9, 13.4, 0.5, 41.4]`.
  Bei lift ist das nicht der Median der Episodenstarts. `make_joint_limits.py` hat lift auf 44,2° in den Bereich
  **aller drei** Befehle gelegt. Mit dem Median (52,0°) hätte e2 außerhalb seiner Demonstrationen begonnen.
- **Nie `--execute` an den Dry-Run-Launcher anhängen.** Er würde ohne die JA-Abfrage Befehle senden.
- **Befehl:** Ohne `--task` gilt `F3A_TASK` aus `_env.cmd` (e2→e4). Das Fenster-Banner zeigt immer diesen Standard. Der
  Client druckt danach `Task: …` mit dem Befehl, der wirklich gilt.
- **Frame-Check vor dem Start:** Der Client zeigt `Server: ready …; joint frame: so101_mapping.json …`.
  - `--execute` bricht ab („Not executing: …“), wenn die Gelenkgrenzen aus einem SO-101-Datensatz stammen, der Server
    aber nicht umrechnet.
  - Das verhindert, dass ein falsch gestarteter Server den Arm mit gespiegelten Gelenken fährt.
- **Auswertung:** Jeder Lauf wird unter `outputs\runs\<Datum_Zeit>_<Modus>\` aufgezeichnet.
  Auswerten mit `python cloud\review_run.py outputs\runs\<Datum_Zeit>_execute`.

**Sprachsteuerung richtig testen:** alle drei Befehle aus **derselben Startpose** (`8-inference-execute.cmd` fährt sie
an), jeweils mehrere Versuche (Plan: ≥ 10 je Bedingung).

Warum:
- **Der Shortcut:** Im Datensatz enthält jede Session nur einen Befehl, und jede Episode beginnt in der Endpose der
  vorigen. Dadurch verrät die Startpose den Befehl: Ein einfacher Nächste-Nachbarn-Test errät ihn in 77 % der Fälle,
  Zufall wären 37 %.
- **Der Eval-Loss deckt das nicht auf.** Die Eval-Episoden stammen aus denselben Sessions wie Trainingsepisoden.
- **Am aussagekräftigsten ist d2.** Die Startpose ähnelt e2- und f2-Starts, unter ihren nächsten Nachbarn ist keine
  d2-Episode.
- **Woran du den Shortcut erkennst:** Greift der Arm aus dieser Pose bei allen drei Befehlen denselben Bauern, folgt
  er der Pose und nicht dem Text.

**Range Guard:** `config\joint_limits.json` deckt q01…q99 aller Frames ab, mit 5° Marge.
- **Warum nicht die Extremwerte:** Mit ihnen wäre der Bereich durch einzelne Episoden aus der eingeklappten Parkpose
  so weit geworden, dass der Ellbogen bei −66° (Kollision in Run 3) erlaubt gewesen wäre.
- **Gelegentliche Stopps sind zu erwarten.** In 18 der 90 Demonstrationen verlässt ein Armbefehl den Bereich kurz.
- **Die Marge nicht einfach erhöhen.** Ab 7,4° Marge ginge die Ellbogenstellung aus Run 3 (−66,3°) wieder durch.

### 4.4 Instanz beenden

Vorher `curves` und `fetch` (2.5). **结束 (End) löscht alles** auf der Instanz, auch Checkpoints und Gewichte. Eine
Pause mit erhaltener Platte rechnet laut `cloud\README.md` weiter ab. 关机 (Shut Down) allein stoppt die Abrechnung
nicht.

---

## 5. Wenn etwas schiefgeht

| Meldung | Ursache | Lösung |
|---|---|---|
| `SSH connection … failed` | Host oder Port in `cloud\.env` alt, Schlüssel nicht auf der Instanz | `.env` aktualisieren, Schlüssel hochladen (2.1). |
| `Host driver reports CUDA … (< 12.8)` | Treiber der Instanz zu alt | Instanz beenden (结束), andere GPU wählen. |
| `ERROR: shoulder_lift state.q01 is 84.814 …` oder `… (mixed revisions)` | Mirror lieferte eine alte oder gemischte Checkpoint-Version | 2.2 |
| `training not started: checkpoint statistics and dataset do not fit` | dasselbe, beim Training erkannt | `setup`, dann `train` erneut. |
| `training not started: the SSH connection failed …` | Verbindung abgebrochen | `status`, dann erneut. |
| `run 'chess_v2_b1' already exists …` | Lauf mit diesem Namen existiert | neuer `--run`-Name, oder `--resume` zum Fortsetzen. |
| `a training already runs on the instance` | Training läuft noch | `galaxy.py logs` |
| `the base checkpoint needs an explicit joint frame` | `up` ohne Adapter (B0) ohne Frame-Wahl | `--joint-map config\so101_mapping.json` (SO-101-Frame, für den NexArm richtig) oder `--no-joint-map` |
| `the server stopped during startup` (`up` zeigt `server.log`) | Server hat den Start verweigert, z. B. `cannot tell the joint frame …` | siehe nächste Zeile |
| `cannot tell the joint frame of adapter …` | Adapter ohne `so101_mapping.json`, Trainingsdaten nicht (vollständig) auf dieser Instanz | Auf diesem Datensatz trainiert: Adapter mit `fetch` holen (legt die Datei daneben) oder `up … --joint-map config\so101_mapping.json`. Alter Robot-Frame-Adapter wie `chess_pawn`: `--no-joint-map`. |
| `Not executing: … comes from an SO-101-converted dataset …` | Server rechnet nicht um | `up` neu, bis „Joint frame: so101_mapping.json …“ erscheint. |
| `range guard rejected plan …` | Plan verlässt den Trainingsbereich | Gewollt. Mit `review_run.py` ansehen, wohin der Plan wollte. |

---

## 6. Hintergrund in drei Sätzen

- Marios Datensatz übersetzt die NexArm-Gelenke in die Konventionen des SO-101: `q_so101 = s·k·q_nexarm + o`, mit
  gedrehtem Vorzeichen bei lift, elbow und Greifer. So passt das Vorwissen des Checkpoints zu unseren Bewegungen. Beim
  ersten Adapter `chess_pawn` war das noch nicht so.
- Das Training normalisiert mit den Checkpoint-Statistiken. Checkpoint-Revision (`e2584b26`) und Umrechnung müssen
  deshalb zusammenpassen. `setup` und `train` prüfen das jetzt automatisch.
- Die Umrechnung bei der Inferenz macht der Server, gebunden an den Adapter. Der Client sperrt `--execute`, wenn
  Gelenkgrenzen und Server-Frame nicht zusammenpassen.
