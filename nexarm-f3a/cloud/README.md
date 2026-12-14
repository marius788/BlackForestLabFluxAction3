# FLUX 3 Action auf AI Galaxy (`gpu.ai-galaxy.com`) + MuJoCo-Simulation

Dieser Ordner integriert gezielt die fehlenden FLUX-3-Action-Bausteine (`server.py`, `client.py`, `sim.py`, `replay_eval.py`, `setup_remote.sh`) aus `mariorch22/lerobot-nexarm` (Apache-2.0) in dein Setup und passt das Deployment auf **AI Galaxy (智星云)** an.

---

## 1. Hugging-Face-Freigaben & Token (einmalig)

1. Auf **https://huggingface.co** einloggen (nicht über `hf-mirror.com`).
2. Bei **beiden** gated Repos die Lizenz akzeptieren (*Agree and access repository*):
   - <https://huggingface.co/black-forest-labs/flux-3-action-so101>
   - <https://huggingface.co/black-forest-labs/flux-3-action-base>
3. Unter <https://huggingface.co/settings/tokens> einen **Read-Token** (`hf_...`) erstellen.

---

## 2. AI Galaxy Instanz & Speicher richtig wählen

- **Empfohlene GPU:**
  - **NVIDIA A800-SXM4-40GB (40G):** Allrounder & günstig für Inferenz + LoRA-Training (`--batch-size 2`). Direkt nach dem Booten `nvidia-smi` prüfen: Host-CUDA muss **>= 12.8** (Treiber >= 570) sein! Falls `< 12.8`, sofort mit **结束** beenden und auf RTX 5090 wechseln.
  - **GeForce RTX 5090 (32G):** Schnellste Live-Inferenz, Treiber >= 12.8 garantiert. Für LoRA-Training `--batch-size 1` nutzen (bei Inferenz optional `--text-encoder-on-cpu`).
- **Disk:** mindestens **120 GB** wählen (Umgebung und Gewichte 45–60 GB, dazu ~2,4 GB pro Trainings-Checkpoint, 20 pro Lauf). Nach dem ersten SSH-Login mit `df -h && lsblk` prüfen, wo der große Speicher hängt (oft `/root/data`, `/data` oder `/workspace`), und diesen Pfad (z. B. `/root/data/nexarm`) als `REMOTE_DIR` in `cloud/.env` eintragen.
- **Kostenfalle:** Bei Minutenabrechnung stoppt auf AI Galaxy **nur `结束` (End/Release)** die Abrechnung — ein normales **`关机` (Shut Down)** läuft kostenpflichtig weiter!

---

## 3. SSH-Key einmalig einrichten & `cloud/.env` ausfüllen

1. `nexarm-f3a\cloud\.env.example` nach `nexarm-f3a\cloud\.env` kopieren (wird per `.gitignore` ignoriert) und `SSH_HOST`, `SSH_PORT`, `REMOTE_DIR`, `HF_TOKEN` eintragen.
2. Einmalig in PowerShell einen SSH-Key anlegen (falls noch nicht vorhanden) und mit dem Start-Passwort aus der AI-Galaxy-Konsole hochladen:

```powershell
if (!(Test-Path "$env:USERPROFILE\.ssh\id_ed25519")) { ssh-keygen -t ed25519 -N '""' -f "$env:USERPROFILE\.ssh\id_ed25519" }
Get-Content "$env:USERPROFILE\.ssh\id_ed25519.pub" | ssh -p <SSH_PORT> root@<SSH_HOST> "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
```

*(Falls AI Galaxy intern einen HF-Mirror anbietet, kannst du ihn alternativ testen; Standard in `.env.example` ist `HF_ENDPOINT=https://hf-mirror.com` mit `HF_HUB_DISABLE_XET=1` für `huggingface-hub==2.4.0`.)*

---

## 4. Ablauf: Setup, Server, Dry-Run, Execute & LoRA-Training

Alle Befehle aus dem Ordner `nexarm-f3a\` (über `shell.cmd`):

```powershell
# 1. Status / SSH / GPU / freien Speicher prüfen
python cloud\galaxy.py status

# 2. Umgebung installieren & ~25 GB Gewichte herunterladen (auf CPU-Host mit --cpu)
python cloud\galaxy.py setup

# 3. Server in tmux starten & SSH-Tunnel nach http://127.0.0.1:8000 öffnen
python cloud\galaxy.py up --joint-map config\so101_mapping.json
# (Basis-Checkpoint ohne Adapter: --joint-map config\so101_mapping.json (SO-101-Frame) oder --no-joint-map ist Pflicht)
# (Mit trainiertem Adapter: python cloud\galaxy.py up --adapter outputs\lora\nexarm_lora\pretrained_model)
# (Adapter eines Trainingslaufs auf der Instanz: python cloud\galaxy.py up --adapter-run chess_pawn)
# (Auf 32 GB GPU optional: --text-encoder-on-cpu)
# (Optional --compile: torch.compile fuer VAE, Text-Encoder und DiT; nicht mit --text-encoder-on-cpu)
```

Bevor `/health` „ready“ meldet, rechnet der Server zwei Dummy-Pläne (Warmup). Mit `--compile` dauert der erste davon einige Minuten. `galaxy.py up` zeigt danach die Warmup-Zeiten an, z. B. `Warmup plans: 95.20 s, 1.31 s`. Die letzte Zahl ist die Rechenzeit pro Plan im Dauerbetrieb. So lässt sich `--compile` direkt mit einem Start ohne `--compile` vergleichen (vorher ~1,8 s auf der A100). Ob es schneller ist, ist noch nicht gemessen. Wenn der Compile fehlschlägt, bricht `galaxy.py up` mit dem Fehler aus `/health` ab. Dann `up` ohne `--compile` erneut starten.

In einem zweiten Fenster (`shell.cmd` oder Doppelklick auf die `.cmd`-Launcher):

```powershell
# 4. Tunnel & Server ohne Arm testen
python cloud\client.py --fake-robot --task "put the small box on top of the big box"

# 5. Dry-Run am echten Arm (sendet KEINE Bewegungen, prüft Kamera/Kalibrierung/Pläne)
7-inference-dryrun.cmd

# 6. Echte Bewegung (erst nach erfolgreichem Dry-Run & gesetzten Limits!)
8-inference-execute.cmd
```

**Startpose (`--home`, in beiden Launchern aktiv):** Vor dem ersten Plan fährt der Client den Arm langsam (Spitze 15 °/s, Greifer 30 %/s, Halbkosinus-Profil) in die Trainings-Startpose. Das ist `start_pose` in `config\joint_limits.json`: der Median der ersten Frames aller Trainings-Episoden, erzeugt von `python cloud\make_joint_limits.py <Datensatz-Ordner>`. Danach prüft er, ob die Pose erreicht wurde (±8°, Greifer ±15). Folgt der Arm unterwegs nicht (Abweichung > `--arm-jump`, von einer zweiten Messung bestätigt), hält er an der gemessenen Position an und der Lauf endet. Im Dry-Run wird die Fahrt nur angezeigt. Eigene Pose: `--home-pose "pan,lift,elbow,wrist_flex,wrist_roll,gripper"`. Tempo: `--home-speed`, `--home-gripper-speed`. Die Fahrt gehört nicht zur Bild-Historie des Modells. `review_run.py` zeigt sie als `home:`-Zeile an.

Hintergrund: Starts außerhalb des Trainingsbereichs (z. B. aus der eingeklappten Ruhepose) stoppt der Range-Guard sofort, und das Modell hat für solche Posen keine Demonstrationen.

### LoRA-Training auf deinen Aufnahmen & Offline-Auswertung

```powershell
# A800 (40G, Default batch_size=2):
python cloud\galaxy.py train --dataset "H:\Meine Ablage\02_ARBEIT_&_PROJEKTE\FluxAction\lerobot\local\<DEIN_DATASET>"

# RTX 5090 (32G):
python cloud\galaxy.py train --dataset "..." --batch-size 1

python cloud\galaxy.py logs
python cloud\galaxy.py curves
python cloud\galaxy.py fetch

# Offline-Vergleich gegen zurückgehaltene Episoden (wenn Server über `up` läuft):
python cloud\replay_eval.py --dataset "H:\...\<DEIN_DATASET>" --episodes 14 15 16 17
```

### Training auf `nexarm_chess_v2_so101` (Plan B1, Real-only)

Datensatz: [`Mario12355/nexarm_chess_v2_so101`](https://huggingface.co/datasets/Mario12355/nexarm_chess_v2_so101),
90 Episoden mit drei Befehlen: `move the white pawn from d2 to d4` (30 Episoden), `… from e2 to e4` (27) und
`… from f2 to f4` (33). Eine geprüfte Kopie liegt unter `HF_LEROBOT_HOME\local\nexarm_chess_v2_so101`;
alle Dateien stimmen per SHA-256 mit HF-Revision `89341499` überein.

**Besonderheit: SO-101-Frame.** `state` und `action` sind pro Gelenk umgerechnet:
`q_so101 = s·k·q_nexarm + o` (`meta/so101_mapping.json`, Kopie in `config/so101_mapping.json`). Bei
shoulder_lift, elbow_flex und Greifer ist das Vorzeichen gedreht. Der Grund: Beim Finetuning normalisiert
LeRobot mit den Quantilen des Checkpoints, nicht mit denen des Datensatzes. Die Umrechnung passt zur
Checkpoint-Revision `e2584b26` („statistics for current LeRobot calibration“). Darauf ist `setup_remote.sh`
jetzt gepinnt. Vorher stand dort `c9e13b2a` mit den Statistiken der alten Kalibrierung (shoulder_lift 85…184°).

```powershell
# 1. Instanz starten (A100/A800 40 GB: Batch 2; RTX 5090: --batch-size 1), cloud\.env eintragen
python cloud\galaxy.py status

# 2. Setup: holt Revision e2584b26 und prüft danach die Statistik.
#    Erwartete Zeile: "statistics OK: current LeRobot calibration". Auf einer Platte mit fertigem
#    Setup geht das schnell; die 14 GB Gewichte sind in beiden Revisionen identisch.
python cloud\galaxy.py setup

# 3. Training starten (lädt ~1 GB hoch). Vor dem Start vergleicht galaxy.py die Checkpoint-Quantile
#    mit denen, für die der Datensatz umgerechnet wurde. Bei Abweichung startet nichts.
python cloud\galaxy.py train --dataset "H:\Meine Ablage\01_STUDIUM_HKA\03_WS_26_27_Shenzhen\Reinforcement_Learning\FluxAction\lerobot\local\nexarm_chess_v2_so101" --run chess_v2_b1 --max-eval-samples 600

# 4. Beobachten: Loss-Tabelle und Eval-Loss alle 500 Microsteps; Checkpoints ebenfalls alle 500
python cloud\galaxy.py logs
python cloud\galaxy.py curves --run chess_v2_b1

# 5. Adapter holen. fetch legt so101_mapping.json neben den Adapter (Ausgabe: "Joint frame: SO-101 ...").
python cloud\galaxy.py fetch --run chess_v2_b1
```

- **Umfang:** Das BFL-Rezept hat Batch 2 × Accumulation 4 und 10 000 Microsteps = 2 500 Updates. Das Log zeigt
  am Ende `epch:0.84` (bezogen auf 23 935 Trainingsframes). Weil flux3 pro Episode die ersten 8 und die letzten 42
  Frames nicht als Startpunkt nimmt, ist das ≈ 1 Durchgang über die 20 385 nutzbaren Fenster.
- **Evaluation:** Ohne `--max-eval-samples` prüft das Rezept alle 500 Schritte alle ~4 950 Eval-Fenster, was so lange
  dauern kann wie das Training. Empfehlung: `--max-eval-samples 600`. Ein abgebrochener Lauf geht mit `--resume` bis zum
  ursprünglichen Ziel weiter. Fällt der Eval-Loss am Ende noch deutlich, braucht es einen neuen Lauf mit
  `--steps` (z. B. `--run chess_v2_b1_20k --steps 20000`).
- **Eval-Split:** Die letzten 20 % jedes Befehls, also Episoden 40–45 (e2), 70–75 (d2) und 83–89 (f2):
  71 Episoden fürs Training, 19 für die Evaluation.

**Danach testen.** Der Server rechnet den Gelenk-Frame selbst um. Client, Range Guard, `--home`, Logs und
Sim bleiben in NexArm-Grad. Seinen Frame findet der Server am Adapter (`so101_mapping.json` daneben oder
das Trainings-Dataset aus `train_config.json`). Kann er ihn nicht bestimmen, startet er nicht.
`galaxy.py up` und der Client zeigen den Frame an. Vor einem Realtest muss dort
`joint frame: so101_mapping.json (sign flipped: shoulder_lift, elbow_flex, gripper)` stehen.

```powershell
python cloud\galaxy.py up --adapter-run chess_v2_b1          # direkt aus dem Lauf auf der Instanz
# oder lokal geholt: python cloud\galaxy.py up --adapter outputs\lora\chess_v2_b1\pretrained_model
python cloud\replay_eval.py --dataset "H:\...\local\nexarm_chess_v2_so101" --episodes 40 45 70 75 83 89   # einzelne Episoden, keine Bereiche
7-inference-dryrun.cmd --task "move the white pawn from d2 to d4"
```

- `config\joint_limits.json` stammt jetzt aus diesem Datensatz (`--quantiles`: q01…q99, in NexArm-Grad).
  Neue Startpose für `--home`: `[-2.4, 44.2, -35.9, 13.4, 0.5, 41.4]`; lift liegt im Bereich aller drei Befehle,
  der Median (52,0°) lag außerhalb der e2-Demonstrationen. Mit Min/Max wäre der Bereich durch
  Episoden aus der eingeklappten Parkpose so breit geworden, dass der Ellbogen bei −66° (Kollision in Run 3)
  durchgegangen wäre.
- **Sprachsteuerung richtig prüfen:** Jede Session enthält nur einen Befehl, und jede Episode startet in der
  Endpose der vorigen. Deshalb verrät die Startpose den Befehl (77 % Trefferquote, Zufall 37 %). Alle drei
  Befehle aus derselben Startpose (`--home`) testen; d2 ist der aussagekräftigste Test, weil die Startpose
  e2- und f2-Starts ähnelt. Der Eval-Loss deckt das nicht auf, weil die Eval-Episoden aus denselben Sessions
  stammen. Wählt der Arm immer denselben Bauern, folgt er der Startpose statt dem Text.
- B0 (Zero-Shot mit dem Basis-Checkpoint) im SO-101-Frame: `python cloud\galaxy.py up --joint-map config\so101_mapping.json`.
  Sim-Daten für B2/B3 liegen in NexArm-Grad vor und müssen vor dem Mischen mit dieser Datei umgerechnet werden.

---

## 5. MuJoCo-Simulation (`sim.py`)

Zum gefahrlosen Testen der Regelschleife mit Physik & gerenderten Bildern (ohne Hardware):

```powershell
git clone --depth 1 https://github.com/khanhthanhdev/lerobot-nexarm.git third_party\khanhthanhdev-lerobot-nexarm
git -C third_party\khanhthanhdev-lerobot-nexarm lfs pull --include "sim/assets/**"
```

Danach per Doppelklick `sim-test.cmd` (speichert Video nach `outputs\sim.mp4`).
Für einen reinen Bewegungstest **ohne GPU** lokal:

```powershell
uv run cloud\server.py --mock-sweep
# Im zweiten Fenster (Greifer-Chunk-Span für Sweep auf 0 setzen):
sim-test.cmd --chunk-gripper-span 0
```
