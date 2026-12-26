# Übergabe an Louis

Stand: 26.12.2026

**Worum es geht:** Bei Queens Kiss greift der Arm die Dame, stößt mit ihr den König um und stellt sie auf sein Feld. Danach wirft er den König in die Kiste. Am echten Arm klappt das bisher für ein festes Feldpaar: Dame auf d5, König auf e5. Gerade arbeiten wir daran, dass beide Felder frei wählbar sind.

**Was jetzt ansteht:** ein Kontrolllauf auf `sztu-gpu`, 20 bis 30 Minuten. Er klärt, ob unser RL wirklich etwas beiträgt. Von unterwegs ist der Server nicht erreichbar, deshalb geht der Lauf an dich.

## 1. Kontrolllauf starten

Du brauchst nur einen eigenen Account auf `sztu-gpu`, der GPU-Jobs starten darf. **Schreibrechte in unserem Projektordner sind nicht nötig:** Du liest dort nur und arbeitest in einer eigenen Kopie.

**Schritt 1: Kopie anlegen** (auf dem Server, einmalig)

```bash
SRC=/data/keckmarius/queens_kiss
export QK_ROOT=$HOME/queens_kiss
mkdir -p $QK_ROOT/logs
tar -C $SRC --exclude=nexarm-f3a/outputs -cf - Schach lab12 nexarm-f3a | tar -C $QK_ROOT -xf -
sed -i "s#/data/keckmarius/queens_kiss/logs#$QK_ROOT/logs#" $QK_ROOT/nexarm-f3a/rl/slurm/*.sbatch
mkdir -p $QK_ROOT/nexarm-f3a/outputs/rl
ln -s $SRC/nexarm-f3a/outputs/rl/qk_goal_no_track_bc $SRC/nexarm-f3a/outputs/rl/qk_goal_no_track_demos.npz $QK_ROOT/nexarm-f3a/outputs/rl/
```

`sed` leitet die Protokolle in deinen Ordner um. Die letzte Zeile verlinkt Startnetz und Demos (1,7 GB), statt sie zu kopieren.

**Schritt 2: Lauf starten**

```bash
tmux new-session -d -s qk_keepalive "sleep 2h"    # hält deine Anmeldung offen, sonst können Prozesse des Laufs abbrechen
export QK_ROOT=$HOME/queens_kiss QK_INIT=qk_goal_no_track_bc QK_TEST_PAIRS="test new"
cd $QK_ROOT/nexarm-f3a/rl/slurm
sbatch -p gpu0 --array=0 --cpus-per-task=24 --mem=64G --time=00:50:00 \
    -J qk_g_control --export=ALL,QK_RUN_NAME=qk_goal_no_track_demos_only qk_goal.sbatch practice \
    --share 0 --rounds 20 --episodes 24 --demos outputs/rl/qk_goal_no_track_demos.npz
squeue --me
```

`--share 0` ist der einzige inhaltliche Unterschied zum großen Lauf: Das Netz lernt nur aus Demos, nicht aus eigenen Versuchen. Die Option ist am Laptop getestet, der ganze Ablauf mit eigener Kopie auf dem Server noch nicht. Kommt irgendwo `Permission denied`, melde dich, dann müssen wir die Rechte anpassen.

**Schritt 3: Ergebnis ablesen**, wenn der Job fertig ist

```bash
grep "^policy (" $HOME/queens_kiss/logs/qk_g_control_*_0.log
```

Die erste Zeile gilt für fünf Testpaare, die zweite für 200 Feldpaare, die das Netz nie gesehen hat. Entscheidend ist die zweite. Als Faustregel:

| Erfolg in der zweiten Zeile | Bedeutung |
|---|---|
| etwa 74 % oder mehr | Die eigenen Versuche haben nichts beigetragen. Der Gewinn kam vom längeren Lernen aus Demos. |
| unter etwa 62 % | Die eigenen Versuche helfen. |
| dazwischen | Unklar, dann braucht es einen zweiten Seed. |

**Danach bitte zurückschicken** (zusammen gut 1 MB): `final_test.json`, `final_new.json`, `hist.json` und `best.pt` aus `$HOME/queens_kiss/nexarm-f3a/outputs/rl/qk_goal_no_track_demos_only/seed0/`.

## 2. Was wir schon haben

| Baustein | Stand |
|---|---|
| **Queens Kiss d5→e5 am echten Arm** | Am 24.12. waren 4 von 7 Läufen komplett erfolgreich, die letzten drei in Folge. Startbefehl: [Bester Stand vom 24.12.2026](nexarm-f3a/README.md#bester-stand-vom-24122026) |
| **Berechnete Bahn für freie Felder** | Funktioniert ohne eigene Demo für 2559 von 3660 Feldpaaren. In der Simulation gelingen 93 bis 98 %, am Arm ist sie noch nicht gefahren. |

Die Aufgabe am Arm läuft in drei Stufen: Modell 1 greift die Dame, stößt den König um und stellt die Dame ab. Dann misst die Brettkamera, wo der König liegt. Modell 2 greift ihn und wirft ihn in die Kiste. Die Arbeit an freien Feldern betrifft bisher nur Modell 1.

### Trainierte Modelle

Alle liegen auf GitHub im Ordner `nexarm-f3a/policies/queens_kiss_v2/`. Für die Aufgabe am Arm (Branch `main`):

| Modell | Was es macht | Ergebnis | Datei |
|---|---|---|---|
| **Modell 1, aktuell** | Dame greifen, König umstoßen, Dame abstellen (nur d5→e5) | Echter Arm: 4 von 7 Läufen komplett erfolgreich | `qk_real_sharp/seed2/policy.pt` |
| Modell 1, älter | Dasselbe. Braucht am Arm zwei Handkorrekturen, ist aber noch die Voreinstellung des Startskripts | Simulation: 76 % für die ganze Aufgabe | `qk_residual/seed4/policy.pt` |
| **Königsmessung** | Erkennt im Bild der Brettkamera, ob der König liegt und wo | 49 von 49 zurückgehaltenen echten Bildern richtig als stehend oder liegend erkannt | `vision/julius_b_e003.pt` |
| **Modell 2** | König greifen und in die Kiste werfen | Simulation: 81 %, ohne RL 72 % (bei 5 mm und 10° Messfehler) | `qk_p2_residual/seed0/policy.pt` |

Weitere Vergleichsmodelle mit Ergebnissen: [Modellübersicht](nexarm-f3a/policies/queens_kiss_v2/README.md).

Für freie Felder (nur im Branch `feature/qk-goal`, bisher nur in der Simulation gefahren):

| Modell | Ergebnis | Datei |
|---|---|---|
| Netz auf der berechneten Bahn | 92 % auf fünf Testpaaren. Die Bahn allein schafft 98 %, das RL bringt hier also keinen Gewinn | `qk_goal/seed0/policy.pt` |
| **Netz ohne Bahn** | 88 % auf den Testpaaren, 74 % auf Feldern, die es nie gesehen hat. Darum geht es im Kontrolllauf | `qk_goal_no_track/seed0/policy.pt` |

## 3. Woran wir gerade arbeiten

Das RL soll neue Felder selbst beherrschen und nicht nur einer berechneten Bahn folgen. Dafür fährt das Netz ohne Bahn, nur mit Kamerabildern, Gelenkwinkeln, einer Uhr und den beiden Feldern:

1. Es lernt zuerst aus 600 Demos auf 200 Feldpaaren. Die Demos stammen aus der Simulation.
2. Dann übt es 1662 Feldpaare in der Simulation und lernt aus seinen besten eigenen Versuchen.

Ergebnis des großen Laufs vom 26.12. (ein Seed, 200 Episoden je Wert). Erfolg heißt: König liegt, Dame steht auf seinem Feld.

| Erfolg in der Simulation | 5 Testpaare | 200 nie gesehene Paare |
|---|---|---|
| nur Demos | 53 % | 23 % |
| nach dem Üben | 88 % | 74 % |
| berechnete Bahn | 98 % | 93 % |

Von den 53 Fehlversuchen auf den neuen Paaren scheitern 31 erst am genauen Abstellen der Dame, 20 schon am Greifen.

**Warum das noch kein Beleg für das RL ist:**

- Das Netz „nur Demos“ ist kaum trainiert. Unsere Auswahlregel hat den Stand nach 500 von 40 000 Lernschritten genommen.
- Der Sprung kam ganz am Anfang des Übens, als der Lernstoff noch zu über 90 % aus Demos bestand.
- Je mehr eigene Versuche dazukamen, desto schlechter wurde das Netz: von 83 % auf rund 50 %. Die Werte in der Tabelle stammen vom besten Stand davor.

## 4. Wie es danach weitergeht

1. Bringen die eigenen Versuche etwas, wären zwei weitere Seeds dran. Bringen sie nichts, muss das Üben umgebaut werden. Das stimmen wir nach dem Kontrolllauf ab.
2. Am Arm kommt zuerst die berechnete Bahn dran: Trockenlauf, dann ohne König, dann mit König. In der Simulation fällt der König zu leicht. Ob der Stoß reicht, zeigt nur der Arm.
3. Das Netz ohne Bahn darf erst an den Arm, wenn es an echten Kamerabildern geprüft ist.
4. Für Könige abseits von e5 sind Messung und Modell 2 noch nicht geprüft.

## 5. Wo alles liegt

| Was | Wo |
|---|---|
| Stand, der am Arm läuft | Branch `main` |
| Code für freie Felder | Branch [`feature/qk-goal`](https://github.com/marius788/BlackForestLabFluxAction3/tree/feature/qk-goal), Dateien `nexarm-f3a/rl/qk_goal_*.py` |
| Ausführliche Doku mit allen Zahlen | [`nexarm-f3a/docs/qk_goal.md`](https://github.com/marius788/BlackForestLabFluxAction3/blob/feature/qk-goal/nexarm-f3a/docs/qk_goal.md) in diesem Branch |
| Trainierte Modelle | siehe Abschnitt 2 |
| Protokolle der Jobs | `/data/keckmarius/queens_kiss/logs/` |
| Einrichtung am eigenen Rechner | [README](README.md#installation) |

## 6. Bitte beachten

- **`sync_to_sztu.sh` zielt ohne Angabe auf unseren Projektordner.** Für eigene Änderungen vorher `REMOTE` auf deinen Ordner setzen und den Branch `feature/qk-goal` benutzen. Auf `main` fehlt der Code für freie Felder.
- Von unseren Läufen belegt immer nur einer eine GPU.
- Am Arm immer zuerst mit `-DryRun` starten und nie unbeaufsichtigt fahren lassen.
- Bestehende Modelle, Git-Tags und Startbefehle nicht verändern. Neue Logik kommt möglichst in neue Dateien.
