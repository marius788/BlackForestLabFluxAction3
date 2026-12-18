# MuJoCo V3

V3 baut auf dem kalibrierten V2-Profil `nexarm_chess_v2_so101` auf. Es übernimmt die Staunton-Figuren und ihre Kollisionskörper, Brettmaterialien, Gripper- und Kontaktphysik, Beleuchtung sowie die Szenen- und Handkamera. Die Handkamera behält ihre kalibrierte Montage am Arm. Die feste Szenenkamera übernimmt ihre V2-Pose relativ zur Armbasis als Ausgangswert. Wenn ihr die Kamera gegenüber dem Arm versetzt, muss diese Pose neu eingemessen werden.

## Messung vom 16.12.2026

Die [Messdatei](measurements.toml) verwendet Millimeter. Der Ursprung liegt auf der Tischplatte unter der ersten Drehachse. In der Ansicht `top` steht der Arm unten und die rote Kiste rechts oben, wie auf dem Foto. Nach der Achsenkonvention des NexArm zeigt **+X nach links**, **−Y zu den schwarzen Figuren** und **+Z nach oben**. Positive Drehwinkel laufen von oben gesehen gegen den Uhrzeigersinn.

| Bauteil | Breite × Tiefe | Mittelpunkt (X, Y) |
|---|---|---|
| Montageplatte | 168 × 120 mm | (0, 0) mm |
| Spielfläche | 288 × 288 mm | (+5, −256) mm |
| Brett mit Rahmen | 318 × 318 mm | (+5, −256) mm |
| Rote Auffangkiste außen | 90 × 140 mm | (−294, −365) mm |

Die Grundplatte schließt mit der Tischvorderkante bei Y = +60 mm ab. Ihr linker Rand liegt 300 mm von der linken Tischkante entfernt. Die 64 Felder haben ein Rastermaß von **36 mm**. Die Spielfläche ragt links um 65 mm und rechts um 55 mm über die Grundplatte hinaus. Der Abstand von der Plattenkante zur Spielfläche beträgt 52 mm, zum Rahmen 37 mm. `frame_mm` enthält die Randbreiten an den Linien a, h, 1 und 8. Die weißen Figuren stehen am Arm.

Die Kiste beginnt 95 mm rechts vom Außenrahmen und 355 mm hinter der Tischvorderkante. Die abgesenkte Vorderwand zeigt zum Arm. Die Kollisionsflächen verwenden vorläufig die Kontaktparameter des Bretts.

Über der Tischplatte liegt die Kontaktfläche des Bretts bei **22 mm**, die Oberkante der Kistenrückwand bei **75 mm**. Die weißen Stellwände sind etwa **495 mm** hoch. Ihre Positionen und Wandstärken sowie die Tischgröße sind geschätzt. Die weißen Wände dienen als optische Begrenzung. Die Montageplatte übernimmt 8 mm Dicke aus V2. Für die Kiste sind 35 mm an der Vorderkante, 3 mm Wandstärke und 4 mm Bodenstärke geschätzt. Unter `[board]` und `[board.magnet]` sind eine konservative, kurzreichweitige Magnetanziehung am Figurenfuß (`force_n = 0.18` N, Abklinglänge `2,5 mm`), das leichte Scharnier-Gefälle der `d|e`-Klappfalte (`hinge_tent_deg = 0.35°`) sowie eine figurenspezifische 2-mm-Rahmenlippe (`rim_lip_mm = 2.0`) konfiguriert.

## Im nativen MuJoCo-Viewer öffnen

In PowerShell aus dem Repository-Ordner `LeRobot` starten.

```powershell
uv run --project .\nexarm-f3a\plugin --no-sync --with mujoco .\nexarm-f3a\sim_v3\build_scene.py --view
```

Der Befehl erzeugt `nexarm-f3a/sim_v3/outputs/chess_v3.mjb` und öffnet ein MuJoCo-Fenster mit den Kameras `scene` und `wrist`. Ohne `--view` erzeugt er nur die Modelldatei. Die MJB enthält die kompilierten Meshes und Texturen. Zum erneuten Öffnen dieselbe MuJoCo-Version verwenden.

```powershell
uv run --project .\nexarm-f3a\plugin --no-sync --with mujoco python -m mujoco.viewer --mjcf=.\nexarm-f3a\sim_v3\outputs\chess_v3.mjb
```

Nach Änderungen an den Messwerten den ersten Befehl erneut ausführen. Das optionale V2-Detailprofil lässt sich mit `--camera-config .\nexarm-f3a\config\sim_camera_detail.json` laden.

## Kamerabild mit V2-Bildverarbeitung

Fischauge, optischer Mittelpunkt, Farbkorrektur, Rauschen und kameraspezifische Beleuchtung werden im Python-Kamerapfad angewendet. Die V2-Szenenkamera erfasst in der Startpose das Brett und den Arm. Die gesamte Kiste ist in der Draufsicht `top` sichtbar. Für diese Ansichten V3 im Browser-Studio öffnen.

```powershell
uv run --project .\nexarm-f3a\plugin --no-sync --with mujoco --with fastapi --with uvicorn python .\nexarm-f3a\cloud\sim_web.py --profile v3
```
