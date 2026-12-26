# Queens Kiss auf freien Feldern, Phase 1: Die Dame stoesst den Koenig um und steht danach auf seinem Feld.
#
#   tools\run_qk_goal.ps1 -Pair d4c5 -DryRun                          # keine Bewegung
#   tools\run_qk_goal.ps1 -Pair d4c5                                  # nur die berechnete Bahn, Arm bewegt sich
#   tools\run_qk_goal.ps1 -Pair d4c5 -Policy outputs\rl\qk_goal\seed0\best.pt
#
# -Pair: erst das Feld der Dame, dann das Feld des Koenigs. Ein laufender Server passt fuer alle Feldpaare.
# Der Start fuer d5 -> e5 mit Koenig in die Kiste bleibt tools\run_queens_kiss.ps1.
param(
    [Parameter(Mandatory = $true)][string]$Pair,
    [string]$Policy = "",
    [string]$ServerUrl = "http://127.0.0.1:8000",
    [int]$Duration = 30,
    [string]$RunName = "",
    [int]$ReadyTimeoutSec = 120,
    [switch]$DryRun,
    [switch]$ServerOnly
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir
$env:HF_LEROBOT_HOME = Join-Path $RootDir "outputs"
New-Item -ItemType Directory -Force $env:HF_LEROBOT_HOME | Out-Null

function Get-ServerHealth {
    try {
        return Invoke-RestMethod -Uri "$ServerUrl/health" -TimeoutSec 2 -ErrorAction Stop
    } catch {
        return $null
    }
}

# 1. Feldpaar pruefen, bevor irgendetwas startet
$letters = ($Pair.ToLower() -replace "[^a-h1-8]", "")
if ($letters -notmatch "^[a-h][1-8][a-h][1-8]$") {
    Write-Host "Fehler: -Pair braucht zwei Felder, zum Beispiel d4c5." -ForegroundColor Red
    exit 1
}
$queen, $king = $letters.Substring(0, 2), $letters.Substring(2, 2)
$python = Join-Path $RootDir "plugin\.venv\Scripts\python.exe"
$check = & $python "rl\qk_goal_tracks.py" show $queen $king
if ($LASTEXITCODE -ne 0) {
    Write-Host "Fehler: $queen -> $king geht nicht. $($check | Select-Object -Last 1)" -ForegroundColor Red
    exit 1
}
$wanted = "qk goal: computed track only (cpu)"
if ($Policy -ne "") {
    if (-not (Test-Path $Policy)) {
        Write-Host "Fehler: Policy nicht gefunden: $Policy" -ForegroundColor Red
        exit 1
    }
    $file = Get-Item $Policy
    $wanted = "qk goal: policy $($file.Directory.Name)/$($file.Name) (cpu)"
}

# 2. Server pruefen oder in eigenem Fenster starten
$health = Get-ServerHealth
if ($null -eq $health) {
    Write-Host "Starte Server in neuem Fenster (bitte offen lassen)..." -ForegroundColor Cyan
    $port = ([Uri]$ServerUrl).Port
    $policyArgs = if ($Policy -ne "") { " --qk-policy '" + $file.FullName.Replace("'", "''") + "'" } else { "" }
    $serverCommand = "`$Host.UI.RawUI.WindowTitle = 'NexArm - Queens Kiss freie Felder (nicht schliessen)'; " +
        "Set-Location '" + $RootDir.Replace("'", "''") + "'; " +
        "uv run --project plugin --with mujoco --with fastapi --with uvicorn --with opencv-python-headless " +
        "python cloud/server.py --qk-goal --port $port$policyArgs"
    Start-Process -FilePath "powershell.exe" -WorkingDirectory $RootDir -ArgumentList @(
        "-NoProfile", "-NoExit", "-Command", $serverCommand) | Out-Null
}
$deadline = (Get-Date).AddSeconds($ReadyTimeoutSec)
while ($null -eq $health -or $health.status -ne "ready") {
    if ($null -ne $health -and $health.status -eq "error") {
        Write-Host "Server meldet Fehler: $($health.error)" -ForegroundColor Red
        exit 1
    }
    if ((Get-Date) -gt $deadline) {
        Write-Host "Timeout: Server wurde in $ReadyTimeoutSec s nicht 'ready'." -ForegroundColor Red
        exit 1
    }
    Start-Sleep -Seconds 1
    $health = Get-ServerHealth
}
# Ein anderer Server wuerde das Feldpaar ueberlesen und d5 -> e5 fahren.
if ($health.model -ne $wanted) {
    Write-Host "Fehler: Auf $ServerUrl laeuft '$($health.model)', gebraucht wird '$wanted'." -ForegroundColor Red
    Write-Host "Das alte Serverfenster schliessen und neu starten."
    exit 1
}
Write-Host "Server ist ready: $($health.model)" -ForegroundColor Green
if ($ServerOnly) {
    exit 0
}

# 3. Client-Lauf
if ($RunName -eq "") {
    $prefix = "qk_goal_$queen$king" + $(if ($DryRun) { "_dry_" } else { "_" })
    $number = 1
    while (Test-Path ("outputs\runs\{0}{1:D2}" -f $prefix, $number)) {
        $number++
    }
    $RunName = "{0}{1:D2}" -f $prefix, $number
}
Write-Host ""
Write-Host "====================================================================" -ForegroundColor Yellow
Write-Host "Dame $queen -> Koenig $king"
Write-Host "Modus:       $(if ($DryRun) { 'DRY-RUN (keine Bewegung)' } else { 'EXECUTE (Arm bewegt sich!)' })"
Write-Host "Aufnahme:    outputs\runs\$RunName"
Write-Host "====================================================================" -ForegroundColor Yellow
Write-Host ""

# Der Schwung kommt als ein Plan mit 6 Befehlen, deshalb --chunk-arm-span 55.
$launcher = Join-Path $RootDir $(if ($DryRun) { "7-inference-dryrun.cmd" } else { "8-inference-execute.cmd" })
& $launcher `
    --task "Queens Kiss $queen $king" `
    --url $ServerUrl `
    --joint-limits "config\joint_limits_qk_goal.json" `
    --range-margin 5.05 `
    --duration $Duration `
    --timeout 20 `
    --scene-size 640x480 `
    --history 2 `
    --arm-jump 25 `
    --gripper-jump 100 `
    --chunk-arm-span 55 `
    --chunk-gripper-span 100 `
    --record-dir "outputs\runs\$RunName"
exit $LASTEXITCODE
