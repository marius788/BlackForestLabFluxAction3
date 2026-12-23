param(
    [string]$QkPolicy = "policies/queens_kiss_v2/qk_residual/seed4/policy.pt",
    [string]$QkModel2 = "policies/queens_kiss_v2/qk_p2_residual/seed0/policy.pt",
    [string]$QkVisionWeights = "policies/queens_kiss_v2/vision/julius_b_e003.pt",
    [string]$QkCalibration = "vision/configs/scene_20261223_1848_empty.json",
    [string]$QkPark = "start",
    [string]$QkPushSteps = "62,70",
    [string]$QkPlaceShift = "17,22",
    [string]$ServerUrl = "http://127.0.0.1:8000",
    [string]$Task = "Queens Kiss",
    [string]$JointLimits = "config\joint_limits_qk.json",
    [int]$Duration = 150,
    [int]$Timeout = 20,
    [string]$SceneSize = "640x480",
    [int]$History = 2,
    [int]$ArmJump = 25,
    [int]$GripperJump = 100,
    [int]$ChunkGripperSpan = 100,
    [string]$RangeMargin = "5.05",
    [string]$RunPrefix = "qk3_park_",
    [string]$RunName = "",
    [int]$ReadyTimeoutSec = 120,
    [switch]$ServerOnly,
    [switch]$ClientOnly,
    [switch]$DryRun,
    [switch]$Live,
    [switch]$Once
)

$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir
$env:HF_LEROBOT_HOME = Join-Path $RootDir "outputs"
New-Item -ItemType Directory -Force $env:HF_LEROBOT_HOME | Out-Null  # missing in a fresh clone, _env.cmd checks it

function Get-ServerHealth {
    param([string]$Url)
    try {
        return Invoke-RestMethod -Uri "$Url/health" -TimeoutSec 2 -ErrorAction Stop
    } catch {
        return $null
    }
}

function Get-NextRunDir {
    param(
        [string]$BaseRunsDir,
        [string]$Prefix
    )
    $maxNum = 0
    if (Test-Path $BaseRunsDir) {
        $pattern = "^" + [regex]::Escape($Prefix) + "(\d+)$"
        Get-ChildItem -Path $BaseRunsDir -Directory -ErrorAction SilentlyContinue | ForEach-Object {
            if ($_.Name -match $pattern) {
                $n = [int]$Matches[1]
                if ($n -gt $maxNum) {
                    $maxNum = $n
                }
            }
        }
    }
    $nextNum = $maxNum + 1
    $name = "{0}{1:D2}" -f $Prefix, $nextNum
    return "outputs\runs\$name"
}

function Quote-PsSingle {
    param([string]$Value)
    return "'" + ($Value -replace "'", "''") + "'"
}

# 1. Server pruefen oder in eigenem Fenster starten
$health = Get-ServerHealth -Url $ServerUrl
if ($null -ne $health -and $health.status -eq "ready") {
    Write-Host "Server laeuft bereits auf $ServerUrl (status: ready)." -ForegroundColor Green
    if ($health.model) {
        Write-Host "  Modell: $($health.model)"
    }
} else {
    if ($ClientOnly) {
        Write-Host "Fehler: Kein laufender Server unter $ServerUrl erreichbar (-ClientOnly aktiv)." -ForegroundColor Red
        exit 1
    }

    foreach ($reqFile in @("cloud\server.py", $QkPolicy, $QkModel2, $QkVisionWeights, $QkCalibration)) {
        if (-not (Test-Path $reqFile)) {
            Write-Host "Fehler: Datei nicht gefunden: $reqFile" -ForegroundColor Red
            exit 1
        }
    }

    Write-Host "Starte Queens-Kiss-Server in neuem Fenster (bitte offen lassen)..." -ForegroundColor Cyan
    $serverCommand = @(
        "`$Host.UI.RawUI.WindowTitle = 'NexArm - Queens Kiss Server (nicht schliessen)'"
        "Set-Location " + (Quote-PsSingle $RootDir)
        "uv run --project plugin --with mujoco --with fastapi --with uvicorn --with opencv-python-headless python cloud/server.py " +
            "--qk-policy " + (Quote-PsSingle $QkPolicy) + " " +
            "--qk-model2 " + (Quote-PsSingle $QkModel2) + " " +
            "--qk-vision-weights " + (Quote-PsSingle $QkVisionWeights) + " " +
            "--qk-calibration " + (Quote-PsSingle $QkCalibration) + " " +
            "--qk-park " + (Quote-PsSingle $QkPark) + " " +
            "--qk-push-steps " + (Quote-PsSingle $QkPushSteps) + " " +
            "--qk-place-shift " + (Quote-PsSingle $QkPlaceShift)
    ) -join "; "

    Start-Process -FilePath "powershell.exe" -WorkingDirectory $RootDir -ArgumentList @(
        "-NoProfile",
        "-NoExit",
        "-Command",
        $serverCommand
    ) | Out-Null

    Write-Host "Warte auf Server-Status 'ready' ($ServerUrl/health)..."
    $deadline = (Get-Date).AddSeconds($ReadyTimeoutSec)
    $ready = $false
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 1
        $health = Get-ServerHealth -Url $ServerUrl
        if ($null -ne $health) {
            if ($health.status -eq "ready") {
                $ready = $true
                break
            }
            if ($health.status -eq "error") {
                Write-Host "Server meldet Fehler: $($health.error)" -ForegroundColor Red
                exit 1
            }
        }
    }

    if (-not $ready) {
        Write-Host "Timeout: Server wurde innerhalb von $ReadyTimeoutSec s nicht 'ready'." -ForegroundColor Red
        exit 1
    }

    Write-Host "Server ist ready!" -ForegroundColor Green
    if ($health.model) {
        Write-Host "  Modell: $($health.model)"
    }
}

if ($health.qk_live) {
    $liveUrl = $ServerUrl.TrimEnd('/') + $health.qk_live
    Write-Host "Live-Ansicht: $liveUrl" -ForegroundColor Cyan
    if ($Live) {
        try {
            Start-Process $liveUrl
        } catch {
            Write-Warning "Browser konnte nicht geoeffnet werden. Link manuell aufrufen: $liveUrl"
        }
    }
} elseif ($Live) {
    Write-Warning "Der laufende Server meldet keine Queens-Kiss-Live-Ansicht. Bei einem alten Server das Serverfenster schliessen und neu starten."
}

if ($ServerOnly) {
    exit 0
}

# 2. Client-Lauf (oder mehrere Laeufe hintereinander mit automatischem Hochzaehlen)
$launcherName = if ($DryRun) { "7-inference-dryrun.cmd" } else { "8-inference-execute.cmd" }
$launcherPath = Join-Path $RootDir $launcherName
if (-not (Test-Path $launcherPath)) {
    Write-Host "Fehler: Launcher nicht gefunden: $launcherPath" -ForegroundColor Red
    exit 1
}

$runsBase = Join-Path $RootDir "outputs\runs"
$explicitRunUsed = $false

while ($true) {
    if ($RunName -ne "" -and -not $explicitRunUsed) {
        $recordDir = if ($RunName -match "[\\/]") { $RunName } else { "outputs\runs\$RunName" }
        $explicitRunUsed = $true
    } else {
        $recordDir = Get-NextRunDir -BaseRunsDir $runsBase -Prefix $RunPrefix
    }

    Write-Host ""
    Write-Host "====================================================================" -ForegroundColor Yellow
    Write-Host "Modus:            $(if ($DryRun) { 'DRY-RUN (keine Bewegung)' } else { 'EXECUTE (Arm bewegt sich!)' })"
    Write-Host "HF_LEROBOT_HOME:  $env:HF_LEROBOT_HOME"
    Write-Host "Record-Dir:       $recordDir"
    Write-Host "====================================================================" -ForegroundColor Yellow
    Write-Host ""

    & $launcherPath `
        --task $Task `
        --url $ServerUrl `
        --joint-limits $JointLimits `
        --duration $Duration `
        --timeout $Timeout `
        --scene-size $SceneSize `
        --history $History `
        --arm-jump $ArmJump `
        --gripper-jump $GripperJump `
        --chunk-gripper-span $ChunkGripperSpan `
        --range-margin $RangeMargin `
        --record-dir $recordDir

    $exitCode = $LASTEXITCODE
    if ($Once) {
        exit $exitCode
    }

    Write-Host ""
    $again = Read-Host "Noch einen Lauf mit naechster Nummer starten? (Server bleibt offen) [j/N]"
    if ($again -notmatch "^[jJyY]") {
        exit $exitCode
    }
}
