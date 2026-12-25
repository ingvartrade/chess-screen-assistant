param(
    [switch]$CreateShortcuts
)

$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectDir

$Py = Join-Path $ProjectDir ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    $Py = "python"
}

$IconPath = Join-Path $ProjectDir "assets\icon.ico"
$PyInstallerArgs = @(
    "-m", "PyInstaller",
    "--noconfirm",
    "--clean",
    "--windowed",
    "--onedir",
    "--name", "ChessScreenAssistant",
    "--hidden-import", "chess.engine"
)
if (Test-Path $IconPath) {
    $PyInstallerArgs += @("--icon", $IconPath, "--add-data", "$IconPath;assets")
}
$PyInstallerArgs += "main.py"

& $Py @PyInstallerArgs

$ExePath = Join-Path $ProjectDir "dist\ChessScreenAssistant\ChessScreenAssistant.exe"
$DistDir = Join-Path $ProjectDir "dist\ChessScreenAssistant"

foreach ($cfgFile in @("config.json", "piece_templates.npz")) {
    $srcFile = Join-Path $ProjectDir $cfgFile
    if (Test-Path $srcFile) {
        Copy-Item $srcFile (Join-Path $DistDir $cfgFile) -Force
    }
}

$DistIcon = Join-Path $DistDir "assets\icon.ico"
if (Test-Path $IconPath) {
    New-Item -ItemType Directory -Path (Join-Path $DistDir "assets") -Force | Out-Null
    Copy-Item $IconPath $DistIcon -Force
}

if ($CreateShortcuts) {
    $WshShell = New-Object -ComObject WScript.Shell
    $DesktopLnk = Join-Path ([Environment]::GetFolderPath("Desktop")) "Chess Screen Assistant.lnk"
    $StartMenuLnk = Join-Path ([Environment]::GetFolderPath("Programs")) "Chess Screen Assistant.lnk"

    foreach ($lnkPath in @($DesktopLnk, $StartMenuLnk)) {
        if (Test-Path $lnkPath) {
            Remove-Item $lnkPath -Force
        }
        $sc = $WshShell.CreateShortcut($lnkPath)
        $sc.TargetPath = $ExePath
        $sc.WorkingDirectory = $DistDir
        if (Test-Path $DistIcon) {
            $sc.IconLocation = "$DistIcon,0"
        } else {
            $sc.IconLocation = "$ExePath,0"
        }
        $sc.Description = "Local Chess Screen Assistant with Stockfish"
        $sc.Save()
    }
    # Notify Windows Explorer to refresh desktop shortcut icons immediately.
    if (Test-Path "$env:SystemRoot\System32\ie4uinit.exe") {
        & "$env:SystemRoot\System32\ie4uinit.exe" -show 2>$null
    }
    Write-Output "Shortcuts created: Desktop and Start Menu."
}

Write-Output "Build complete: $ExePath"
