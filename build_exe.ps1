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

& $Py -m PyInstaller `
    --noconfirm `
    --clean `
    --windowed `
    --onedir `
    --name "ChessScreenAssistant" `
    --hidden-import "chess.engine" `
    "main.py"

$ExePath = Join-Path $ProjectDir "dist\ChessScreenAssistant\ChessScreenAssistant.exe"
$DistDir = Join-Path $ProjectDir "dist\ChessScreenAssistant"

if (Test-Path (Join-Path $ProjectDir "config.json")) {
    Copy-Item (Join-Path $ProjectDir "config.json") (Join-Path $DistDir "config.json") -Force
}

if ($CreateShortcuts) {
    $WshShell = New-Object -ComObject WScript.Shell
    $DesktopLnk = Join-Path ([Environment]::GetFolderPath("Desktop")) "Chess Screen Assistant.lnk"
    $StartMenuLnk = Join-Path ([Environment]::GetFolderPath("Programs")) "Chess Screen Assistant.lnk"

    foreach ($lnkPath in @($DesktopLnk, $StartMenuLnk)) {
        $sc = $WshShell.CreateShortcut($lnkPath)
        $sc.TargetPath = $ExePath
        $sc.WorkingDirectory = $DistDir
        $sc.Description = "Local Chess Screen Assistant with Stockfish"
        $sc.Save()
    }
    Write-Output "Shortcuts created: Desktop and Start Menu."
}

Write-Output "Build complete: $ExePath"
