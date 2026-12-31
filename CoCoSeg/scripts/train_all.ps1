# Trains every segmenter in turn; each run is resumable and pauses on low battery.
# Usage: powershell -File scripts\train_all.ps1 [-After <pid>]
param([int]$After = 0)
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = '..\.venv\Scripts\python.exe'
if ($After) { Wait-Process -Id $After -ErrorAction SilentlyContinue }
function Invoke-Step($log, $argv) { Write-Output "[$(Get-Date -Format HH:mm:ss)] $argv"; & $py -u -m $argv.Split(' ') *> "logs\$log.log"; Write-Output "  exit $LASTEXITCODE"; Get-Content "logs\$log.log" -Tail 3 }
if (-not (Test-Path results\predictions\polyp\singleplain_CVC-300.npz)) { Invoke-Step 'seg_polyp' 'cocoseg.run_seg polyp' }
if (-not (Test-Path data\processed\refuge_test_full.npz)) { Invoke-Step 'prep_refuge' 'cocoseg.prepare refuge' }
Invoke-Step 'seg_camus' 'cocoseg.run_seg camus'
Invoke-Step 'seg_camus_official' 'cocoseg.run_seg camus --official'
Invoke-Step 'seg_refuge' 'cocoseg.run_seg refuge'
Invoke-Step 'seg_refuge_official' 'cocoseg.run_seg refuge --official'
Invoke-Step 'prep_isic' 'cocoseg.prepare isic'
Invoke-Step 'seg_isic' 'cocoseg.run_seg isic --folds 3'

