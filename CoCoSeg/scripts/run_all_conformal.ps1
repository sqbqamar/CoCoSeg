# Accuracy tables, score learning, calibration and evaluation for every dataset, after the training queue.
# Finished stages are cached, so the script can be started again at any time.
# Usage: powershell -File scripts\run_all_conformal.ps1 [-After <pid>] [-Only polyp,camus]
param([int]$After = 0, [string]$Only = 'polyp,camus,refuge,isic')
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = '..\.venv\Scripts\python.exe'
if ($After) { Wait-Process -Id $After -ErrorAction SilentlyContinue }
$last = @{ polyp = 'singleplain_ETIS-LaribPolypDB'; camus = 'singleplain_held'; refuge = 'singleplain_test'; isic = 'singleplain_test' }
$variants = @{ polyp = 'full,proportional,no_shift,image_scale,constant,symmetric'; camus = 'full,proportional,no_shift,image_scale,constant,symmetric'
               refuge = 'full,proportional,constant'; isic = 'full,proportional,constant' }
function Invoke-Step($log, $argv) { Write-Output "[$(Get-Date -Format HH:mm:ss)] $argv"; & $py -W ignore -u -m $argv.Split(' ') *> "logs\$log.log"; Write-Output "  exit $LASTEXITCODE"; Get-Content "logs\$log.log" -Tail 3 }
foreach ($d in $Only.Split(',')) {
    if (-not (Test-Path "results\predictions\$d\$($last[$d]).npz")) { Write-Output "$d`: predictions missing, skipped"; continue }
    $a = @{ polyp = 'polyp'; isic = 'isic'; camus = 'camus camus_official'; refuge = 'refuge refuge_official' }[$d]
    Invoke-Step "acc_$d" "cocoseg.accuracy $a"
    Invoke-Step "conf_$d" "cocoseg.run_conformal $d --variants $($variants[$d])"
    Invoke-Step "budget_$d" "cocoseg.budget $d"
    Invoke-Step "cert_$d" "cocoseg.certify $d --rows 50000"
    Invoke-Step "verify_$d" "cocoseg.verify_cert $d --pairs 24"
    Invoke-Step "eval_$d" "cocoseg.evaluate $d"
}
