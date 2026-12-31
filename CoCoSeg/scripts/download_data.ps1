# Downloads the public datasets used in the paper into data\raw\<dataset>.
# Usage: powershell -File scripts\download_data.ps1 [-Only polyp,camus,refuge,isic]
param([string[]]$Only = @('polyp', 'camus', 'refuge', 'isic'))

$ErrorActionPreference = 'Continue'
$root = Join-Path (Split-Path $PSScriptRoot -Parent) 'data\raw'
$py = Join-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) '.venv\Scripts\python.exe'

function Get-RemoteFile($url, $dir, $name) {
    New-Item -ItemType Directory -Force $dir | Out-Null
    $out = Join-Path $dir $name
    Write-Output "[$(Get-Date -Format HH:mm:ss)] $name"
    # -C - resumes a partial file after a dropped connection
    curl.exe -L -sS --fail --retry 8 --retry-delay 10 -C - -o $out $url
    if ($LASTEXITCODE -ne 0) { Write-Output "  FAILED ($LASTEXITCODE): $url" }
    else { Write-Output ("  ok {0:N1} MB" -f ((Get-Item $out).Length / 1MB)) }
}

if ($Only -contains 'polyp') {
    # PraNet split: 1450 training images, five test sets
    $g = 'https://drive.usercontent.google.com/download?export=download&confirm=t&id='
    Get-RemoteFile ($g + '1lODorfB33jbd-im-qrtUgWnZXxB94F55') "$root\polyp" 'TrainDataset.zip'
    Get-RemoteFile ($g + '1o8OfBvYE6K-EpDyvzsmMPndnUMwb540R') "$root\polyp" 'TestDataset.zip'
}
if ($Only -contains 'camus') {
    $h = 'https://huggingface.co/datasets/MedOtter/CAMUS/resolve/main/'
    Get-RemoteFile ($h + 'README.md') "$root\camus" 'README.md'
    foreach ($s in 'train', 'validation', 'test') {
        Get-RemoteFile ($h + "ed_es/$s-00000-of-00001.parquet") "$root\camus" "$s.parquet"
    }
}
if ($Only -contains 'refuge') {
    Write-Output "[$(Get-Date -Format HH:mm:ss)] REFUGE2"
    & $py -c "from huggingface_hub import snapshot_download; import sys; print(snapshot_download('UUUooUUU/REFUGE2', repo_type='dataset', local_dir=sys.argv[1], max_workers=4))" "$root\refuge"
}
if ($Only -contains 'isic') {
    $s3 = 'https://isic-archive.s3.amazonaws.com/challenges/2018/'
    foreach ($n in 'ISIC2018_Task1_Training_GroundTruth.zip', 'ISIC2018_Task1_Validation_GroundTruth.zip',
                   'ISIC2018_Task1_Test_GroundTruth.zip', 'ISIC2018_Task1-2_Validation_Input.zip',
                   'ISIC2018_Task1-2_Test_Input.zip', 'ISIC2018_Task1-2_Training_Input.zip') {
        Get-RemoteFile ($s3 + $n) "$root\isic2018" $n
    }
}
Write-Output "[$(Get-Date -Format HH:mm:ss)] done: $($Only -join ', ')"
