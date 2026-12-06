# Train LSTM (channel-mixing) va LSTM independent-channel tren GPU, 1000 Hz, 500 buoc.
#   -Test : chay thu 1 seed, 2 epoch de kiem tra va do toc do.
param([switch]$Test)

Set-Location (Join-Path $PSScriptRoot "..")
$env:PYTHONUNBUFFERED = "1"
New-Item -ItemType Directory -Force results\logs | Out-Null

function Invoke-Py {
    param([string[]]$PyArgs)
    Write-Host ">>> python $($PyArgs -join ' ')" -ForegroundColor Cyan
    & python @PyArgs | Tee-Object -FilePath results\logs\lstm_ci_gpu.log -Append
    if ($LASTEXITCODE -ne 0) { Write-Host "LOI - dung lai." -ForegroundColor Red; exit 1 }
}

Invoke-Py @("-c", "import torch,sys; ok=torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0) if ok else 'KHONG THAY GPU'); sys.exit(0 if ok else 1)")

if ($Test) {
    Invoke-Py @("run_seeds.py", "--config", "configs/1000hz_lstm_ci.json", "--tag", "smoke_lstm_ci", "--epochs", "2", "--seeds", "0")
    exit 0
}

Invoke-Py @("run_seeds.py", "--config", "configs/1000hz_lstm.json", "--tag", "lstm_1000hz_gpu", "--seeds", "0-9")
Invoke-Py @("run_seeds.py", "--config", "configs/1000hz_lstm_ci.json", "--seeds", "0-9")
Invoke-Py @("scripts/run_perturbations.py", "--config", "configs/1000hz_lstm.json", "--model", "lstm", "--tag", "lstm_1000hz_gpu", "--seeds", "0-9")
Invoke-Py @("scripts/run_perturbations.py", "--config", "configs/1000hz_lstm_ci.json", "--model", "lstm_ci", "--tag", "lstm_ci_1000hz", "--seeds", "0-9")

$items = @(
    "results\Q2_1000hz\lstm_1000hz_gpu",
    "results\Q2_1000hz\lstm_ci_1000hz",
    "results\perturb_1000hz",
    "results\logs\lstm_ci_gpu.log"
)
# giu nguyen cau truc thu muc khi nen
$tmp = Join-Path $env:TEMP "lstm_ci_pack"
if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
foreach ($i in $items) {
    $dst = Join-Path $tmp (Split-Path $i -Parent)
    New-Item -ItemType Directory -Force $dst | Out-Null
    Copy-Item $i $dst -Recurse
}
Compress-Archive -Path (Join-Path $tmp "results") -DestinationPath lstm_ci_results.zip -Force
Write-Host "XONG. Gui file lstm_ci_results.zip ve." -ForegroundColor Green
