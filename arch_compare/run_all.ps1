# Full architecture comparison: sweeps -> final 3-seed retrains -> bench -> report.
# Run from the repository root:   pwsh arch_compare/run_all.ps1
# Finished sweeps and seeds are reused, and the published ones are committed. To repeat the
# experiment from scratch, first move sweeps/, final/ and final_deployed/ elsewhere.
# Every stage resumes from what is already on disk, so re-running after an interruption
# continues where it stopped (sweeps via their SQLite DBs, finals via cached seeds).
$ErrorActionPreference = "Stop"
$env:PYTHONWARNINGS = "ignore"
Set-Location (Split-Path $PSScriptRoot -Parent)
$archs = "resnet", "cnn", "cnnlstm"
New-Item -ItemType Directory -Force arch_compare/sweeps, arch_compare/final | Out-Null
function Stamp($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $m" | Tee-Object -Append arch_compare/run_all.log }

Stamp "sweeps start (80 counted trials per architecture, in parallel)"
$ps = foreach ($a in $archs) {
    Start-Process pwsh -ArgumentList "-NoProfile", "-File", "arch_compare/sweep_loop.ps1", $a, 80 -PassThru -WindowStyle Hidden
}
$ps | ForEach-Object { "$($_.Id)" } | Set-Content arch_compare/sweeps/pids.txt
$ps | Wait-Process
foreach ($a in $archs) { if (-not (Test-Path "arch_compare/sweeps/${a}_best.json")) { Stamp "sweep $a FAILED - see arch_compare/sweeps/${a}_stderr.txt"; exit 1 } }
Stamp "sweeps done"

Stamp "final retrains start (3 seeds each, in parallel)"
$ps = foreach ($a in $archs) {
    # 4 invocations: 3 x one seed per fresh process, then a 4th that only writes labels.npz
    $cmd = "1..4 | % { python arch_compare/final.py --arch $a --seeds 3 --one >> arch_compare/final/${a}_stdout.txt 2>> arch_compare/final/${a}_stderr.txt }"
    Start-Process pwsh -ArgumentList "-NoProfile", "-Command", $cmd -PassThru -WindowStyle Hidden
}
$ps | Wait-Process
foreach ($a in $archs) { if (-not (Test-Path "arch_compare/final/$a/labels.npz")) { Stamp "final $a FAILED - see arch_compare/final/${a}_stderr.txt"; exit 1 } }

# the deployed design with the recipe of ResNet trial 0 (sweeps_deployed/resnet_best.json)
1..4 | ForEach-Object {
    python arch_compare/final.py --arch resnet --src sweeps_deployed --out final_deployed --seeds 3 --one *>> arch_compare/final/deployed_stdout.txt
}
if (-not (Test-Path "arch_compare/final_deployed/resnet/labels.npz")) { Stamp "deployed design FAILED - see arch_compare/final/deployed_stdout.txt"; exit 1 }
Stamp "finals done"

Stamp "bench start (CPU must be idle)"
python arch_compare/bench.py *> arch_compare/bench_log.txt
if ($LASTEXITCODE -ne 0) { Stamp "bench FAILED - see arch_compare/bench_log.txt"; exit 1 }
Stamp "bench done"

python arch_compare/report.py *> arch_compare/report_log.txt
if ($LASTEXITCODE -ne 0) { Stamp "report FAILED - see arch_compare/report_log.txt"; exit 1 }
Stamp "ALL DONE -> arch_compare/REPORT.md"
