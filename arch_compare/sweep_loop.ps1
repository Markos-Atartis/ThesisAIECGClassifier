# One architecture's sweep, one trial per Python process (see sweep.py --max_new).
#   pwsh arch_compare/sweep_loop.ps1 resnet 80
param([string]$arch, [int]$trials = 80)
$env:PYTHONWARNINGS = "ignore"
Set-Location (Split-Path $PSScriptRoot -Parent)
$fails = 0
while (-not (Test-Path "arch_compare/sweeps/${arch}_best.json")) {
    python arch_compare/sweep.py --arch $arch --trials $trials --max_new 1 `
        >> "arch_compare/sweeps/${arch}_stdout.txt" 2>> "arch_compare/sweeps/${arch}_stderr.txt"
    if ($LASTEXITCODE -ne 0) {
        $fails++
        "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $arch sweep process exited $LASTEXITCODE (failure $fails)" |
            Add-Content arch_compare/run_all.log
        if ($fails -ge 5) { exit 1 }          # a persistent bug, not a transient one
        Start-Sleep 30
    } else { $fails = 0 }
}
