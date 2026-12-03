# Launch scripts/strata_dataset.py detached and hidden (consumes no interactive session/tokens).
#
#   powershell -File scripts\launch_strata_dataset.ps1 [-Run name] [strata_dataset.py args...]
#
# Before launching: dev document extraction must be finished (CPU), no other GPU job running.
# The orchestrator shuts down WSL, checks the GPU, starts Strata, runs synthesis, and stops it.
# Status:  data\synth\<run>.stato.json     Log: data\synth\<run>.log
# Done:    data\synth\<run>.DONE.json      PID: data\synth\<run>.pid
# Stop:    taskkill /PID <pid> /T /F (then: taskkill /IM strata.exe /F if server remains)
#
# Invokes the BASE Python interpreter (home in .venv\pyvenv.cfg) with PYTHONPATH pointing to
# .venv\Lib\site-packages, because uv's venv python.exe uses KILL_ON_JOB_CLOSE job objects.
param(
    [string]$Run = "dev-$(Get-Date -Format yyyy-MM-dd)",
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Extra = @()
)
$root = Split-Path -Parent $PSScriptRoot
$cfg = Get-Content (Join-Path $root ".venv\pyvenv.cfg")
$home_py = (($cfg | Where-Object { $_ -match '^home\s*=' }) -replace '^home\s*=\s*', '').Trim()
$py = Join-Path $home_py "python.exe"
if (-not (Test-Path $py)) { throw "Base python interpreter not found: $py" }
$out = Join-Path $root "data\synth"
New-Item -ItemType Directory -Force $out | Out-Null
$env:PYTHONPATH = Join-Path $root ".venv\Lib\site-packages"
$env:PYTHONUTF8 = "1"
$args_list = @("-u", "scripts\strata_dataset.py", "--run", $Run) + $Extra
$p = Start-Process -FilePath $py -ArgumentList $args_list -WorkingDirectory $root `
    -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $out "$Run.stdout.log") `
    -RedirectStandardError (Join-Path $out "$Run.stderr.log")
Set-Content -Path (Join-Path $out "$Run.pid") -Value $p.Id
Write-Output "started: run=$Run pid=$($p.Id)  status=$out\$Run.stato.json"
