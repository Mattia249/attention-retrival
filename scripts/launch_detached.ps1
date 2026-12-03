# Launch a repository script detached and hidden (via scripts/run_detached.py): zero session tokens.
#
#   powershell -File scripts\launch_detached.ps1 -Name extract-2026-11-24 scripts\extract_corpus.py --workers 10 ...
#
# Warning: PowerShell consumes arguments matching prefixes of common parameters
# (e.g. --out = -OutVariable, --verbose, --debug): omit those and rely on script defaults.
#
# Status: data\jobs\<name>.status.json   Log: data\jobs\<name>.log   Done: data\jobs\<name>.DONE.json
# Stop:   taskkill /PID <wrapper_pid> /T /F  (PID is stored in .status.json and <name>.pid)
#
# Runs the BASE interpreter (home in .venv\pyvenv.cfg) with PYTHONPATH pointing to the venv
# site-packages, because uv's venv python.exe uses a KILL_ON_JOB_CLOSE job object.
param(
    [Parameter(Mandatory = $true)][string]$Name,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Command = @()
)
$root = Split-Path -Parent $PSScriptRoot
$cfg = Get-Content (Join-Path $root ".venv\pyvenv.cfg")
$home_py = (($cfg | Where-Object { $_ -match '^home\s*=' }) -replace '^home\s*=\s*', '').Trim()
$py = Join-Path $home_py "python.exe"
if (-not (Test-Path $py)) { throw "Base python interpreter not found: $py" }
$out = Join-Path $root "data\jobs"
New-Item -ItemType Directory -Force $out | Out-Null
$env:PYTHONPATH = Join-Path $root ".venv\Lib\site-packages"
$env:PYTHONUTF8 = "1"
$args_list = @("-u", "scripts\run_detached.py", "--name", $Name, "--") + $Command
$p = Start-Process -FilePath $py -ArgumentList $args_list -WorkingDirectory $root `
    -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $out "$Name.wrapper.out") `
    -RedirectStandardError (Join-Path $out "$Name.wrapper.err")
Set-Content -Path (Join-Path $out "$Name.pid") -Value $p.Id
Write-Output "started: name=$Name wrapper_pid=$($p.Id)  log=$out\$Name.log  done=$out\$Name.DONE.json"
