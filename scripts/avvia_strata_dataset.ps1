# Lancia scripts/strata_dataset.py staccato e nascosto: non consuma token né sessione.
#
#   powershell -File scripts\avvia_strata_dataset.ps1 [-Run nome] [argomenti di strata_dataset.py...]
#
# Prima di lanciare: estrazione dei documenti dev finita (CPU), nessun altro job GPU.
# L'orchestratore spegne WSL, controlla la GPU, avvia Strata, lavora e lo ferma.
# Stato:   data\synth\<run>.stato.json     Log: data\synth\<run>.log
# Fine:    data\synth\<run>.DONE.json      PID: data\synth\<run>.pid
# Fermarlo: taskkill /PID <pid> /T /F (poi: taskkill /IM strata.exe /F se il motore resta)
#
# Si lancia l'interprete BASE (home di .venv\pyvenv.cfg) con PYTHONPATH sul site-packages del venv:
# il python.exe di un venv di uv è un lanciatore che mette l'interprete in un job object con
# KILL_ON_JOB_CLOSE, e un processo lungo non deve morire con chi l'ha avviato.
param(
    [string]$Run = "dev-$(Get-Date -Format yyyy-MM-dd)",
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Extra = @()
)
$radice = Split-Path -Parent $PSScriptRoot
$cfg = Get-Content (Join-Path $radice ".venv\pyvenv.cfg")
$home_py = (($cfg | Where-Object { $_ -match '^home\s*=' }) -replace '^home\s*=\s*', '').Trim()
$py = Join-Path $home_py "python.exe"
if (-not (Test-Path $py)) { throw "interprete base non trovato: $py" }
$out = Join-Path $radice "data\synth"
New-Item -ItemType Directory -Force $out | Out-Null
$env:PYTHONPATH = Join-Path $radice ".venv\Lib\site-packages"
$env:PYTHONUTF8 = "1"
$argomenti = @("-u", "scripts\strata_dataset.py", "--run", $Run) + $Extra
$p = Start-Process -FilePath $py -ArgumentList $argomenti -WorkingDirectory $radice `
    -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $out "$Run.stdout.log") `
    -RedirectStandardError (Join-Path $out "$Run.stderr.log")
Set-Content -Path (Join-Path $out "$Run.pid") -Value $p.Id
Write-Output "avviato: run=$Run pid=$($p.Id)  stato=$out\$Run.stato.json"
