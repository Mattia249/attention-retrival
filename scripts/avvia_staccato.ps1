# Lancia uno script del repo staccato e nascosto (via scripts/esegui_staccato.py): niente token, niente sessione.
#
#   powershell -File scripts\avvia_staccato.ps1 -Nome estrazione-2026-11-24 scripts\extract_corpus.py --workers 10 ...
#
# Attenzione: PowerShell legge come parametri suoi gli argomenti che abbreviano un parametro comune
# (es. --out = -OutVariable, --verbose, --debug): non passarli (usa i default dello script).
#
# Stato:  data\jobs\<nome>.stato.json   Log: data\jobs\<nome>.log   Fine: data\jobs\<nome>.DONE.json
# Fermarlo: taskkill /PID <pid_wrapper> /T /F  (il pid e' in .stato.json e in <nome>.pid)
#
# Come avvia_strata_dataset.ps1: interprete BASE (home di .venv\pyvenv.cfg) con PYTHONPATH sul
# site-packages del venv, perche' il python.exe di un venv di uv mette il processo in un job object
# con KILL_ON_JOB_CLOSE e un processo lungo non deve morire con chi l'ha avviato.
param(
    [Parameter(Mandatory = $true)][string]$Nome,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Comando = @()
)
$radice = Split-Path -Parent $PSScriptRoot
$cfg = Get-Content (Join-Path $radice ".venv\pyvenv.cfg")
$home_py = (($cfg | Where-Object { $_ -match '^home\s*=' }) -replace '^home\s*=\s*', '').Trim()
$py = Join-Path $home_py "python.exe"
if (-not (Test-Path $py)) { throw "interprete base non trovato: $py" }
$out = Join-Path $radice "data\jobs"
New-Item -ItemType Directory -Force $out | Out-Null
$env:PYTHONPATH = Join-Path $radice ".venv\Lib\site-packages"
$env:PYTHONUTF8 = "1"
$argomenti = @("-u", "scripts\esegui_staccato.py", "--nome", $Nome, "--") + $Comando
$p = Start-Process -FilePath $py -ArgumentList $argomenti -WorkingDirectory $radice `
    -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $out "$Nome.wrapper.out") `
    -RedirectStandardError (Join-Path $out "$Nome.wrapper.err")
Set-Content -Path (Join-Path $out "$Nome.pid") -Value $p.Id
Write-Output "avviato: nome=$Nome pid_wrapper=$($p.Id)  log=$out\$Nome.log  fine=$out\$Nome.DONE.json"
