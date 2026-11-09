# Run ON THE LAPTOP. Analyzes one audio / video file on the second PC (MSI) over SSH and
# brings the JSON back: syncs this checkout's code to the MSI (src, scripts, configs, data,
# schema, pyproject), reinstalls the package there only when pyproject.toml changed, copies
# the input, runs `audioanalizer analyze` with the MSI's GPU and models, and downloads the
# result next to the input (or to -Output).
#
#   powershell -ExecutionPolicy Bypass -File scripts\second_pc\analyze_on_msi.ps1 "C:\videos\talk.mp4"
#   ... -Output out.json -Config configs\model_free.yaml -KeepMp3 -NoSync
#
# Needs `ssh msi` to work (scripts\second_pc\enable_ssh_server.ps1) and the MSI set up:
# D:\AudioAnalizer\.venv with the package installed editable (pip install -e .[ml,cjk,dev]),
# the models in D:\aa-models (scripts\download_models.py --models-dir D:\aa-models).
# The input and outputs on the MSI stay in D:\aa-runs\<time>\ (delete them when done).
param(
    [Parameter(Mandatory = $true, Position = 0)][string]$InputFile,
    [string]$Output,
    [string]$Config = "configs\default.yaml",
    [switch]$KeepMp3,
    [switch]$NoSync,
    [string]$HostName = "msi",
    [string]$RemoteDir = "D:\AudioAnalizer",
    [string]$ModelsDir = "D:\aa-models",
    [string]$RunsDir = "D:\aa-runs"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$src = (Resolve-Path -LiteralPath $InputFile).Path
$name = Split-Path -Leaf $src
if (-not $Output) { $Output = Join-Path (Split-Path -Parent $src) ([IO.Path]::GetFileNameWithoutExtension($name) + ".analysis.json") }
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$run = "$RunsDir\$stamp"

function Invoke-Msi([string]$Script) {
    # the whole script as one EncodedCommand: no quoting problems, no CLIXML progress noise
    $full = "`$ProgressPreference = 'SilentlyContinue'`n`$ErrorActionPreference = 'Stop'`n" + $Script
    $b64 = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($full))
    ssh -o BatchMode=yes -o ConnectTimeout=15 $HostName "powershell -NoProfile -NonInteractive -EncodedCommand $b64"
    if ($LASTEXITCODE -ne 0) { throw "step on $HostName failed (exit $LASTEXITCODE)" }
}

function Send-File([string]$Local, [string]$Remote) {
    scp -q -o BatchMode=yes $Local "${HostName}:$($Remote -replace '\\', '/')"
    if ($LASTEXITCODE -ne 0) { throw "copy to $HostName failed: $Local" }
}

Write-Host "== run folder $HostName`:$run"
Invoke-Msi "New-Item -ItemType Directory -Force '$run' | Out-Null"

if (-not $NoSync) {
    Write-Host "== syncing code to $HostName`:$RemoteDir"
    $tgz = Join-Path $env:TEMP "aa-sync-$stamp.tgz"
    $items = @("src", "scripts", "configs", "data", "schema", "tests", "pyproject.toml", "README.md",
               "LICENSES.md", "NOTICE.md", "licenses") | Where-Object { Test-Path (Join-Path $root $_) }
    tar -czf $tgz --exclude=__pycache__ --exclude=*.pyc -C $root @items
    if ($LASTEXITCODE -ne 0) { throw "tar failed" }
    Send-File $tgz "$run\code.tgz"
    Remove-Item $tgz
    $hash = (Get-FileHash -Algorithm SHA256 (Join-Path $root "pyproject.toml")).Hash
    Invoke-Msi @"
Set-Location '$RemoteDir'
tar -xzf '$run\code.tgz'
if (`$LASTEXITCODE -ne 0) { throw 'tar -x failed' }
Remove-Item '$run\code.tgz'
`$stamp = '.pyproject.sha256'
if (-not (Test-Path `$stamp) -or (Get-Content `$stamp) -ne '$hash') {
    'pyproject.toml changed: reinstalling the package (pip, online)'
    if (-not (Test-Path constraints.txt)) { 'torch==2.14.1' | Out-File -Encoding ascii constraints.txt }
    cmd /c ".venv\Scripts\python -m pip install -q --progress-bar off -c constraints.txt -e .[ml,cjk,dev] 2>&1"
    if (`$LASTEXITCODE -ne 0) { throw 'pip install failed' }
    '$hash' | Out-File -Encoding ascii `$stamp
}
'code synced'
"@
}

Write-Host "== copying $name"
Send-File $src "$run\$name"
$cfgArg = $Config
$localCfg = if ([IO.Path]::IsPathRooted($Config)) { $Config } else { Join-Path $root $Config }
if (Test-Path -LiteralPath $localCfg) {
    Send-File $localCfg "$run\config.yaml"
    $cfgArg = "$run\config.yaml"
}
$mp3Arg = if ($KeepMp3) { "--keep-mp3 '$run\audio.mp3'" } else { "" }

Write-Host "== analyzing on $HostName (models load in a few minutes; a 14-min video took 12 min)"
Invoke-Msi @"
Set-Location '$RemoteDir'
`$env:PYTHONIOENCODING = 'utf-8'
`$env:AUDIOANALIZER_MODELS_DIR = '$ModelsDir'
`$ErrorActionPreference = 'Continue'
`$t0 = Get-Date
& .venv\Scripts\audioanalizer.exe analyze '$run\$name' -c '$cfgArg' -o '$run\result.json' $mp3Arg 2>&1 |
    ForEach-Object { "`$_" } | Where-Object { `$_ -notmatch 'Loading weights|RemoteException|^\s*$' }
`$code = `$LASTEXITCODE
'analyze exit {0} after {1:N0} s' -f `$code, ((Get-Date) - `$t0).TotalSeconds
exit `$code
"@

Write-Host "== downloading the result"
scp -q -o BatchMode=yes "${HostName}:$("$run\result.json" -replace '\\', '/')" $Output
if ($LASTEXITCODE -ne 0) { throw "could not fetch the result" }
if ($KeepMp3) {  # only a video input is converted to mp3
    # <input name>.mp3 next to the JSON; never over the input itself
    $mp3 = Join-Path (Split-Path -Parent $Output) ([IO.Path]::GetFileNameWithoutExtension($name) + ".mp3")
    if ($mp3 -eq $src) { $mp3 = [IO.Path]::ChangeExtension($mp3, ".extracted.mp3") }
    scp -q -o BatchMode=yes "${HostName}:$("$run\audio.mp3" -replace '\\', '/')" $mp3
    if ($LASTEXITCODE -eq 0) { Write-Host "wrote $mp3" } else { Write-Host "no mp3 (the input was not a video)" }
}
Write-Host "wrote $Output" -ForegroundColor Green
