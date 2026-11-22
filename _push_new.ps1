$ErrorActionPreference = 'Continue'
$d = 'D:\aa-opt\new'
New-Item -ItemType Directory -Force $d | Out-Null
foreach ($x in 'src', 'scripts', 'configs', 'data', 'schema', 'tests', 'bench') { if (Test-Path "$d\$x") { Remove-Item -Recurse -Force "$d\$x" } }
tar -xzf D:\aa-opt\code_new.tgz -C $d
"arm new: " + ((Get-ChildItem $d | ForEach-Object Name) -join ' ') + " (" + (Get-Date -Format HH:mm:ss) + ")"
