# Run ON THE SECOND PC (MSI), in an ADMIN PowerShell (Win+X > Terminal (Admin)).
# Turns it into an SSH server for the laptop: OpenSSH Server on, key login with the
# laptop's key, reachable only from Tailscale addresses. Windows cannot use the Tailscale
# SSH server, so this uses Windows' own OpenSSH. Safe to run again (the key is added once).
#
#   powershell -ExecutionPolicy Bypass -File enable_ssh_server.ps1 -PublicKey "ssh-ed25519 AAAA... comment"
#
# The public key is the laptop's ~/.ssh/id_ed25519_msi.pub (public, safe to copy).
# Stops at the first failure and says which step; refuses to start without admin rights
# (a non-admin run fails every step and leaves a half-made setup).
param([Parameter(Mandatory = $true)][string]$PublicKey)
$ErrorActionPreference = "Stop"

$me = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $me.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Write-Host "NOT ADMIN. Nothing was changed. Open Win+X > Terminal (Admin) and run this again." -ForegroundColor Red
    exit 1
}

try {
    # 1. OpenSSH Server: install if missing, start now and at every boot
    Write-Host "[1/4] OpenSSH Server (first install can take a few minutes)..." -ForegroundColor Cyan
    $cap = Get-WindowsCapability -Online -Name "OpenSSH.Server*" | Select-Object -First 1
    if (-not $cap) { throw "OpenSSH.Server is not offered on this Windows" }
    if ($cap.State -ne "Installed") { Add-WindowsCapability -Online -Name $cap.Name | Out-Null }
    Set-Service -Name sshd -StartupType Automatic
    Start-Service sshd

    # 2. Firewall: port 22 only from Tailscale (100.64.0.0/10 and its IPv6 range), any
    #    network profile (Windows may file the Tailscale adapter under Public)
    Write-Host "[2/4] Firewall: port 22, Tailscale addresses only" -ForegroundColor Cyan
    if (-not (Get-NetFirewallRule -Name "OpenSSH-Server-In-TCP" -ErrorAction SilentlyContinue)) {
        New-NetFirewallRule -Name "OpenSSH-Server-In-TCP" -DisplayName "OpenSSH Server (sshd)" `
            -Direction Inbound -Protocol TCP -LocalPort 22 -Action Allow | Out-Null
    }
    Set-NetFirewallRule -Name "OpenSSH-Server-In-TCP" -Enabled True -Profile Any `
        -RemoteAddress @("100.64.0.0/10", "fd7a:115c:a1e0::/48")

    # 3. The laptop's key. sshd reads administrators_authorized_keys for accounts in the
    #    Administrators group and ~/.ssh/authorized_keys for the others: write both, once.
    Write-Host "[3/4] Laptop key" -ForegroundColor Cyan
    $adminKeys = Join-Path $env:ProgramData "ssh\administrators_authorized_keys"
    $userKeys = Join-Path $env:USERPROFILE ".ssh\authorized_keys"
    foreach ($f in @($adminKeys, $userKeys)) {
        New-Item -ItemType Directory -Force -Path (Split-Path $f) | Out-Null
        $has = (Test-Path $f) -and ((Get-Content $f) -contains $PublicKey)
        if (-not $has) { Add-Content -Path $f -Value $PublicKey -Encoding ascii }
    }
    icacls.exe $adminKeys /inheritance:r /grant "*S-1-5-32-544:F" /grant "*S-1-5-18:F" | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "icacls failed on $adminKeys" }

    # 4. PowerShell as the remote shell (default is cmd.exe)
    Write-Host "[4/4] PowerShell as the SSH shell" -ForegroundColor Cyan
    New-ItemProperty -Path "HKLM:\SOFTWARE\OpenSSH" -Name DefaultShell -PropertyType String -Force `
        -Value "$env:WINDIR\System32\WindowsPowerShell\v1.0\powershell.exe" | Out-Null
    Restart-Service sshd

    $listening = [bool](Get-NetTCPConnection -LocalPort 22 -State Listen -ErrorAction SilentlyContinue)
    Write-Host ("DONE. sshd={0}, port 22 listening={1}, Windows user name for ssh: {2}" -f `
        (Get-Service sshd).Status, $listening, $env:USERNAME) -ForegroundColor Green
} catch {
    Write-Host ("FAILED: " + $_.Exception.Message) -ForegroundColor Red
    exit 1
}
# Optional for long training runs: never sleep on AC power
#   powercfg /change standby-timeout-ac 0
