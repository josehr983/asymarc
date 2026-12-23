# SPDX-License-Identifier: MIT
# Lets other computers of your local network use the server. In a PowerShell opened AS ADMINISTRATOR:
#   powershell -ExecutionPolicy Bypass -File \\wsl.localhost\Ubuntu-26.04\home\YOU\asymarc\windows\open-lan.ps1 -Ip 192.168.1.50 -Port 8000
# -Ip is the address of THIS computer (ipconfig). The same command with -Close undoes it.
# Set GLIM_API_KEY first (docs/configuration.md): without it, anyone on that network can use the server.
param([Parameter(Mandatory)][string]$Ip, [int]$Port = 8000, [switch]$Close)
$ErrorActionPreference = 'Stop'; $rule = "asymarc $Port"
netsh interface portproxy delete v4tov4 listenaddress=$Ip listenport=$Port | Out-Null
Get-NetFirewallRule -DisplayName $rule -ErrorAction SilentlyContinue | Remove-NetFirewallRule
if ($Close) { 'Closed.'; return }
Set-Service iphlpsvc -StartupType Automatic; Restart-Service iphlpsvc -Force      # it does the forwarding, and must see the current address
netsh interface portproxy add v4tov4 listenaddress=$Ip listenport=$Port connectaddress=127.0.0.1 connectport=$Port | Out-Null
New-NetFirewallRule -DisplayName $rule -Direction Inbound -Action Allow -Protocol TCP -LocalPort $Port -RemoteAddress LocalSubnet -Profile Any | Out-Null
Start-Sleep 1
if (Get-NetTCPConnection -State Listen -LocalAddress $Ip -LocalPort $Port -ErrorAction SilentlyContinue) { "Open: http://${Ip}:$Port/v1" } else { "Windows is not listening on ${Ip}:$Port. Is that the current address of this computer?" }
