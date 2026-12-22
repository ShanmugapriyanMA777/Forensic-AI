# AIML-FIS Local Startup Script (Windows PowerShell)
param(
  [int]$BackendPort = 8000,
  [int]$FrontendPort = 5173
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Starting AIML-FIS Backend on http://127.0.0.1:$BackendPort ..."
$BackendCmd = "Set-Location '$Root'; `$env:PYTHONPATH='.'; python -m uvicorn backend.app.main:app --host 127.0.0.1 --port $BackendPort"
Start-Process powershell -ArgumentList "-NoExit", "-Command", $BackendCmd | Out-Null

Start-Sleep -Seconds 2

Write-Host "Starting AIML-FIS Frontend on http://127.0.0.1:$FrontendPort ..."
$FrontendCmd = "Set-Location '$Root\frontend'; npm.cmd run dev -- --port $FrontendPort --host 127.0.0.1"
Start-Process powershell -ArgumentList "-NoExit", "-Command", $FrontendCmd | Out-Null

Write-Host "AIML-FIS launched."
Write-Host "  Frontend: http://127.0.0.1:$FrontendPort"
Write-Host "  API Docs: http://127.0.0.1:$BackendPort/docs"
