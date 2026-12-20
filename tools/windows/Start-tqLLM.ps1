# Starts tqserve.exe (Vulkan) in the background and waits for /health. Logs go to %LOCALAPPDATA%\tqllm\logs.
# Example: .\Start-tqLLM.ps1 -ServerPath .\tqserve.exe -ModelPath D:\models\model.gguf -DraftPath D:\models\drafter.gguf -WaitForReady
param(
    [Parameter(Mandatory = $true)][string]$ModelPath,
    [int]$Context = 16384,
    [int]$Port = 18081,
    [string]$VkDevice = '',  # Vulkan device index (vulkaninfo order); empty: the first discrete GPU
    [string]$ServerPath,
    [string]$DraftPath,
    [string]$Name,
    [int]$ExpertSlots = 0,
    [switch]$WaitForReady
)

$ErrorActionPreference = 'Stop'
$install = Join-Path $env:LOCALAPPDATA 'tqllm'
$server = if ($ServerPath) { $ServerPath } else { Join-Path $PSScriptRoot 'tqserve.exe' }
$log = Join-Path $install 'logs'
New-Item -ItemType Directory -Force -Path $log | Out-Null

if (-not (Test-Path -LiteralPath $server -PathType Leaf)) {
    throw "tqserve.exe not found at $server"
}
if (-not (Test-Path -LiteralPath $ModelPath -PathType Leaf)) {
    throw "Model file not found at $ModelPath"
}

$modelName = if ($Name) { $Name } else { [IO.Path]::GetFileName($ModelPath) }
$baseUrl = "http://127.0.0.1:$Port/v1"
$listener = Get-NetTCPConnection -LocalAddress 127.0.0.1 -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($listener) {
    $running = Invoke-RestMethod -Uri "$baseUrl/models" -TimeoutSec 4
    if ($running.data.id -contains $modelName) {
        Write-Output "tqLLM is already serving $modelName at $baseUrl"
        return
    }
    throw "Port $Port is already in use by a different server or model."
}

if ($VkDevice) { $env:TQLLM_VK_DEVICE = $VkDevice }
if ($ExpertSlots -gt 0) { $env:TQLLM_VK_EXPERT_SLOTS = $ExpertSlots.ToString() }
$arguments = @(
    '--model', ('"' + $ModelPath + '"'),
    '--name', $modelName,
    '--context', $Context.ToString(),
    '--host', '127.0.0.1',
    '--port', $Port.ToString()
)
if ($DraftPath) { $arguments += @('-md', ('"' + $DraftPath + '"')) }
$process = Start-Process -FilePath $server -ArgumentList $arguments -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $log 'tqserve-stdout.log') `
    -RedirectStandardError (Join-Path $log 'tqserve-stderr.log')
Write-Output "Started tqLLM Vulkan server (PID $($process.Id)) on http://127.0.0.1:$Port/v1 (Vulkan device: $(if ($VkDevice) { $VkDevice } else { 'first discrete GPU' }))"

if ($WaitForReady) {
    $deadline = (Get-Date).AddMinutes(3)
    do {
        if ($process.HasExited) {
            throw "tqserve.exe exited with code $($process.ExitCode). See $log\tqserve-stderr.log"
        }
        try {
            $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 3
            if ($h) {
                Write-Output "tqLLM is ready at http://127.0.0.1:$Port/v1"
                return
            }
        } catch {}
        Start-Sleep -Seconds 2
    } while ((Get-Date) -lt $deadline)
    throw "tqserve.exe did not become ready. See $log\tqserve-stderr.log"
}
