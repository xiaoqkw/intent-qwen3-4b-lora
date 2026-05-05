param(
    [string]$ModelPath = "outputs/qwen3_4b_lora_server_merged",
    [string]$ServedModelName = "intent-qwen3-4b",
    [int]$Port = 8000,
    [string]$Host = "0.0.0.0",
    [string]$Dtype = "auto",
    [int]$MaxModelLen = 2048,
    [double]$GpuMemoryUtilization = 0.90
)

$ErrorActionPreference = "Stop"

Write-Host "Starting vLLM server..."
Write-Host "ModelPath: $ModelPath"
Write-Host "ServedModelName: $ServedModelName"
Write-Host "Host: $Host"
Write-Host "Port: $Port"

vllm serve $ModelPath `
  --served-model-name $ServedModelName `
  --host $Host `
  --port $Port `
  --dtype $Dtype `
  --max-model-len $MaxModelLen `
  --gpu-memory-utilization $GpuMemoryUtilization
