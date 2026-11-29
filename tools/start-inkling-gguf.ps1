<# Start the fqoir Inkling 2 Mini GGUF for a Strata custom model connection.
   GPU numbers follow nvidia-smi. The first number is the main card.
   The first run verifies and installs the pinned upstream Windows CUDA build. #>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$ModelPath,
    [string]$ProjectorPath,
    [ValidatePattern('^\d+(,\d+)*$')][string]$Gpu = '0',
    [ValidateRange(512, 1048576)][int]$Context = 32768,
    [ValidateSet('q8_0', 'q4_0')][string]$CacheType,
    [ValidateRange(1024, 65535)][int]$Port = 18512,
    [string]$ApiKeyFile,
    [string]$RuntimeRoot = (Join-Path $env:LOCALAPPDATA 'Strata\components\llama.cpp'),
    [switch]$PrepareOnly
)
$ErrorActionPreference = 'Stop'
if (!$CacheType) { $CacheType = if ($Context -eq 1048576) { 'q4_0' } else { 'q8_0' } }
$model = Get-Item -LiteralPath $ModelPath
if ($model.PSIsContainer -or $model.Extension -ne '.gguf') { throw 'Select the model GGUF file.' }
if ($ProjectorPath) { $projector = (Get-Item -LiteralPath $ProjectorPath).FullName }
if ($ApiKeyFile) { $keyFile = (Get-Item -LiteralPath $ApiKeyFile).FullName }

$cards = @(& nvidia-smi --query-gpu=index,uuid,name,memory.total --format=csv,noheader,nounits)
if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi could not list the NVIDIA cards.' }
$inventory = @($cards | ConvertFrom-Csv -Header Index,Uuid,Name,Memory)
$selection = foreach ($number in $Gpu.Split(',')) {
    $card = @($inventory | Where-Object { $_.Index.Trim() -eq $number })
    if ($card.Count -ne 1) { throw "GPU $number was not in the nvidia-smi list." }
    Write-Host ("GPU {0}: {1}" -f $number, $card[0].Name.Trim())
    $card[0]
}
if (@($selection.Uuid | Select-Object -Unique).Count -ne @($selection).Count) { throw 'Choose each GPU only once.' }

$version = 'b12774'
$installRoot = [IO.Directory]::CreateDirectory($RuntimeRoot).FullName
$install = Join-Path $installRoot "$version-windows-cuda13.5"
$exe = Join-Path $install 'llama-server.exe'
if (!(Test-Path -LiteralPath $exe -PathType Leaf)) {
    $assets = [ordered]@{
        'llama-b12774-bin-win-cuda-13.5-x64.zip' = '28ebbb62c43039b54e3e0b6da9c2cf869c5747ddb5731070684a2c5ec106638f'
        'cudart-llama-bin-win-cuda-13.5-x64.zip' = 'c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba'
    }
    $temp = [IO.Directory]::CreateDirectory((Join-Path $installRoot ([guid]::NewGuid().ToString('N')))).FullName
    try {
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        foreach ($name in $assets.Keys) {
            $zip = Join-Path $temp $name
            $url = "https://github.com/ggml-org/llama.cpp/releases/download/$version/$name"
            & curl.exe --disable --fail --location --retry 3 --connect-timeout 20 --max-time 1800 --silent --show-error --output $zip $url
            if ($LASTEXITCODE -ne 0) { throw "Could not download $name." }
            if ((Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash -ne $assets[$name]) { throw "SHA-256 mismatch for $name." }
            [IO.Compression.ZipFile]::ExtractToDirectory($zip, $temp)
            Remove-Item -LiteralPath $zip
        }
        if (!(Test-Path -LiteralPath (Join-Path $temp 'llama-server.exe') -PathType Leaf)) { throw 'The server is missing from the package.' }
        try { [IO.Directory]::Move($temp, $install) }
        catch [IO.IOException] { if (!(Test-Path -LiteralPath $exe -PathType Leaf)) { throw } }
    } finally {
        if ((Test-Path -LiteralPath $temp) -and (Split-Path -Parent $temp) -eq $installRoot -and
            (Split-Path -Leaf $temp) -match '^[a-f0-9]{32}$') { Remove-Item -LiteralPath $temp -Recurse -Force }
    }
}
if ($PrepareOnly) { Write-Host "Runtime ready at $install"; return }

$visible = $env:CUDA_VISIBLE_DEVICES
try {
    # GPU UUIDs retain the user's physical selection across CUDA's own device ordering.
    $env:CUDA_VISIBLE_DEVICES = ($selection | ForEach-Object { $_.Uuid.Trim() }) -join ','
    $devices = (0..(@($selection).Count - 1) | ForEach-Object { "CUDA$_" }) -join ','
    $arguments = @('-m', $model.FullName, '--alias', 'fqoir-inkling-2-mini-gsq-rco-iq3-s',
        '--device', $devices, '--split-mode', 'layer', '--main-gpu', '0',
        '--ctx-size', "$Context", '--parallel', '1', '--flash-attn', 'on',
        '--cache-type-k', $CacheType, '--cache-type-v', $CacheType, '--cache-ram', '0',
        '--jinja', '--reasoning', 'off', '--host', '127.0.0.1', '--port', "$Port",
        '--cors-origins', 'localhost', '--no-webui')
    if ($Context -ge 131072) {
        # The graph workspace scales with context length times the physical batch.
        $microBatch = [int][Math]::Max(8, [Math]::Floor(8388608 / $Context))
        $arguments += @('--batch-size', '256', '--ubatch-size', "$microBatch")
    }
    if (@($selection).Count -gt 1) {
        $weights = ($selection | ForEach-Object { [int]$_.Memory.Trim() }) -join ','
        # This file stores 24 physical layers. llama.cpp also counts 24 repeated
        # visits when placing its cache. A 16:10 split puts all 24 blocks on card 0.
        if (@($selection).Count -eq 2 -and $model.Name -eq 'Inkling-2-Mini-GSQ-RCO-IQ3_S-OpenUncensored.gguf' -and
            $selection[0].Name -match 'RTX 5060 Ti' -and [int]$selection[0].Memory -ge 15000 -and
            $selection[1].Name -match 'RTX 3080' -and [int]$selection[1].Memory -ge 10000) {
            if ($Context -eq 1048576) {
                # Both cards need a workspace and four global-attention cache layers.
                $weights = '24,24'
                $arguments += @('--n-cpu-moe', '18')
            } else {
                $weights = '14,34'
            }
        }
        $arguments += @('--tensor-split', $weights)
    }
    if ($ProjectorPath) { $arguments += @('--mmproj', $projector) }
    if ($ApiKeyFile) { $arguments += @('--api-key-file', $keyFile) }
    Write-Host "Strata custom model API: http://127.0.0.1:$Port/v1"
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw "llama-server exited with code $LASTEXITCODE." }
} finally {
    $env:CUDA_VISIBLE_DEVICES = $visible
}
