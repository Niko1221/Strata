# Run after stage-harness, from an x64 developer shell with clang++ 22.1.8 and Ninja.
param(
    [Parameter(Mandatory)][string]$Source,
    [Parameter(Mandatory)][string]$Build,
    [string]$Harness
)
$ErrorActionPreference = 'Stop'
$scripts = Join-Path $PSScriptRoot '../../app/desktop/scripts'
$spec = Get-Content -Raw (Join-Path $scripts 'irodori-source.json') | ConvertFrom-Json
$head = git -C $Source rev-parse HEAD
if ($LASTEXITCODE -or $head -ne $spec.commit) { throw 'Wrong Irodori revision' }
$dirty = git -C $Source status --porcelain
if ($LASTEXITCODE -or $dirty) { throw 'Expected clean Irodori source' }
cmake -S $Source -B $Build -G Ninja '-DCMAKE_CXX_COMPILER=clang++' '-DCMAKE_BUILD_TYPE=Release' '-DIRODORI_SAY_ONLY=ON' '-DCMAKE_CXX_FLAGS=-D_USE_MATH_DEFINES -DNOMINMAX' '-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded' '-DCMAKE_EXE_LINKER_FLAGS=-Wl,/Brepro'
if ($LASTEXITCODE) { throw 'Irodori configure failed' }
cmake --build $Build --parallel 4
if ($LASTEXITCODE) { throw 'Irodori build failed' }
$arguments = @((Join-Path $scripts 'stage-irodori.mjs'), $Source, $Build)
if ($Harness) { $arguments += $Harness }
node @arguments
if ($LASTEXITCODE) { throw 'Irodori staging failed' }
