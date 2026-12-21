# Pack the Hakua All-in-One release: the app installer, the portable app ZIP,
# and every engine executable with the CUDA runtime DLLs it needs.
#
# Dry run (lists the inputs it found and the ones missing, writes nothing):
#   powershell -File tools/packaging/all_in_one_release.ps1 -DryRun
#
# Real run (refuses to start while an input is missing, never overwrites an
# existing output ZIP):
#   powershell -File tools/packaging/all_in_one_release.ps1

[CmdletBinding()]
param(
    [string]$EngineBuildDir,
    [string]$Installer,
    [string]$PortableZip,
    [string]$CudaDllDir,
    [string]$OutputDir,
    [string]$Version,
    [string]$EngineVersion,
    [string]$CudaVersion = '13.5',
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
$declared = (Get-Content -LiteralPath "$root\VERSION" -Raw).Trim()
$manifest = Get-Content -LiteralPath "$root\docs\data\release.json" -Raw | ConvertFrom-Json
if (!$Version) { $Version = $declared }
if (!$EngineVersion) { $EngineVersion = $manifest.engine_version }
if ($Version -notmatch '^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$' -or
    $Version -cne $declared -or $Version -cne $EngineVersion -or
    $manifest.tag -cne "v$Version" -or $manifest.product_version -cne $Version -or
    $manifest.control_version -cne $Version -or $manifest.terminal_version -cne $Version -or
    $manifest.engine_version -cne $Version -or $manifest.engine_source_version -cne $Version) {
    throw 'Use a single stable version for Hakua, Control, Terminal and every engine.'
}
$releaseDir = Join-Path (Split-Path -Parent $root) "output\release-$Version"
if (!$OutputDir) { $OutputDir = Join-Path $releaseDir 'allinone' }
if (!$EngineBuildDir) { $EngineBuildDir = Join-Path $releaseDir 'engines' }
if (!$Installer) { $Installer = Join-Path $releaseDir "Strata-$Version-windows-x64-setup.exe" }
if (!$PortableZip) { $PortableZip = Join-Path $releaseDir "Strata-$Version-windows-x64-portable.zip" }
if (!$CudaDllDir) { $CudaDllDir = Join-Path $env:ProgramFiles "NVIDIA GPU Computing Toolkit\CUDA\v$CudaVersion\bin" }
if ((Split-Path -Leaf $Installer) -cne "Strata-$Version-windows-x64-setup.exe" -or
    (Split-Path -Leaf $PortableZip) -cne "Strata-$Version-windows-x64-portable.zip") {
    throw 'Installer and portable ZIP must match the current version.'
}

$CudaDllNames = @('cudart64_13.dll', 'cublas64_13.dll', 'cublasLt64_13.dll')
if ($CudaVersion -notmatch '^[0-9]+\.[0-9]+$') { throw 'Expected CUDA major.minor' }
$CudaLabel = $CudaVersion.Replace('.', '')
$ZipName = "Strata-All-Engines-v$Version-windows-x64-cuda$CudaLabel.zip"
$ZipPath = [System.IO.Path]::Combine($OutputDir, $ZipName)

function Format-Size([long]$Bytes) {
    if ($Bytes -ge 1GB) { return '{0:N1} GiB' -f ($Bytes / 1GB) }
    return '{0:N1} MiB' -f ($Bytes / 1MB)
}

function Get-Sha256([string]$Path) {
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Get-ExeVersion([string]$Exe) {
    # --version is cheap; give it ten seconds and fall back to 'unknown'.
    $stdout = [System.IO.Path]::GetTempFileName()
    $stderr = [System.IO.Path]::GetTempFileName()
    try {
        $process = Start-Process -FilePath $Exe -ArgumentList '--version' -NoNewWindow -PassThru `
            -RedirectStandardOutput $stdout -RedirectStandardError $stderr
        if (-not $process.WaitForExit(10000)) { $process.Kill(); return 'unknown' }
        $text = [string](Get-Content -LiteralPath $stdout -Raw) + "`n" + [string](Get-Content -LiteralPath $stderr -Raw)
        $m = [regex]::Match($text, '\d+\.\d+\.\d+')
        if ($m.Success) { return $m.Value }
    } catch {
        # A half-built exe can fail to start; that is not fatal here.
    } finally {
        Remove-Item -LiteralPath $stdout, $stderr -Force -ErrorAction SilentlyContinue
    }
    return 'unknown'
}

# --- Inputs ------------------------------------------------------------------

$engineExes = @()
if (Test-Path -LiteralPath $EngineBuildDir) {
    # Only collect engine programs from the prepared component directory.
    $engineExes = @(Get-ChildItem -LiteralPath $EngineBuildDir -Recurse -File -Filter *.exe |
        Where-Object { $_.FullName -notmatch '\\CMakeFiles\\' -and $_.Name -cmatch '^strata(?:-[a-z0-9][a-z0-9.-]*)?\.exe$' } | Sort-Object Name)
}

$cudaDlls = @()
$missingCudaDlls = @()
foreach ($dll in $CudaDllNames) {
    $found = @((Join-Path $EngineBuildDir $dll), (Join-Path $CudaDllDir "x64\$dll"), (Join-Path $CudaDllDir $dll)) |
        Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if ($found) { $cudaDlls += Get-Item -LiteralPath $found } else { $missingCudaDlls += $dll }
}

$appPackages = @(
    @{ Name = 'installer';    Path = $Installer }
    @{ Name = 'portable ZIP'; Path = $PortableZip }
)
$missing = @()
foreach ($package in $appPackages) {
    if (-not (Test-Path -LiteralPath $package.Path)) { $missing += "$($package.Name): $($package.Path)" }
}
if ($engineExes.Count -eq 0) { $missing += "engine executables: none under $EngineBuildDir" }
foreach ($dll in $missingCudaDlls) { $missing += "CUDA DLL: $dll (looked in $EngineBuildDir and $CudaDllDir)" }

# --- Dry run -----------------------------------------------------------------

if ($DryRun) {
    Write-Output "Dry run: Strata All-in-One v$Version (CUDA $CudaVersion)"
    Write-Output ''
    foreach ($package in $appPackages) {
        if (Test-Path -LiteralPath $package.Path) {
            $item = Get-Item -LiteralPath $package.Path
            Write-Output ('  {0,-12} OK      {1} ({2})' -f $package.Name, $item.FullName, (Format-Size $item.Length))
        } else {
            Write-Output ('  {0,-12} MISSING {1}' -f $package.Name, $package.Path)
        }
    }
    Write-Output ('  {0,-12} {1} found under {2}' -f 'engines', $engineExes.Count, $EngineBuildDir)
    foreach ($exe in $engineExes) { Write-Output ('               {0} ({1})' -f $exe.Name, (Format-Size $exe.Length)) }
    foreach ($dll in $cudaDlls) { Write-Output ('  {0,-12} OK      {1} ({2})' -f 'CUDA DLL', $dll.FullName, (Format-Size $dll.Length)) }
    foreach ($dll in $missingCudaDlls) { Write-Output ('  {0,-12} MISSING {1}' -f 'CUDA DLL', $dll) }
    if (Test-Path -LiteralPath $ZipPath) {
        Write-Output "  output ZIP   EXISTS, a real run would refuse: $ZipPath"
    } else {
        Write-Output "  output ZIP   would be written to $ZipPath"
    }
    Write-Output ''
    if ($missing.Count) {
        Write-Output 'Missing inputs:'
        foreach ($entry in $missing) { Write-Output "  - $entry" }
        exit 1
    }
    Write-Output 'All inputs are present.'
    exit 0
}

# --- Real run ----------------------------------------------------------------

if ($missing.Count) {
    throw ("Missing inputs:`n  - " + ($missing -join "`n  - "))
}
if (Test-Path -LiteralPath $ZipPath) {
    throw "Output ZIP already exists, not overwriting it: $ZipPath"
}
$engineNames = @($engineExes | Group-Object BaseName | Where-Object Count -gt 1 | ForEach-Object Name)
if ($engineNames.Count) {
    throw "Two engine executables share a name ($($engineNames -join ', ')); point -EngineBuildDir at a clean build folder"
}

New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
$stageId = [Guid]::NewGuid().ToString('N')
$staging = Join-Path $OutputDir ".staging-$Version-$stageId"
New-Item -ItemType Directory -Path $staging | Out-Null
$partialZip = "$ZipPath.$stageId.partial"

try {
    # 1. Engines: one folder per executable, the CUDA DLLs beside it, a BUILD.json.
    foreach ($exe in $engineExes) {
        $engineDir = Join-Path (Join-Path $staging 'engines') $exe.BaseName
        New-Item -ItemType Directory -Path $engineDir -Force | Out-Null
        Copy-Item -LiteralPath $exe.FullName -Destination $engineDir
        foreach ($dll in $cudaDlls) { Copy-Item -LiteralPath $dll.FullName -Destination $engineDir }

        $stagedExe = Join-Path $engineDir $exe.Name
        $files = @(Get-ChildItem -LiteralPath $engineDir -File | Sort-Object Name | ForEach-Object {
            [ordered]@{ name = $_.Name; sha256 = Get-Sha256 $_.FullName }
        })
        $build = [ordered]@{
            name     = $exe.BaseName
            version  = Get-ExeVersion $stagedExe
            cuda     = $CudaVersion
            sha256   = Get-Sha256 $stagedExe
            files    = $files
        }
        if ($build.version -cne $EngineVersion) {
            throw "Engine $($exe.Name) reported $($build.version), expected $EngineVersion."
        }
        $build | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $engineDir 'BUILD.json') -Encoding utf8
        Write-Output "engine $($exe.BaseName): $($files.Count) file(s), version $($build.version)"
    }

    # 2. The app packages and INSTALL.md.
    Copy-Item -LiteralPath $Installer -Destination $staging
    Copy-Item -LiteralPath $PortableZip -Destination $staging
    $installMd = @'
# Strata All-in-One @@VERSION@@ for Windows x64 (CUDA @@CUDA@@)

One download with the desktop app installer, the portable app ZIP, and
every engine program built for CUDA @@CUDA@@.

## What is inside

- `@@INSTALLER@@` - the desktop app installer.
- `@@PORTABLE@@` - the app as a portable ZIP.
- `engines\<name>\` - one folder per engine program: the `.exe`, the CUDA
  runtime DLLs it needs (`cudart64_13.dll`, `cublas64_13.dll`,
  `cublasLt64_13.dll`), and `BUILD.json` (name, version, SHA-256).
- `SHA256SUMS` - the SHA-256 of every file in this ZIP.

## Install the app (overwrite install)

1. Close Strata.
2. Run `@@INSTALLER@@` and choose the same install location as before.
   The installer overwrites the program files and keeps your settings,
   models and chats. (Or unzip `@@PORTABLE@@` over the old folder.)
3. If Windows warns that the installer is unsigned, read "Unsigned
   packages" below first.

## Install the engines

The app reads engines from:

    %LOCALAPPDATA%\Strata\components\engine\@@ENGINE_VERSION@@-windows-x86_64-cuda-cuda13\

Copy the `.exe` and the DLLs of each `engines\<name>\` folder you want into
that folder (create it if it is missing). Keep the `.exe` and the DLLs
together. Then start Strata and choose the engine in Settings.

## Check the download

    Get-FileHash .\@@ZIP@@ -Algorithm SHA256

Compare it with the published value. After unzipping, `SHA256SUMS` lists
every file; check one with `certutil -hashfile <file> SHA256`.

## Unsigned packages

The installer and the engine programs are not code-signed. Windows
SmartScreen may show "Windows protected your PC". Choose "More info" and
"Run anyway" only after the SHA-256 check above passes.

---

# 日本語

- `@@INSTALLER@@` を実行し、以前と同じ場所へインストールすると上書き更新できます。設定・モデル・会話は残ります。
- エンジンは `%LOCALAPPDATA%\Strata\components\engine\@@ENGINE_VERSION@@-windows-x86_64-cuda-cuda13\` に置きます。`engines\<名前>\` の `.exe` と DLL を一緒にコピーしてください。フォルダーが無ければ作成します。
- インストーラーとエンジンはコード署名されていません。SmartScreen の警告が出たら、`SHA256SUMS` とハッシュを照合したうえで「詳細情報」→「実行」を選んでください。

---

Packed @@DATE@@ by `tools/packaging/all_in_one_release.ps1`.
'@
    $installMd = $installMd.Replace('@@VERSION@@', $Version).
        Replace('@@INSTALLER@@', (Split-Path -Leaf $Installer)).
        Replace('@@PORTABLE@@', (Split-Path -Leaf $PortableZip)).
        Replace('@@ENGINE_VERSION@@', $EngineVersion).
        Replace('@@CUDA@@', $CudaVersion).
        Replace('@@ZIP@@', $ZipName).
        Replace('@@DATE@@', (Get-Date -Format 'yyyy-MM-dd'))
    Set-Content -LiteralPath (Join-Path $staging 'INSTALL.md') -Value $installMd -Encoding utf8

    # 3. SHA256SUMS: every file except itself, sha256sum format, sorted.
    $root = (Resolve-Path -LiteralPath $staging).Path
    $lines = @(Get-ChildItem -LiteralPath $staging -Recurse -File | ForEach-Object {
        [pscustomobject]@{ Rel = $_.FullName.Substring($root.Length + 1).Replace('\', '/'); Full = $_.FullName }
    } | Sort-Object Rel | ForEach-Object { "$(Get-Sha256 $_.Full)  $($_.Rel)" })
    [System.IO.File]::WriteAllLines((Join-Path $staging 'SHA256SUMS'), [string[]]$lines)
    Write-Output "SHA256SUMS: $($lines.Count) file(s)"

    # 4. Zip, then move the finished file into place without overwriting.
    if (Test-Path -LiteralPath $ZipPath) { throw "Output ZIP appeared while packing, not overwriting it: $ZipPath" }
    if (-not ('System.IO.Compression.ZipFile' -as [type])) {
        Add-Type -AssemblyName System.IO.Compression.FileSystem
    }
    [System.IO.Compression.ZipFile]::CreateFromDirectory(
        $staging, $partialZip, [System.IO.Compression.CompressionLevel]::Optimal, $false)
    [System.IO.File]::Move($partialZip, $ZipPath)
    Write-Output "Wrote $ZipPath ($(Format-Size (Get-Item -LiteralPath $ZipPath).Length))"
} finally {
    if (Test-Path -LiteralPath $staging) {
        $dir = Get-Item -LiteralPath $staging -Force
        if ($dir.Parent.FullName -ne (Get-Item -LiteralPath $OutputDir -Force).FullName -or
            $dir.Name -cne ".staging-$Version-$stageId" -or ($dir.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw 'Refusing to clean a different staging path.'
        }
        Remove-Item -LiteralPath $dir.FullName -Recurse -Force
    }
    if (Test-Path -LiteralPath $partialZip) { Remove-Item -LiteralPath $partialZip -Force }
}
