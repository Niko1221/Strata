# Windows PowerShell callers using -NoProfile can import this module explicitly.
function Invoke-StrataMuseLocked {
    param([scriptblock]$Action,[switch]$Legacy)
    $locks = [System.Collections.Generic.List[System.Threading.Mutex]]::new()
    try {
        $names = @('Global\Strata.Muse.Launch.v1')
        if (!$Legacy) { $names += 'Global\Strata.Muse.GgufIO.v1' }
        foreach ($name in $names) {
            $gate = [System.Threading.Mutex]::new($false, $name)
            $acquired = $false
            try {
                try { $acquired = $gate.WaitOne(0) }
                catch [System.Threading.AbandonedMutexException] { $acquired = $true }
                if (!$acquired) { throw 'Muse I/O busy. Request skipped.' }
                $locks.Add($gate)
            } finally {
                if (!$acquired) { $gate.Dispose() }
            }
        }
        & $Action
    } finally {
        for ($index = $locks.Count - 1; $index -ge 0; $index--) {
            try { $locks[$index].ReleaseMutex() } finally { $locks[$index].Dispose() }
        }
    }
}

function Invoke-StrataMuseLegacy {
    param([Parameter(Mandatory,Position=0)][string]$Executable,
          [Parameter(Position=1)][string[]]$ArgumentList)
    Invoke-StrataMuseLocked -Legacy -Action {
        & $Executable @ArgumentList
        $global:LASTEXITCODE = $LASTEXITCODE
    }
}

function Get-FileHash {
    [CmdletBinding(DefaultParameterSetName='Path')]
    param(
        [Parameter(ParameterSetName='Path',Mandatory,Position=0,ValueFromPipeline,ValueFromPipelineByPropertyName)]
        [string[]]$Path,
        [Parameter(ParameterSetName='LiteralPath',Mandatory,Position=0,ValueFromPipelineByPropertyName)]
        [Alias('PSPath','LP')][string[]]$LiteralPath,
        [Parameter(ParameterSetName='StreamParameterSet',Mandatory,Position=0)]
        [System.IO.Stream]$InputStream,
        [Parameter(Position=1)][ValidateSet('SHA1','SHA256','SHA384','SHA512','MD5')]
        [string]$Algorithm
    )
    process {
        $paramsForHash = @{} + $PSBoundParameters
        $protect = $false
        if ($PSCmdlet.ParameterSetName -eq 'StreamParameterSet') {
            $protect = !$InputStream.CanSeek -or $InputStream.Length -ge 64MB -or
                ($InputStream -is [IO.FileStream] -and $InputStream.Name -match '\.(gguf|qsa|mgjt)$')
        } else {
            $wild = $PSCmdlet.ParameterSetName -eq 'Path'
            $targets = if ($wild) { $Path } else { $LiteralPath }
            foreach ($target in $targets) {
                if ($target -match '\.(gguf|qsa|mgjt)$' -or
                    ($wild -and [System.Management.Automation.WildcardPattern]::ContainsWildcardCharacters($target))) {
                    $protect = $true
                    break
                }
                try {
                    $item = Get-Item -LiteralPath $target -Force -ErrorAction Stop
                    if ($item.Length -ge 64MB -or $item.LinkType) { $protect = $true; break }
                } catch { $protect = $true; break }
            }
        }
        if ($protect) {
            Invoke-StrataMuseLocked -Action { Microsoft.PowerShell.Utility\Get-FileHash @paramsForHash }
        } else {
            Microsoft.PowerShell.Utility\Get-FileHash @paramsForHash
        }
    }
}
Export-ModuleMember -Function Get-FileHash,Invoke-StrataMuseLegacy
