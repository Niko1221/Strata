param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('Pre', 'Post', 'Context', 'Selftest')]
    [string]$Mode
)

$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

function Read-Event {
    $raw = [Console]::In.ReadToEnd()
    if ([string]::IsNullOrWhiteSpace($raw)) { return $null }
    return $raw | ConvertFrom-Json
}

function Get-Repo {
    $root = [Environment]::GetEnvironmentVariable('QODER_PROJECT_DIR')
    if ([string]::IsNullOrWhiteSpace($root)) { $root = (Get-Location).Path }
    return [System.IO.Path]::GetFullPath($root)
}

function Get-Participants {
    param([string]$Repo)
    $path = Join-Path $Repo 'docs/workflow/participants.json'
    if (-not (Test-Path -LiteralPath $path)) { return @{} }
    $data = Get-Content -LiteralPath $path -Raw -Encoding UTF8 | ConvertFrom-Json
    return @{
        A = [string]$data.A
        H = [string]$data.H
        N = [string]$data.N
    }
}

function Get-Role {
    param($Event, [hashtable]$Participants)
    $session = [string]$Event.session_id
    foreach ($role in @('A', 'H', 'N')) {
        if ($session -eq $Participants[$role]) { return $role }
    }
    return 'FOREIGN'
}

function Get-Branch {
    param([string]$Repo)
    $result = & git -C $Repo branch --show-current 2>$null
    if ($LASTEXITCODE -ne 0) { return '' }
    return ([string]$result).Trim()
}

function Get-TaskId {
    param($Event, [string]$Repo)
    $explicit = [Environment]::GetEnvironmentVariable('STRATA_TASK_ID')
    if (-not [string]::IsNullOrWhiteSpace($explicit)) { return $explicit }
    $branch = Get-Branch $Repo
    if ($branch -match '^task/(.+)$') { return $Matches[1] }
    return ''
}

function Get-TaskState {
    param([string]$Repo, [string]$TaskId)
    if ([string]::IsNullOrWhiteSpace($TaskId)) { return $null }
    $path = Join-Path $Repo 'docs/workflow/state.json'
    if (-not (Test-Path -LiteralPath $path)) { return $null }
    $state = Get-Content -LiteralPath $path -Raw -Encoding UTF8 | ConvertFrom-Json
    $property = $state.tasks.PSObject.Properties[$TaskId]
    if ($null -eq $property) { return $null }
    return $property.Value
}

function Read-ShellTokens {
    param([string]$Command)
    $tokens = [System.Collections.Generic.List[object]]::new()
    $value = ''
    $dynamic = $false
    $quote = ''
    $i = 0
    while ($i -lt $Command.Length) {
        $c = $Command[$i]
        if ($quote -eq "'") {
            if ($c -eq "'") { $quote = '' } else { $value += $c }
            $i++
            continue
        }
        if ($quote -eq '"') {
            if ($c -eq '"') {
                $quote = ''
            } elseif ($c -eq '\') {
                $dynamic = $true
                $i++
                if ($i -lt $Command.Length) { $value += $Command[$i] }
            } elseif ($c -eq '$' -or $c -eq '`') {
                $dynamic = $true
                $value += $c
            } else {
                $value += $c
            }
            $i++
            continue
        }
        if ($quote -eq '`') {
            if ($c -eq '`') { $quote = '' } else { $value += $c }
            $i++
            continue
        }
        if ($c -eq '\') {
            $dynamic = $true
            $i++
            if ($i -lt $Command.Length) { $value += $Command[$i] }
            $i++
            continue
        }
        if ($c -eq '"' -or $c -eq "'") {
            $quote = $c
            $dynamic = $true
            $i++
            continue
        }
        if ($c -eq '`') {
            $quote = '`'
            $dynamic = $true
            $i++
            continue
        }
        if ($c -eq '$') {
            $dynamic = $true
            $value += $c
            $i++
            continue
        }
        if ($c -in @('*', '?', '[', ']', '{', '}', '(', ')', '~')) {
            $dynamic = $true
            $value += $c
            $i++
            continue
        }
        if ([char]::IsWhiteSpace($c) -or $c -in @(';', '&', '|', '<', '>')) {
            if ($value.Length -gt 0) {
                $tokens.Add([pscustomobject]@{ Kind = 'Word'; Value = $value; Dynamic = $dynamic })
                $value = ''
                $dynamic = $false
            }
            if (-not [char]::IsWhiteSpace($c) -or $c -eq "`n" -or $c -eq "`r") {
                $tokens.Add([pscustomobject]@{ Kind = 'Separator'; Value = [string]$c; Dynamic = $false })
            }
            $i++
            continue
        }
        $value += $c
        $i++
    }
    if ($value.Length -gt 0) {
        $tokens.Add([pscustomobject]@{ Kind = 'Word'; Value = $value; Dynamic = $dynamic })
    }
    return $tokens.ToArray()
}

function Test-ShellWrapper {
    param([string]$Leaf)
    return $Leaf -in @('env', 'command', 'exec', 'sudo', 'doas', 'time', 'nohup', 'setsid', 'stdbuf', 'nice', 'busybox', 'xargs', 'sh', 'bash', 'zsh', 'dash', 'pwsh', 'powershell', 'cmd', 'cmd.exe', 'wsl')
}

function Test-GitInvocation {
    param([string]$Command)
    $expectExecutable = $true
    $wrapper = $false
    foreach ($token in (Read-ShellTokens $Command)) {
        if ($token.Kind -eq 'Separator') {
            $expectExecutable = $true
            $wrapper = $false
            continue
        }
        $leaf = $token.Value -replace '^.*[\\/]', ''
        if ($token.Dynamic -and $token.Value -imatch '(^|[^A-Za-z0-9_])git(?:\.exe)?(?=$|[^A-Za-z0-9_])') { return $true }
        if ($expectExecutable) {
            if (-not $token.Dynamic -and $token.Value -match '^[A-Za-z_][A-Za-z0-9_]*=') { continue }
            if ($token.Dynamic) { return $true }
            if ($leaf -imatch '^git(?:\.exe)?$') { return $true }
            $wrapper = Test-ShellWrapper $leaf
            $expectExecutable = $false
            continue
        }
        if ($leaf -imatch '^git(?:\.exe)?$') { return $true }
        if ($wrapper -and $token.Dynamic) { return $true }
    }
    return $false
}

function Get-GitCommand {
    param([string]$Command)
    if ($Command -match '[\r\n]' -or $Command -notmatch '^[A-Za-z0-9._:/ =-]+$' -or $Command -ne $Command.Trim()) {
        return [pscustomobject]@{ Kind = 'Invalid'; Reason = 'git invocation должен быть одной literal-командой без shell-метасимволов.' }
    }
    $prefix = '^[A-Za-z0-9._:/-]*git(?:\.exe)?(?: -C [A-Za-z0-9._:/-]+)?'
    $safePrefix = "$prefix --no-pager --no-optional-locks -c core.fsmonitor=false"
    $diffPrefix = "$safePrefix diff --no-ext-diff --no-textconv"
    $logPrefix = "$safePrefix log --no-ext-diff --no-textconv"
    $showPrefix = "$safePrefix show --no-ext-diff --no-textconv"
    $path = '(?!-)[A-Za-z0-9._:/-]+'
    $branch = '(?!-)[A-Za-z0-9._/-]+'
    $ref = '(?!-)[A-Za-z0-9._:/-]+'
    $remote = '(?!-)[A-Za-z0-9._/-]+'
    $message = '[A-Za-z0-9._:/-]+'

    $readOnly = @(
        "$safePrefix branch (?:-vv|--show-current)",
        "$safePrefix worktree list(?: --porcelain)?",
        "$diffPrefix --cached(?: -- $path)?",
        "$diffPrefix $ref $ref(?: -- $path)?",
        "$logPrefix(?: --oneline)?(?: -\d+)?",
        "$showPrefix(?: --stat)?(?: $ref)?",
        "$safePrefix rev-parse (?:--show-toplevel|--verify $ref|$ref)",
        "$safePrefix merge-base (?:--is-ancestor )?$ref $ref",
        "$safePrefix for-each-ref(?: $ref)?",
        "$safePrefix symbolic-ref --short HEAD"
    )
    foreach ($form in $readOnly) {
        if ($Command -cmatch "$form$") { return [pscustomobject]@{ Kind = 'ReadOnly' } }
    }

    if ($Command -cmatch "$prefix worktree add ($path) ($branch)$") {
        return [pscustomobject]@{ Kind = 'WorktreeAdd' }
    }
    if ($Command -cmatch "$prefix branch (?:-D|-d|--delete) ($branch)$") {
        return [pscustomobject]@{ Kind = 'BranchDelete'; Target = $Matches[1] }
    }
    if ($Command -cmatch "$prefix worktree remove(?: (?:--force|-f))? ($path)$") {
        return [pscustomobject]@{ Kind = 'WorktreeRemove'; Target = $Matches[1] }
    }
    if ($Command -cmatch "$prefix commit (?:-m $message|-F $path|--file $path)$") {
        return [pscustomobject]@{ Kind = 'Commit' }
    }
    if ($Command -cmatch "$prefix push (?:(?:-u|--set-upstream) )?$remote $ref$") {
        return [pscustomobject]@{ Kind = 'Push' }
    }
    if ($Command -cmatch "$prefix merge (?:--ff-only )?$ref$") {
        return [pscustomobject]@{ Kind = 'Merge' }
    }
    return [pscustomobject]@{ Kind = 'Invalid'; Reason = 'git-команда не входит в strict allowlist.' }
}

function Get-WorktreeInfo {
    param([string]$Repo)
    $result = & git -C $Repo worktree list --porcelain 2>$null
    if ($LASTEXITCODE -ne 0) { return $null }
    $paths = @{}
    $main = ''
    $path = ''
    foreach ($line in $result) {
        if ($line -match '^worktree (.+)$') {
            $path = $Matches[1]
            if ([string]::IsNullOrEmpty($main)) { $main = $path }
        } elseif ($line -match '^branch refs/heads/(.+)$') {
            $paths[$Matches[1]] = $path
        }
    }
    if ([string]::IsNullOrEmpty($main)) { return $null }
    return [pscustomobject]@{ Main = $main; Paths = $paths }
}

function Get-NormalizedPath {
    param([string]$Base, [string]$Path)
    if ([string]::IsNullOrWhiteSpace($Path)) { return '' }
    try {
        if ([System.IO.Path]::IsPathRooted($Path)) {
            $full = [System.IO.Path]::GetFullPath($Path)
        } else {
            $full = [System.IO.Path]::GetFullPath((Join-Path $Base $Path))
        }
        return $full.TrimEnd([char[]]@('\', '/'))
    } catch {
        return ''
    }
}

function Test-SamePath {
    param([string]$A, [string]$B)
    if ([string]::IsNullOrEmpty($A) -or [string]::IsNullOrEmpty($B)) { return $false }
    return [string]::Equals($A, $B, [System.StringComparison]::OrdinalIgnoreCase)
}

function Test-BuildOrTest {
    param([string]$Command)
    $expectExecutable = $true
    $wrapper = $false
    $executable = ''
    $cmakeCandidate = $false
    foreach ($token in (Read-ShellTokens $Command)) {
        if ($token.Kind -eq 'Separator') {
            $expectExecutable = $true
            $wrapper = $false
            $executable = ''
            $cmakeCandidate = $false
            continue
        }
        if ($token.Value -imatch 'build_strata_nommq') { return $true }
        $leaf = ($token.Value -replace '^.*[\\/]', '') -replace '(?i)\.exe$', ''
        if ($leaf -imatch '^python(?:[23](?:\.\d+)*)?$|^pythonw(?:[23](?:\.\d+)*)?$|^py(?:w(?:[23](?:\.\d+)*)?)?$') { return $true }
        if ($leaf -imatch '^cmake$') { $cmakeCandidate = $true }
        if ($leaf -imatch '^(?:ninja|ctest|pytest)$') { return $true }
        if ($token.Dynamic) {
            if ($expectExecutable -or $wrapper) { return $true }
            if ($token.Value -imatch 'python|pytest|ninja|ctest|cmake') { return $true }
        }
        if ($expectExecutable) {
            if (-not $token.Dynamic -and $token.Value -match '^[A-Za-z_][A-Za-z0-9_]*=') { continue }
            if ($token.Dynamic) { return $true }
            $executable = $leaf
            if ($executable -imatch '^(?:ninja|ctest|pytest)$' -or $executable -imatch '^build_strata_nommq') { return $true }
            $wrapper = Test-ShellWrapper $executable
            $expectExecutable = $false
            continue
        }
        if ($wrapper -and $token.Dynamic) { return $true }
        if ($wrapper -and $leaf -imatch '^(?:pytest|ninja|ctest|cmake)$') { return $true }
        if ($cmakeCandidate -and $token.Value -eq '--build') { return $true }
    }
    return $false
}

function Get-ToolPath {
    param($Event)
    $input = $Event.tool_input
    if ($null -eq $input) { return '' }
    $path = [string]$input.file_path
    if ([string]::IsNullOrWhiteSpace($path)) { $path = [string]$input.path }
    return $path
}

function Assert-PreToolUse {
    param($Event, [string]$Repo, [hashtable]$Participants)
    $tool = [string]$Event.tool_name
    if ($tool -eq 'Agent') { return 'Workflow v3 запрещает Agent/subagents; используйте отдельные сеансы A/H/N.' }

    $mutation = $false
    $gitCommand = $null
    if ($tool -in @('Write', 'Edit')) { $mutation = $true }
    if ($tool -eq 'Bash') {
        $command = [string]$Event.tool_input.command
        if (Test-GitInvocation $command) {
            $gitCommand = Get-GitCommand $command
            if ($gitCommand.Kind -eq 'Invalid') { return "Workflow v3: $($gitCommand.Reason) Команда заблокирована." }
            if ($gitCommand.Kind -eq 'ReadOnly') { return $null }
            $mutation = $true
        }
        if (Test-BuildOrTest $command) { $mutation = $true }
    }
    if (-not $mutation) { return $null }

    $role = Get-Role $Event $Participants
    if ($role -eq 'FOREIGN') { return 'Workflow v3: FOREIGN не выполняет мутации, build или GPU.' }

    if ($tool -in @('Write', 'Edit')) {
        if ($role -eq 'N') {
            $path = Get-ToolPath $Event
            $normalized = $path.Replace('\', '/')
            if ($normalized -notmatch '^docs/workflow/tasks/[^/]+/REVIEW_REPORT\.(md|json)$') {
                return 'Workflow v3: N пишет только REVIEW_REPORT.md/.json в каталог задачи.'
            }
            return $null
        }
        if ($role -eq 'H') {
            $branch = Get-Branch $Repo
            if ($branch -notmatch '^task/') { return 'Workflow v3: H редактирует только отдельную task-ветку.' }
            $path = Get-ToolPath $Event
            $full = [System.IO.Path]::GetFullPath((Join-Path $Repo $path))
            if ($full -ne $Repo -and -not $full.StartsWith($Repo + [System.IO.Path]::DirectorySeparatorChar)) {
                return 'Workflow v3: H не пишет вне репозитория.'
            }
            foreach ($reserved in @('docs/workflow/state.json', 'docs/workflow/events.jsonl', 'docs/workflow/participants.json')) {
                $reservedPath = [System.IO.Path]::GetFullPath((Join-Path $Repo $reserved))
                if ($full -eq $reservedPath) { return 'Workflow v3: глобальный state меняет только A через workflow.py.' }
            }
        }
        return $null
    }

    $command = [string]$Event.tool_input.command
    if ($null -eq $gitCommand -and (Test-BuildOrTest $command)) {
        if ($role -ne 'A') { return 'Workflow v3: build/test выполняет A после CODE_APPROVED.' }
        return $null
    }

    if ($null -ne $gitCommand -and $gitCommand.Kind -eq 'WorktreeAdd') {
        if ($role -ne 'A') { return 'Workflow v3: worktree add выполняет только A.' }
        $taskId = Get-TaskId $Event $Repo
        $task = Get-TaskState $Repo $taskId
        if ($null -eq $task) { return 'Workflow v3: для worktree add нужен task state.' }
    }

    if ($null -ne $gitCommand -and $gitCommand.Kind -in @('BranchDelete', 'WorktreeRemove')) {
        if ($role -ne 'A') { return 'Workflow v3: branch/worktree cleanup выполняет только A.' }
        $taskId = Get-TaskId $Event $Repo
        $task = Get-TaskState $Repo $taskId
        if ($null -eq $task) { return 'Workflow v3: для cleanup нужен task state.' }
        $target = [pscustomobject]@{ Kind = $gitCommand.Kind; Value = [string]$gitCommand.Target }
        $taskBranch = [string]$task.branch
        if ($target.Kind -eq 'BranchDelete') {
            $branchName = [string]$target.Value
            if ($branchName.StartsWith('refs/heads/')) { $branchName = $branchName.Substring(11) }
            $currentBranch = Get-Branch $Repo
            if ($branchName -eq 'main') { return 'Workflow v3: удаление main запрещено.' }
            if ($branchName -eq $taskBranch -or (-not [string]::IsNullOrEmpty($currentBranch) -and $branchName -eq $currentBranch)) {
                return 'Workflow v3: удаление текущей task branch запрещено.'
            }
        } else {
            $info = Get-WorktreeInfo $Repo
            if ($null -eq $info) { return 'Workflow v3: protected worktree не определён; команда заблокирована.' }
            $targetPath = Get-NormalizedPath $Repo ([string]$target.Value)
            if ([string]::IsNullOrEmpty($targetPath)) { return 'Workflow v3: cleanup path не определён; команда заблокирована.' }
            $mainPath = Get-NormalizedPath $Repo ([string]$info.Main)
            if (Test-SamePath $targetPath $mainPath) { return 'Workflow v3: удаление main worktree запрещено.' }
            $currentPath = Get-NormalizedPath $Repo $Repo
            if (Test-SamePath $targetPath $currentPath) { return 'Workflow v3: удаление текущего task worktree запрещено.' }
            if ($info.Paths.ContainsKey($taskBranch)) {
                $taskPath = Get-NormalizedPath $Repo ([string]$info.Paths[$taskBranch])
                if (Test-SamePath $targetPath $taskPath) { return 'Workflow v3: удаление текущего task worktree запрещено.' }
            }
            $taskWorktree = [string]$task.worktree
            if (-not [string]::IsNullOrWhiteSpace($taskWorktree)) {
                $taskPath = Get-NormalizedPath $Repo $taskWorktree
                if (Test-SamePath $targetPath $taskPath) { return 'Workflow v3: удаление текущего task worktree запрещено.' }
            }
        }
        if ($task.gate -notin @('MERGED', 'ARCHIVED')) { return 'Workflow v3: branch/worktree cleanup разрешён только на MERGED или ARCHIVED.' }
    }

    if ($null -ne $gitCommand -and $gitCommand.Kind -in @('Commit', 'Push', 'Merge')) {
        if ($role -ne 'A') { return 'Workflow v3: git-мутации выполняет только A.' }
        $taskId = Get-TaskId $Event $Repo
        $task = Get-TaskState $Repo $taskId
        if ($null -eq $task) { return 'Workflow v3: для git-мутации нужен task state.' }
        if ($gitCommand.Kind -eq 'Commit' -and $task.gate -ne 'UPSTREAM_PR_CHECK') {
            return 'Workflow v3: commit main разрешён только на UPSTREAM_PR_CHECK.'
        }
        if ($gitCommand.Kind -in @('Push', 'Merge') -and $task.gate -ne 'MERGED') {
            return 'Workflow v3: push/merge main разрешены только после MERGED.'
        }
    }
    return $null
}

function Write-Context {
    param($Event, [string]$Repo, [hashtable]$Participants)
    $role = Get-Role $Event $Participants
    $taskId = Get-TaskId $Event $Repo
    $task = Get-TaskState $Repo $taskId
    Write-Output "WORKFLOW v3: роль=$role task=$taskId gate=$($task.gate)"
    switch ($role) {
        'A' { Write-Output 'A: TASK_IDEA, idea diagram, прогоны, INTEGRATION_REPORT, commit/push/merge после гейтов; после MERGED/ARCHIVED создать CLEANUP_REPORT и выполнить transition CLEANUP. H/N задания только callbackMode=supervise; после callback читать финал, сохранять SHA и отправлять ACK.' }
        'H' { Write-Output 'H: IMPL_PLAN, PATCH, DOC_IMPL, algorithm diagram в task-worktree; без commit/push/merge и GPU. Перед завершением вернуть A путь+SHA+статус; отправка результата не равна приёмке.' }
        'N' { Write-Output 'N: read-only REVIEW_REPORT C1-C10; без edit/build/GPU. Вернуть A verdict+путь+SHA; callback завершения не равен APPROVED.' }
        default { Write-Output 'FOREIGN: только read-only.' }
    }
}

function Write-Audit {
    param($Event, [string]$Repo, [hashtable]$Participants)
    $role = Get-Role $Event $Participants
    $path = Join-Path $Repo 'docs/workflow/events.jsonl'
    $record = [ordered]@{
        time = [DateTime]::UtcNow.ToString('o')
        event = 'post-tool-use'
        actor = $role
        tool = [string]$Event.tool_name
        target = (Get-ToolPath $Event)
    }
    Add-Content -LiteralPath $path -Value ($record | ConvertTo-Json -Compress) -Encoding UTF8
}

function Invoke-Selftest {
    [Environment]::SetEnvironmentVariable('STRATA_TASK_ID', 'T1')
    $root = Join-Path ([System.IO.Path]::GetTempPath()) ('workflow-hook-' + [Guid]::NewGuid().ToString('N'))
    $repo = Join-Path $root 'repo'
    New-Item -ItemType Directory -Path (Join-Path $repo 'docs/workflow') -Force | Out-Null
    New-Item -ItemType Directory -Path (Join-Path $repo 'docs/workflow/locks') -Force | Out-Null
    & git -C $repo init -q -b main
    & git -C $repo config user.name 'Workflow Test'
    & git -C $repo config user.email 'workflow@example.invalid'
    Set-Content -LiteralPath (Join-Path $repo 'base.txt') -Value 'base'
    & git -C $repo add base.txt
    & git -C $repo commit -q -m base
    & git -C $repo branch task/T1
    & git -C $repo branch task/old
    $taskRepo = Join-Path $root 'task'
    $oldRepo = Join-Path $root 'old'
    $repoSlash = $repo.Replace('\', '/')
    $taskRepoSlash = $taskRepo.Replace('\', '/')
    $oldRepoSlash = $oldRepo.Replace('\', '/')
    & git -C $repo worktree add -q $taskRepo task/T1
    & git -C $repo worktree add -q $oldRepo task/old
    $participants = @{ A = 'A'; H = 'H'; N = 'N' }
    @{ A = 'A'; H = 'H'; N = 'N' } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $repo 'docs/workflow/participants.json') -Encoding UTF8
    $state = @{ version = 1; tasks = @{ T1 = @{ gate = 'G5'; branch = 'task/T1'; upstreamPr = @{ status = 'not-run' } } } }
    $state | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $repo 'docs/workflow/state.json') -Encoding UTF8
    $passed = 0
    function Check($Condition, $Name) {
        if (-not $Condition) { throw "Assertion failed: $Name" }
        $script:passed += 1
        Write-Output "ok $script:passed`: $Name"
    }
    function Check-GitDeniedForAllRoles {
        param([string[]]$Commands)
        foreach ($gitInput in $Commands) {
            foreach ($actor in @('A', 'H', 'N', 'X')) {
                $event = [pscustomobject]@{ tool_name = 'Bash'; session_id = $actor; tool_input = @{ command = $gitInput } }
                Check ($null -ne (Assert-PreToolUse $event $repo $participants)) "$actor strict deny: $gitInput"
            }
        }
    }
    function Check-GitReadOnlyForAllRoles {
        param([string[]]$Commands)
        foreach ($gitInput in $Commands) {
            foreach ($actor in @('A', 'H', 'N', 'X')) {
                $event = [pscustomobject]@{ tool_name = 'Bash'; session_id = $actor; tool_input = @{ command = $gitInput } }
                Check ($null -eq (Assert-PreToolUse $event $repo $participants)) "$actor read-only allow: $gitInput"
            }
        }
    }
    function Check-BuildDeniedForNonA {
        param([string[]]$Commands)
        foreach ($buildInput in $Commands) {
            $event = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = $buildInput } }
            Check ($null -eq (Assert-PreToolUse $event $repo $participants)) "A build/test allow: $buildInput"
            foreach ($actor in @('H', 'N', 'X')) {
                $event = [pscustomobject]@{ tool_name = 'Bash'; session_id = $actor; tool_input = @{ command = $buildInput } }
                Check ($null -ne (Assert-PreToolUse $event $repo $participants)) "$actor build/test deny: $buildInput"
            }
        }
    }
    function Check-BuildDeniedForAllRoles {
        param([string[]]$Commands)
        foreach ($buildInput in $Commands) {
            foreach ($actor in @('A', 'H', 'N', 'X')) {
                $event = [pscustomobject]@{ tool_name = 'Bash'; session_id = $actor; tool_input = @{ command = $buildInput } }
                Check ($null -ne (Assert-PreToolUse $event $repo $participants)) "$actor dynamic build/test deny: $buildInput"
            }
        }
    }
    $escapedGitGateInputs = @(
        '\git push origin main',
        '\git commit -m x',
        '\git merge task/old',
        '\git branch -D task/old'
    )
    $deniedGitInputs = @(
        'git -c alias.bd=branch bd -D main',
        'git -c alias.ci=commit ci -m x',
        'git -c alias.pu=push pu origin main',
        'git -c alias.me=merge me main',
        'git -c alias.wr=worktree wr remove ../old',
        'git -c alias.wr=worktree wr remove <path>',
        'git branch -m task/old task/new',
        'git worktree move ../old ../new',
        'git worktree move old new',
        'git worktree prune',
        'git update-ref refs/heads/task/old HEAD~1',
        'git tag -d v1',
        'git reset --hard HEAD',
        'git rebase main',
        'git checkout main',
        'git switch main',
        'git restore .',
        'git clean -fd',
        'git stash',
        'git config user.name x',
        'git remote add origin x',
        'git fetch origin',
        'git pull origin main',
        'git clone repo',
        'git apply patch.diff',
        'git gc',
        'g\it branch -D main',
        '\git push origin main',
        'g"i"t commit -m x',
        '/mingw64/bin/g\it branch --delete main',
        '/mingw64/bin/g"i"t.exe status',
        "git'' status",
        '$GIT status',
        'g$SUFFIX status',
        '`git` status',
        '$(git) status',
        'echo ok; g\it branch -D main',
        'echo ok && $GIT push origin main',
        'env git push origin main',
        'command g\it branch -D main',
        'sudo $GIT push origin main',
        "sh -c 'git push origin main'",
        'bash -c "git push origin main"',
        'mywrapper git push origin main',
        'mywrapper $GIT push origin main',
        'g* branch -D main',
        '{git,other} status',
        'GIT=git $GIT status',
        'FOO=x g\it status',
        'git status',
        'git status --short',
        'git diff',
        'git diff --no-ext-diff --no-textconv',
        'git log',
        'git show HEAD',
        'git --no-pager status',
        'git --no-optional-locks status',
        'git -c core.fsmonitor=false status',
        'git -c core.fsmonitor=true status',
        'git -c diff.external=evil diff',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false diff',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv --check',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv --stat',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv --numstat',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv --name-only',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv --name-status',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv HEAD',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv -- tools/workflow/workflow.py',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv HEAD -- tools/workflow/workflow.py',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false status',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false status --short',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false log',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false show HEAD',
        'git -c core.fsmonitor=false --no-pager --no-optional-locks status',
        'GIT_EXTERNAL_DIFF=evil git diff',
        'GIT_PAGER=evil git log',
        'git ci -m x',
        'git frobnicate',
        'git --config-env=alias.pu=PUSH pu origin main',
        'git --exec-path',
        'git -C repo --no-pager status',
        'git -C',
        '/mingw64/bin/git.exe -c alias.pu=push pu origin main',
        '/mingw64/bin/git.exe reset --hard HEAD',
        '/mingw64/bin/git.exe frobnicate',
        'C:/Program Files/Git/cmd/git.exe status',
        'git status > status.txt',
        'git status && git push origin main',
        'git branch -D task/old; git status',
        'git branch -D task/old | cat',
        'git branch -D task/old main',
        'git branch -D "main"',
        'git worktree add -q ../new task/new',
        'git worktree add -f task/new',
        'git worktree remove -f',
        'git worktree remove --force',
        'git branch -D --delete',
        'git show --help',
        'git commit --amend -m x',
        'git commit --no-verify -m x',
        'git commit -m pytest',
        'git push --force origin main',
        'git push origin --force',
        'git push origin main task/other',
        'git merge --no-ff main',
        'git merge --ff-only',
        'git merge --no-ff'
    )
    $readOnlyGitInputs = @(
        'git --no-pager --no-optional-locks -c core.fsmonitor=false branch -vv',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false branch --show-current',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false worktree list',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false worktree list --porcelain',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv --cached',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv --cached -- tools/workflow/workflow.py',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv HEAD task/T1',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv HEAD task/T1 -- tools/workflow/workflow.py',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false log --no-ext-diff --no-textconv',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false log --no-ext-diff --no-textconv --oneline -5',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false show --no-ext-diff --no-textconv HEAD',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false show --no-ext-diff --no-textconv --stat HEAD',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false rev-parse HEAD',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false rev-parse --verify HEAD',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false rev-parse --show-toplevel',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false merge-base HEAD task/T1',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false merge-base --is-ancestor HEAD task/T1',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false for-each-ref refs/heads',
        'git --no-pager --no-optional-locks -c core.fsmonitor=false symbolic-ref --short HEAD',
        'git -C repo --no-pager --no-optional-locks -c core.fsmonitor=false worktree list --porcelain',
        '/mingw64/bin/git.exe --no-pager --no-optional-locks -c core.fsmonitor=false worktree list --porcelain'
    )
    $buildTestInputs = @(
        'python tools/workflow/test_workflow.py',
        'py tools/workflow/test_workflow.py',
        'python3 tools/workflow/test_workflow.py',
        'pytest',
        'ninja',
        'ctest',
        'cmake --build .',
        'build_strata_nommq -Mode all',
        '/usr/bin/ninja',
        'tools/ctest',
        'env ninja',
        'sudo ctest',
        'mywrapper python tools/workflow/test_workflow.py',
        'mywrapper cmake --build .',
        'python -m unittest discover',
        'python3 -m doctest README.md',
        'python -m nose',
        'python -c "import unittest; unittest.main()"',
        'FOO=bar python -m unittest discover',
        'echo ok; python -m unittest discover',
        'python2 script.py',
        'python3.11 -m unittest',
        'pythonw script.py',
        'pyw tools/workflow/test_workflow.py',
        'pyw -m unittest discover',
        'C:/Windows/pyw.exe -m doctest README.md',
        'pyw.exe -m unittest',
        'pyw2 script.py',
        'pyw3 -m doctest README.md',
        'pyw3.11 -m unittest',
        '/usr/bin/pyw -m unittest',
        'tools/pyw -m doctest README.md',
        'FOO=bar pyw -m unittest discover',
        'env pyw -m unittest discover',
        'sudo pyw3 -m doctest README.md',
        'mywrapper pyw -m unittest discover',
        'echo ok; pyw -m unittest discover',
        'echo ok && pyw.exe -m doctest README.md',
        'py -m unittest',
        'python.exe -m unittest',
        '/usr/bin/python3 -m doctest README.md',
        'tools/python -m unittest',
        'env python -m unittest',
        'sudo py -m unittest',
        'mywrapper python -m unittest',
        'echo ok && py -m unittest'
    )
    $dynamicBuildTestInputs = @(
        'py\thon tools/workflow/test_workflow.py',
        'pyth"on" tools/workflow/test_workflow.py',
        'nin\ja',
        'c\test',
        '$PY tools/workflow/test_workflow.py',
        'g$SUFFIX',
        'env py\thon tools/workflow/test_workflow.py',
        'sudo $PY tools/workflow/test_workflow.py',
        'echo ok && nin\ja',
        '/usr/bin/nin\ja',
        'c"te"st'
    )
    Check-GitDeniedForAllRoles $deniedGitInputs
    Check-GitDeniedForAllRoles $escapedGitGateInputs
    Check-GitReadOnlyForAllRoles $readOnlyGitInputs
    Check-BuildDeniedForNonA $buildTestInputs
    Check-BuildDeniedForAllRoles $dynamicBuildTestInputs
    $agent = [pscustomobject]@{ tool_name = 'Agent'; session_id = 'A'; tool_input = @{} }
    Check ($null -ne (Assert-PreToolUse $agent $repo $participants)) 'Agent запрещён'
    $hCommit = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'H'; tool_input = @{ command = 'git -C repo commit -m x' } }
    Check ($null -ne (Assert-PreToolUse $hCommit $repo $participants)) 'H commit запрещён'
    $nWrite = [pscustomobject]@{ tool_name = 'Write'; session_id = 'N'; tool_input = @{ file_path = 'x.txt' } }
    Check ($null -ne (Assert-PreToolUse $nWrite $repo $participants)) 'N edit запрещён'
    $nReview = [pscustomobject]@{ tool_name = 'Write'; session_id = 'N'; tool_input = @{ file_path = 'docs/workflow/tasks/T1/REVIEW_REPORT.md' } }
    Check ($null -eq (Assert-PreToolUse $nReview $repo $participants)) 'N REVIEW_REPORT разрешён'
    $foreign = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'X'; tool_input = @{ command = 'ninja' } }
    Check ($null -ne (Assert-PreToolUse $foreign $repo $participants)) 'Foreign build запрещён'
    $aPush = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'git push origin main' } }
    $aAbsPush = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = '/mingw64/bin/git push origin main' } }
    $aAbsExePush = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = '/mingw64/bin/git.exe push origin main' } }
    $hAbsExePush = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'H'; tool_input = @{ command = '/mingw64/bin/git.exe push origin main' } }
    $nAbsExePush = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'N'; tool_input = @{ command = '/mingw64/bin/git.exe push origin main' } }
    $aAbsExeCommit = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = '/mingw64/bin/git.exe commit -m x' } }
    $aAbsExeMerge = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = '/mingw64/bin/git.exe merge task/old' } }
    $aSpaceExePush = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'C:/Program Files/Git/cmd/git.exe push origin main' } }
    $hAbsCommit = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'H'; tool_input = @{ command = '/mingw64/bin/git commit -m x' } }
    $nAbsCommit = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'N'; tool_input = @{ command = '/mingw64/bin/git.exe commit -m x' } }
    $foreignAbsCommit = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'X'; tool_input = @{ command = '/mingw64/bin/git.exe commit -m x' } }
    $aCommitFile = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'git commit -F .git/MSG_task.txt' } }
    $hMerge = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'H'; tool_input = @{ command = 'git merge task/old' } }
    $nMerge = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'N'; tool_input = @{ command = 'git merge task/old' } }
    $foreignPush = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'X'; tool_input = @{ command = 'git push origin main' } }
    $foreignMerge = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'X'; tool_input = @{ command = 'git merge task/old' } }
    Check ($null -ne (Assert-PreToolUse $aPush $repo $participants)) 'A push до MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aAbsPush $repo $participants)) 'A absolute git push до MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aAbsExePush $repo $participants)) 'A absolute git.exe push до MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $hAbsExePush $repo $participants)) 'H absolute git.exe push запрещён'
    Check ($null -ne (Assert-PreToolUse $nAbsExePush $repo $participants)) 'N absolute git.exe push запрещён'
    Check ($null -ne (Assert-PreToolUse $aAbsExeCommit $repo $participants)) 'A absolute git.exe commit вне UPSTREAM_PR_CHECK запрещён'
    Check ($null -ne (Assert-PreToolUse $aAbsExeMerge $repo $participants)) 'A absolute git.exe merge до MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aSpaceExePush $repo $participants)) 'A space executable push запрещён'
    Check ($null -ne (Assert-PreToolUse $hAbsCommit $repo $participants)) 'H absolute git commit запрещён'
    $state.tasks.T1.gate = 'UPSTREAM_PR_CHECK'
    $state | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $repo 'docs/workflow/state.json') -Encoding UTF8
    Check-GitDeniedForAllRoles $escapedGitGateInputs
    Check ($null -eq (Assert-PreToolUse $aAbsExeCommit $repo $participants)) 'A absolute git.exe commit на UPSTREAM_PR_CHECK разрешён'
    Check ($null -eq (Assert-PreToolUse $aCommitFile $repo $participants)) 'A commit -F на UPSTREAM_PR_CHECK разрешён'
    Check ($null -ne (Assert-PreToolUse $hAbsCommit $repo $participants)) 'H commit на UPSTREAM_PR_CHECK запрещён'
    Check ($null -ne (Assert-PreToolUse $nAbsCommit $repo $participants)) 'N commit на UPSTREAM_PR_CHECK запрещён'
    Check ($null -ne (Assert-PreToolUse $foreignAbsCommit $repo $participants)) 'FOREIGN commit на UPSTREAM_PR_CHECK запрещён'
    $state.tasks.T1.gate = 'G5'
    $state | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $repo 'docs/workflow/state.json') -Encoding UTF8
    $aBranchList = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'git --no-pager --no-optional-locks -c core.fsmonitor=false branch -vv' } }
    $aWorktreeList = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'git --no-pager --no-optional-locks -c core.fsmonitor=false worktree list' } }
    $aWorktreeAdd = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'git worktree add ../new task/new' } }
    $hWorktreeAdd = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'H'; tool_input = @{ command = 'git worktree add ../new task/new' } }
    $nWorktreeAdd = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'N'; tool_input = @{ command = 'git worktree add ../new task/new' } }
    $foreignWorktreeAdd = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'X'; tool_input = @{ command = 'git worktree add ../new task/new' } }
    Check ($null -eq (Assert-PreToolUse $aBranchList $repo $participants)) 'A branch list разрешён'
    Check ($null -eq (Assert-PreToolUse $aWorktreeList $repo $participants)) 'A worktree list разрешён'
    Check ($null -eq (Assert-PreToolUse $aWorktreeAdd $repo $participants)) 'A worktree add разрешён'
    Check ($null -ne (Assert-PreToolUse $hWorktreeAdd $repo $participants)) 'H worktree add запрещён'
    Check ($null -ne (Assert-PreToolUse $nWorktreeAdd $repo $participants)) 'N worktree add запрещён'
    Check ($null -ne (Assert-PreToolUse $foreignWorktreeAdd $repo $participants)) 'FOREIGN worktree add запрещён'
    $aBranchDeleteMain = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'git branch -D main' } }
    $aBranchDeleteTask = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'git branch -D task/T1' } }
    $aBranchDeleteLongMain = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'git branch --delete main' } }
    $hBranchDeleteLongMain = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'H'; tool_input = @{ command = 'git branch --delete main' } }
    $nBranchDeleteLongMain = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'N'; tool_input = @{ command = 'git branch --delete main' } }
    $aBranchDeleteLongOld = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'git branch --delete task/old' } }
    $aAbsBranchDeleteMain = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = '/mingw64/bin/git branch --delete main' } }
    $hAbsBranchDeleteMain = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'H'; tool_input = @{ command = '/mingw64/bin/git branch --delete main' } }
    $nAbsBranchDeleteMain = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'N'; tool_input = @{ command = '/mingw64/bin/git branch --delete main' } }
    $aAbsBranchDeleteOld = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = '/mingw64/bin/git branch --delete task/old' } }
    $aAbsExeBranchDeleteOld = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'C:/Git/cmd/git.exe branch --delete task/old' } }
    $aSpaceExeBranchDeleteMain = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'C:/Program Files/Git/cmd/git.exe branch --delete main' } }
    $aWorktreeRemoveMain = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = "git worktree remove $repoSlash" } }
    $aWorktreeRemoveTask = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = "git worktree remove $taskRepoSlash" } }
    $aWorktreeRemoveMainForce = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = "git worktree remove --force $repoSlash" } }
    $aWorktreeRemoveTaskForce = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = "git worktree remove --force $taskRepoSlash" } }
    $aWorktreeRemoveForceOld = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = "git worktree remove --force $oldRepoSlash" } }
    $hWorktreeRemoveForceOld = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'H'; tool_input = @{ command = "git worktree remove --force $oldRepoSlash" } }
    $aBranchDelete = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'git branch -D task/old' } }
    $aBranchDeleteWithRepo = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = "git -C $repoSlash branch -D task/old" } }
    $aBranchDeleteMainWithRepo = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = "git -C $repoSlash branch -D main" } }
    $aWorktreeRemove = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = "git worktree remove $oldRepoSlash" } }
    $aCompoundCleanup = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'git branch -D task/old; git branch -D main' } }
    $aBranchDeleteVariable = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'git branch -D $TARGET' } }
    $aWorktreeRemoveVariable = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'git worktree remove $TARGET' } }
    $aBranchDeleteBacktick = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'git branch -D `task/old`' } }
    $aBranchDeleteGlob = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'git branch -D task/*' } }
    $aWorktreeRemoveGlob = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'git worktree remove ../old*' } }
    $aBranchDeleteQuote = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'git branch -D ma""in' } }
    $aBranchDeleteBackslash = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'git branch -D m\ain' } }
    $aBranchDeleteBraces = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'git branch -D m{ain}' } }
    $aWorktreeRemoveQuote = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'git worktree remove ma""in' } }
    $aWorktreeRemoveBackslash = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'git worktree remove m\ain' } }
    $aBranchDeleteAmp = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'git branch -D task/old & echo x' } }
    $aBranchDeletePipe = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'A'; tool_input = @{ command = 'git branch -D task/old | echo x' } }
    $hBranchDelete = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'H'; tool_input = @{ command = 'git branch -D task/old' } }
    $foreignBranchDelete = [pscustomobject]@{ tool_name = 'Bash'; session_id = 'X'; tool_input = @{ command = 'git branch -D task/old' } }
    Check ($null -ne (Assert-PreToolUse $aBranchDeleteMain $repo $participants)) 'A branch delete main запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDeleteTask $repo $participants)) 'A branch delete task запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDeleteLongMain $repo $participants)) 'A branch --delete main запрещён'
    Check ($null -ne (Assert-PreToolUse $hBranchDeleteLongMain $repo $participants)) 'H branch --delete main запрещён'
    Check ($null -ne (Assert-PreToolUse $nBranchDeleteLongMain $repo $participants)) 'N branch --delete main запрещён'
    Check ($null -ne (Assert-PreToolUse $aAbsBranchDeleteMain $repo $participants)) 'A absolute git branch main запрещён'
    Check ($null -ne (Assert-PreToolUse $hAbsBranchDeleteMain $repo $participants)) 'H absolute git branch main запрещён'
    Check ($null -ne (Assert-PreToolUse $nAbsBranchDeleteMain $repo $participants)) 'N absolute git branch main запрещён'
    Check ($null -ne (Assert-PreToolUse $aSpaceExeBranchDeleteMain $repo $participants)) 'A space executable path main запрещён'
    Check ($null -ne (Assert-PreToolUse $aAbsBranchDeleteOld $repo $participants)) 'A absolute git branch old до terminal gate запрещён'
    Check ($null -ne (Assert-PreToolUse $aWorktreeRemoveMain $repo $participants)) 'A worktree remove main запрещён'
    Check ($null -ne (Assert-PreToolUse $aWorktreeRemoveTask $repo $participants)) 'A worktree remove task запрещён'
    Check ($null -ne (Assert-PreToolUse $aWorktreeRemoveMainForce $repo $participants)) 'A worktree remove --force main запрещён'
    Check ($null -ne (Assert-PreToolUse $aWorktreeRemoveTaskForce $repo $participants)) 'A worktree remove --force task запрещён'
    Check ($null -ne (Assert-PreToolUse $aWorktreeRemoveForceOld $repo $participants)) 'A worktree remove --force old до terminal gate запрещён'
    Check ($null -ne (Assert-PreToolUse $hWorktreeRemoveForceOld $repo $participants)) 'H worktree remove --force old запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDelete $repo $participants)) 'A branch cleanup до terminal gate запрещён'
    Check ($null -ne (Assert-PreToolUse $aWorktreeRemove $repo $participants)) 'A worktree cleanup до terminal gate запрещён'
    Check ($null -ne (Assert-PreToolUse $aCompoundCleanup $repo $participants)) 'A compound cleanup запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDeleteVariable $repo $participants)) 'A branch variable target запрещён'
    Check ($null -ne (Assert-PreToolUse $aWorktreeRemoveVariable $repo $participants)) 'A worktree variable target запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDeleteBacktick $repo $participants)) 'A branch backtick target запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDeleteGlob $repo $participants)) 'A branch glob target запрещён'
    Check ($null -ne (Assert-PreToolUse $aWorktreeRemoveGlob $repo $participants)) 'A worktree glob target запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDeleteQuote $repo $participants)) 'A branch quote target запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDeleteBackslash $repo $participants)) 'A branch backslash target запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDeleteBraces $repo $participants)) 'A branch brace target запрещён'
    Check ($null -ne (Assert-PreToolUse $aWorktreeRemoveQuote $repo $participants)) 'A worktree quote target запрещён'
    Check ($null -ne (Assert-PreToolUse $aWorktreeRemoveBackslash $repo $participants)) 'A worktree backslash target запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDeleteAmp $repo $participants)) 'A branch single & запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDeletePipe $repo $participants)) 'A branch single | запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDeleteMainWithRepo $repo $participants)) 'A branch -C main запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDeleteWithRepo $repo $participants)) 'A branch -C old до terminal gate запрещён'
    Check ($null -ne (Assert-PreToolUse $hBranchDelete $repo $participants)) 'H branch cleanup запрещён'
    Check ($null -ne (Assert-PreToolUse $foreignBranchDelete $repo $participants)) 'FOREIGN branch cleanup запрещён'
    $state.tasks.T1.gate = 'MERGED'
    $state | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $repo 'docs/workflow/state.json') -Encoding UTF8
    Check-GitDeniedForAllRoles $deniedGitInputs
    Check-GitDeniedForAllRoles $escapedGitGateInputs
    Check ($null -eq (Assert-PreToolUse $aPush $repo $participants)) 'A push после MERGED разрешён'
    Check ($null -eq (Assert-PreToolUse $aAbsPush $repo $participants)) 'A absolute git push после MERGED разрешён'
    Check ($null -eq (Assert-PreToolUse $aAbsExePush $repo $participants)) 'A absolute git.exe push после MERGED разрешён'
    Check ($null -eq (Assert-PreToolUse $aAbsExeMerge $repo $participants)) 'A absolute git.exe merge после MERGED разрешён'
    Check ($null -ne (Assert-PreToolUse $aAbsExeCommit $repo $participants)) 'A commit после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $hAbsExePush $repo $participants)) 'H absolute git.exe push после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $nAbsExePush $repo $participants)) 'N absolute git.exe push после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $foreignPush $repo $participants)) 'FOREIGN push после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $hMerge $repo $participants)) 'H merge после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $nMerge $repo $participants)) 'N merge после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $foreignMerge $repo $participants)) 'FOREIGN merge после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aSpaceExePush $repo $participants)) 'A space executable push после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDeleteMain $repo $participants)) 'A branch delete main после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDeleteTask $repo $participants)) 'A branch delete task после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDeleteLongMain $repo $participants)) 'A branch --delete main после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aAbsBranchDeleteMain $repo $participants)) 'A absolute git branch main после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aSpaceExeBranchDeleteMain $repo $participants)) 'A space executable path main после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aWorktreeRemoveMain $repo $participants)) 'A worktree remove main после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aWorktreeRemoveTask $repo $participants)) 'A worktree remove task после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aWorktreeRemoveMainForce $repo $participants)) 'A worktree remove --force main после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aWorktreeRemoveTaskForce $repo $participants)) 'A worktree remove --force task после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aCompoundCleanup $repo $participants)) 'A compound cleanup после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDeleteVariable $repo $participants)) 'A branch variable target после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aWorktreeRemoveVariable $repo $participants)) 'A worktree variable target после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDeleteBacktick $repo $participants)) 'A branch backtick target после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDeleteGlob $repo $participants)) 'A branch glob target после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aWorktreeRemoveGlob $repo $participants)) 'A worktree glob target после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDeleteQuote $repo $participants)) 'A branch quote target после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDeleteBackslash $repo $participants)) 'A branch backslash target после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDeleteBraces $repo $participants)) 'A branch brace target после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aWorktreeRemoveQuote $repo $participants)) 'A worktree quote target после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aWorktreeRemoveBackslash $repo $participants)) 'A worktree backslash target после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDeleteAmp $repo $participants)) 'A branch single & после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDeletePipe $repo $participants)) 'A branch single | после MERGED запрещён'
    Check ($null -ne (Assert-PreToolUse $aBranchDeleteMainWithRepo $repo $participants)) 'A branch -C main после MERGED запрещён'
    Check ($null -eq (Assert-PreToolUse $aBranchDelete $repo $participants)) 'A branch cleanup после MERGED разрешён'
    Check ($null -ne (Assert-PreToolUse $foreignBranchDelete $repo $participants)) 'FOREIGN branch cleanup после MERGED запрещён'
    Check ($null -eq (Assert-PreToolUse $aAbsBranchDeleteOld $repo $participants)) 'A absolute git branch old после MERGED разрешён'
    Check ($null -eq (Assert-PreToolUse $aAbsExeBranchDeleteOld $repo $participants)) 'A absolute git.exe branch old после MERGED разрешён'
    Check ($null -eq (Assert-PreToolUse $aBranchDeleteWithRepo $repo $participants)) 'A branch -C old после MERGED разрешён'
    Check ($null -eq (Assert-PreToolUse $aBranchDeleteLongOld $repo $participants)) 'A branch --delete old после MERGED разрешён'
    Check ($null -eq (Assert-PreToolUse $aWorktreeRemove $repo $participants)) 'A worktree cleanup после MERGED разрешён'
    Check ($null -eq (Assert-PreToolUse $aWorktreeRemoveForceOld $repo $participants)) 'A worktree remove --force old после MERGED разрешён'
    $state.tasks.T1.gate = 'ARCHIVED'
    $state | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $repo 'docs/workflow/state.json') -Encoding UTF8
    Check ($null -eq (Assert-PreToolUse $aWorktreeRemove $repo $participants)) 'A worktree cleanup после ARCHIVED разрешён'
    Check ($null -ne (Assert-PreToolUse $aPush $repo $participants)) 'A push после ARCHIVED запрещён'
    Check ($null -ne (Assert-PreToolUse $aAbsExeMerge $repo $participants)) 'A merge после ARCHIVED запрещён'
    Check ($null -ne (Assert-PreToolUse $aAbsExeCommit $repo $participants)) 'A commit после ARCHIVED запрещён'
    Remove-Item -LiteralPath $root -Recurse -Force
    Write-Output "Selftest: $script:passed проверок пройдено."
}

try {
    $repo = Get-Repo
    $participants = Get-Participants $repo
    if ($Mode -eq 'Selftest') {
        Invoke-Selftest
        exit 0
    }
    $event = Read-Event
    if ($null -eq $event) { exit 0 }
    if ($Mode -eq 'Context') {
        Write-Context $event $repo $participants
        exit 0
    }
    if ($Mode -eq 'Post') {
        Write-Audit $event $repo $participants
        exit 0
    }
    $errorMessage = Assert-PreToolUse $event $repo $participants
    if ($null -ne $errorMessage) {
        [Console]::Error.WriteLine($errorMessage)
        exit 2
    }
    exit 0
} catch {
    [Console]::Error.WriteLine("Workflow hook: $($_.Exception.Message)")
    exit 1
}
