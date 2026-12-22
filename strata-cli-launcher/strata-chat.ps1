# Strata Chat - Antigravity-style terminal for the headless model
$Host.UI.RawUI.WindowTitle = "Strata CLI"
$messages = @()
$temperature = 0.7
$script:voiceVolume = 100
$script:voiceMuted = $false
$script:voiceGender = "male"
$script:voiceBackend = "gguf"
$script:voiceOn = $true
$global:voiceJob = $null
$global:voiceFile = "$env:TEMP/strata-heard.txt"
$script:mode = "auto"
$workspace = "C:\AI-Workspace"
$historyFile = Join-Path $PSScriptRoot "strata-chat-history.txt"
$lastAnswer = ""
$sessionName = "Strata session"
$totalTokens = 0

$script:toolsOff = $false
$script:toolToggles = @{ get_time=$true; list_files=$true; read_file=$true; web_search=$true; web_fetch=$true; vision=$true; voice=$true }
$slashCommands = @(
    @{ Name = "/add-dir";    Desc = "Add a directory to the workspace" },
    @{ Name = "/agents";     Desc = "List model presets (agents)" },
    @{ Name = "/artifact";   Desc = "Open the workspace folder" },
    @{ Name = "/btw";        Desc = "Side question, not added to history" },
    @{ Name = "/changelog";  Desc = "Show Strata CLI changes" },
    @{ Name = "/clear";      Desc = "Clear conversation (alias /new)" },
    @{ Name = "/compact";    Desc = "Summarize conversation to free context" },
    @{ Name = "/config";     Desc = "Show settings (alias /settings)" },
    @{ Name = "/context";    Desc = "Context window usage" },
    @{ Name = "/copy";       Desc = "Copy last answer to clipboard" },
    @{ Name = "/diff";       Desc = "Git diff in workspace" },
    @{ Name = "/exit";       Desc = "Exit (alias /quit)" },
    @{ Name = "/fast";       Desc = "Fast mode: direct answers" },
    @{ Name = "/goal";       Desc = "Set a goal for the model" },
    @{ Name = "/grill-me";   Desc = "Model interviews you first" },
    @{ Name = "/help";       Desc = "Commands and shortcuts" },
    @{ Name = "/model";      Desc = "Show current model and presets" },
    @{ Name = "/monitor";    Desc = "Live speed and memory monitor" },
    @{ Name = "/open";       Desc = "Open a path" },
    @{ Name = "/planning";   Desc = "Planning mode: plan before acting" },
    @{ Name = "/rename";     Desc = "Rename this session" },
    @{ Name = "/resume";     Desc = "Show saved chat history" },
    @{ Name = "/rewind";     Desc = "Undo last exchange (alias /undo)" },
    @{ Name = "/save";       Desc = "Save chat to file" },
    @{ Name = "/status";     Desc = "Full model status" },
    @{ Name = "/tasks";      Desc = "Background model status" },
    @{ Name = "/temp";       Desc = "Set temperature, e.g. /temp 0.7" },
    @{ Name = "/usage";      Desc = "Token usage this session" },
    @{ Name = "/voice";      Desc = "Talk to the model, hear the answer" },
    @{ Name = "/voice-settings"; Desc = "Voice gender, volume, mute" },
    @{ Name = "/voice-male"; Desc = "Male voice" },
    @{ Name = "/voice-female"; Desc = "Female voice" },
    @{ Name = "/voice-gguf";   Desc = "Kokoro GGUF voice (am_adam/af_heart)" },
    @{ Name = "/voice-onnx";   Desc = "Kokoro ONNX voice (fallback)" },
    @{ Name = "/volume-up";  Desc = "Voice volume up" },
    @{ Name = "/volume-down"; Desc = "Voice volume down" },
    @{ Name = "/mute";       Desc = "Mute voice answers" },
    @{ Name = "/unmute";     Desc = "Unmute voice answers" },
    @{ Name = "/hangup";     Desc = "End voice session" },
    @{ Name = "/voice-on";   Desc = "Turn voice on" },
    @{ Name = "/voice-off";  Desc = "Turn voice off" }
    @{ Name = "/toggle"; Desc = "Tools/skills ON OFF menu" }
    @{ Name = "/all-off"; Desc = "ALL off, max tok/s" }
    @{ Name = "/all-on"; Desc = "ALL on" }
    @{ Name = "/tools-off"; Desc = "Tools off" }
    @{ Name = "/tools-on"; Desc = "Tools on" }
    @{ Name = "/image"; Desc = "Vision: /image path question" }
    @{ Name = "/tools";      Desc = "MCP tools + skills list" }
    @{ Name = "/skills";     Desc = "Skills list" }
)

function Get-ModelInfo {
    try {
        $m = (Invoke-RestMethod http://127.0.0.1:18500/v1/models -TimeoutSec 2).data[0]
        $script:modelId = $m.id
        $script:contextLength = $m.context_length
        $script:kind = if ($m.id -match "uncensored") { "Uncensored" } else { "Regular" }
        $script:serving = $true
    } catch {
        $script:modelId = "gemma4"
        $script:contextLength = 32768
        $script:kind = "Uncensored"
        $script:serving = $false
    }
}

function Get-ContextUsed {
    $chars = 0
    foreach ($msg in $messages) { $chars += $msg.content.Length }
    return [int]($chars / 4)
}

function Show-Header {
    Get-ModelInfo
    Clear-Host
    Write-Host ""
    Write-Host "   ___ _             _" -ForegroundColor Cyan
    Write-Host "  / __| |_ _ _ __ _| |_ __ _" -ForegroundColor Blue
    Write-Host "  \__ \  _| '_/ _`` |  _/ _`` |" -ForegroundColor Magenta
    Write-Host "  |___/\__|_| \__,_|\__\__,_|  C L I" -ForegroundColor Magenta
    Write-Host "  Qwen4-35B-A3B Compact  MTP on  vision" -ForegroundColor Cyan
    Write-Host ""
    $dot = if ($serving) { "*" } else { "o" }
    $dotColor = if ($serving) { "Green" } else { "Yellow" }
    Write-Host "  $dot " -ForegroundColor $dotColor -NoNewline
    Write-Host "Qwen4-35B-A3B ($kind)   " -ForegroundColor White -NoNewline
    Write-Host "$workspace   " -ForegroundColor DarkGray -NoNewline
    Write-Host "mode: ${script:mode}   " -ForegroundColor Cyan -NoNewline
    Write-Host "? shortcuts" -ForegroundColor DarkGray
    $used = Get-ContextUsed
    $pct = if ($contextLength -gt 0) { [math]::Round(100 * $used / $contextLength, 1) } else { 0 }
    $filled = [int](20 * $used / [math]::Max($contextLength, 1))
    $bar = ("#" * $filled) + ("-" * (20 - $filled))
    Write-Host "  context [$bar] $used / $contextLength tokens ($pct%)   temp $temperature   $sessionName" -ForegroundColor DarkGray
    $gpuLine = (nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>$null | Out-String).Trim(); $os2=Get-CimInstance Win32_OperatingSystem; Write-Host "  $gpuLine | RAM $([math]::Round(($os2.TotalVisibleMemorySize-$os2.FreePhysicalMemory)/1MB,1)) GB used" -ForegroundColor Cyan
    Write-Host "  Type / for commands, F2 voice on/off, ? shortcuts, exit to quit" -ForegroundColor DarkGray
    Write-Host "  --------------------------------------------------------" -ForegroundColor DarkGray
    Write-Host ""
}

function Show-SlashMenu($prefix) {
    Write-Host ""
    $menuMatches = $slashCommands | Where-Object { $_.Name -like "$prefix*" }
    $i = 1
    foreach ($cmd in $menuMatches) {
        Write-Host ("  {0,2}  {1,-14} {2}" -f $i, $cmd.Name, $cmd.Desc) -ForegroundColor White
        $i++
    }
    Write-Host ""
    return $menuMatches
}

function Send-Chat($text, $addToHistory) {
    $msgs = @(@{ role="system"; content="MCPs (7): Serena, ComfyUI, REA, Git, Context7, Filesystem, Sequential Thinking. Skills: 18 total (14 Superpowers + built-ins). Built-in tools: get_time, list_files, read_file, web_search, web_fetch. Always call get_time for time, never invent." })
    if (${script:mode} -eq "planning") {
        $msgs += @{ role = "system"; content = "Plan first: outline steps before acting, then answer." }
    } elseif (${script:mode} -eq "fast") {
        $msgs += @{ role = "system"; content = "Answer directly and briefly." }
    }
    if ($addToHistory) {
        $script:messages += @{ role = "user"; content = $text }
        $msgs += $script:messages
    } else {
        $msgs += @{ role = "user"; content = $text }
    }
    $body = @{
        model = $modelId
        messages = $msgs
        max_tokens = 1024
        temperature = $temperature
        tools = if ($script:toolsOff) { @() } else { @(
            @{ type="function"; function=@{ name="get_time"; description="Current date and time"; parameters=@{ type="object"; properties=@{} } } },
            @{ type="function"; function=@{ name="list_files"; description="List files in a folder"; parameters=@{ type="object"; properties=@{ path=@{type="string"} }; required=@("path") } } },
            @{ type="function"; function=@{ name="read_file, web_search, web_fetch"; description="Read a text file"; parameters=@{ type="object"; properties=@{ path=@{type="string"} }; required=@("path") } } }
        ) }
    } | ConvertTo-Json -Depth 8
        try {
        $reply = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:18500/v1/chat/completions -ContentType "application/json" -Body $body
        $answer = $reply.choices[0].message.content
        if ($reply.choices[0].message.tool_calls) {
            foreach ($tc in $reply.choices[0].message.tool_calls) {
                $a = $tc.function.arguments | ConvertFrom-Json
                $result = switch ($tc.function.name) {
                    "get_time" { Get-Date | Out-String }
                    "list_files" { Get-ChildItem $a.path -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Name | Out-String }
                    "read_file, web_search, web_fetch" { Get-Content $a.path -Raw -ErrorAction SilentlyContinue | Select-Object -First 1 }
                    default { "unknown tool" }
                }
                $msgs += @{ role="assistant"; content=""; tool_calls=$reply.choices[0].message.tool_calls }
                $msgs += @{ role="tool"; tool_call_id=$tc.id; content="$result" }
            }
            $body2 = @{ model=$modelId; messages=$msgs; max_tokens=1024; temperature=$temperature } | ConvertTo-Json -Depth 8
            $reply = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:18500/v1/chat/completions -ContentType "application/json" -Body $body2
            $answer = $reply.choices[0].message.content
        }
        if ($answer -match "<tool_call>") {
            $fn2 = [regex]::Match($answer,"function=(\w+)").Groups[1].Value
            $path2 = [regex]::Match($answer,"parameter=path>\s*([^<]+)").Groups[1].Value.Trim()
            $result = switch ($fn2) { "get_time" { Get-Date | Out-String } "list_files" { Get-ChildItem $path2 -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Name | Out-String } "read_file, web_search, web_fetch" { Get-Content $path2 -Raw -ErrorAction SilentlyContinue } default { "unknown" } }
            $msgs += @{ role="user"; content="Tool result: $result" }
            $body2 = @{ model=$modelId; messages=$msgs; max_tokens=1024; temperature=$temperature } | ConvertTo-Json -Depth 8
            $reply = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:18500/v1/chat/completions -ContentType "application/json" -Body $body2
            $answer = $reply.choices[0].message.content
        }
        $script:lastAnswer = $answer
        $script:totalTokens += $reply.usage.total_tokens
        if ($addToHistory) {
            $script:messages += @{ role = "assistant"; content = $answer }
        }
        Write-Host ""
        Write-Host "Qwen4:" -ForegroundColor Green
        Write-Host "  $answer"
        Write-Host "  $([math]::Round($reply.timings.predicted_per_second,1)) tok/s - prompt $([math]::Round($reply.timings.prompt_per_second,1)) tok/s - $($reply.usage.total_tokens) tokens - context $(Get-ContextUsed)/$contextLength" -ForegroundColor DarkGray
        Write-Host ""
    if ($global:voiceJob -and $answer -and -not $script:voiceMuted) {
        Speak-Answer $answer
    }
    } catch {
        Write-Host "   No answer - is the model serving? Start it from Strata launcher first." -ForegroundColor Red
        Write-Host ""
    }
}

function Show-Status {
    Get-ModelInfo
    Write-Host ""
    Write-Host "   Model status" -ForegroundColor Cyan
    Write-Host "   Name:        Qwen4-35B-A3B"
    Write-Host "   Server ID:   $modelId"
    Write-Host "   Type:        $kind"
    Write-Host "   Parameters:  35B total, 3B active per token (MoE)"
    Write-Host "   Context:     $contextLength tokens, $(Get-ContextUsed) used"
    Write-Host "   State:       $(if ($serving) { 'loaded' } else { 'not serving' })"
    Write-Host "   Server:      Strata, 127.0.0.1:18500, no API key"
    Write-Host "   Mode:        ${script:mode}   Temperature: $temperature"
    Write-Host "   Workspace:   $workspace"
    try {
        $raw = (nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>$null | Out-String).Trim()
        $parts = $raw -split ",\s*"
        $gpu = if ($parts.Count -ge 5) { "$($parts[0]), VRAM $($parts[1])/$($parts[2]) MiB, $($parts[3])C, $($parts[4])% util" } else { $raw }
        if ($gpu) { Write-Host "   GPU:         $gpu" }
    } catch {}
    Write-Host ""
}


function Read-ChatInput {
    $buffer = ""
    $drawnMenu = 0
    $selected = 0
    $esc = [char]27
    while ($true) {
        if ($drawnMenu -gt 0) {
            for ($i = 0; $i -lt $drawnMenu; $i++) {
                [Console]::Write("$esc[2K$esc[1A")
            }
            [Console]::Write("$esc[2K`r")
            $drawnMenu = 0
        } else {
            [Console]::Write("$esc[2K`r")
        }
        [Console]::Write("> You $buffer")
        $menuMatches = @()
        if ($buffer -match "^/[a-z-]*$") {
            $menuMatches = @($slashCommands | Where-Object { $_.Name -like "$buffer*" })
            if ($selected -ge $menuMatches.Count) { $selected = [Math]::Max($menuMatches.Count - 1, 0) }
            $windowSize = 10
            $startAt = [Math]::Max(0, [Math]::Min($selected - 4, $menuMatches.Count - $windowSize))
            if ($menuMatches.Count -le $windowSize) { $startAt = 0 }
            $shown = 0
            for ($idx = $startAt; $idx -lt $menuMatches.Count -and $shown -lt $windowSize; $idx++) {
                $cmd = $menuMatches[$idx]
                $marker = if ($idx -eq $selected) { ">" } else { " " }
                [Console]::WriteLine()
                [Console]::Write(("  {0} {1,-14} {2}" -f $marker, $cmd.Name, $cmd.Desc))
                $shown++
            }
            if ($menuMatches.Count -gt $windowSize) {
                [Console]::WriteLine()
                [Console]::Write("    $($selected + 1)/$($menuMatches.Count) - up/down arrows scroll, Tab or Enter selects")
                $shown++
            }
            $drawnMenu = $shown
        }
        while (-not [Console]::KeyAvailable) {
            if ($global:voiceJob -and (Test-Path $global:voiceFile)) {
                $heardLine = (Get-Content $global:voiceFile -Raw -ErrorAction SilentlyContinue)
                if ($heardLine -and $heardLine.Trim()) {
                    Remove-Item $global:voiceFile -Force -ErrorAction SilentlyContinue
                    [Console]::WriteLine()
                    return "VOICE: $($heardLine.Trim())"
                }
            }
            Start-Sleep -Milliseconds 200
        }
        $key = [Console]::ReadKey($true)
        if ($key.Key -eq "F2") { [Console]::WriteLine(); if ($global:voiceJob) { Stop-Job $global:voiceJob -ErrorAction SilentlyContinue; Remove-Job $global:voiceJob -Force -ErrorAction SilentlyContinue; $global:voiceJob = $null; Write-Host "   Voice off." -ForegroundColor Cyan; continue } else { return "/voice" } }
        if ($key.Key -eq "Escape" -and $global:voiceJob) {
            Stop-Job $global:voiceJob -ErrorAction SilentlyContinue; Remove-Job $global:voiceJob -Force -ErrorAction SilentlyContinue; $global:voiceJob = $null
            Write-Host "`n   Voice off." -ForegroundColor Cyan
            continue
        }
        switch ($key.Key) {
            "Enter" {
                if ($menuMatches.Count -gt 0 -and $buffer -match "^/[a-z-]*$" -and -not ($slashCommands.Name -contains $buffer)) {
                    $buffer = $menuMatches[$selected].Name
                }
                if ($drawnMenu -gt 0) {
                    for ($i = 0; $i -lt $drawnMenu; $i++) {
                        [Console]::Write("$esc[2K$esc[1A")
                    }
                    [Console]::Write("$esc[2K`r> You $buffer")
                }
                [Console]::WriteLine()
                return $buffer
            }
            "Backspace" {
                if ($buffer.Length -gt 0) { $buffer = $buffer.Substring(0, $buffer.Length - 1) }
                $selected = 0
            }
            "Tab" {
                if ($key.Modifiers -band [ConsoleModifiers]::Shift) {
                    $script:mode = switch ($script:mode) {
                        "auto" { "planning" }
                        "planning" { "fast" }
                        default { "auto" }
                    }
                    $buffer = "/mode-$script:mode"
                    if ($drawnMenu -gt 0) {
                        for ($i = 0; $i -lt $drawnMenu; $i++) {
                            [Console]::Write("$esc[2K$esc[1A")
                        }
                    }
                    [Console]::Write("$esc[2K`r")
                    return $buffer
                }
                if ($menuMatches.Count -ge 1) { $buffer = $menuMatches[$selected].Name + " " }
                $selected = 0
            }
            "UpArrow" {
                if ($selected -gt 0) { $selected-- }
            }
            "DownArrow" {
                $limit = if ($buffer -eq "?") { 5 } else { $menuMatches.Count - 1 }
                if ($selected -lt $limit) { $selected++ }
            }
            "Escape" { $buffer = ""; $selected = 0; Clear-Host; Show-Header; [Console]::Write("> You ") }
            "LeftArrow" {}
            "RightArrow" {}
            default {
                if ($key.KeyChar -eq "?" -and $buffer -eq "") {
                    [Console]::WriteLine()
                    return "?"
                }
                if ($key.KeyChar -and -not [char]::IsControl($key.KeyChar)) {
                    $buffer += $key.KeyChar
                    $selected = 0
                }
            }
        }
    }
}


function Show-HelpOverlay {
    $tab = 2
    $sel = 0
    $shortcuts = @(
        @("/", "Open slash commands"),
        @("\ + enter", "Insert newline fallback"),
        @("alt+enter, ctrl+j, shift+enter", "Insert newline"),
        @("alt+j", "Manage subagent"),
        @("alt+m", "Send with opposite Queued Messages setting"),
        @("alt+v, ctrl+v", "Paste image/video"),
        @("ctrl+_, ctrl+shift+-", "Undo"),
        @("ctrl+c, esc", "Go back / dismiss"),
        @("ctrl+d", "Exit"),
        @("ctrl+end", "Go to bottom"),
        @("ctrl+g", "Open prompt in `$EDITOR"),
        @("ctrl+home", "Go to top"),
        @("ctrl+k", "Approve subagent fast"),
        @("ctrl+l", "Clear CLI screen"),
        @("ctrl+o", "Toggle trajectory view"),
        @("ctrl+r", "Review artifact"),
        @("ctrl+shift+z", "Redo"),
        @("ctrl+y", "Yank (paste from kill ring)"),
        @("shift+tab", "Switch agent modes"),
        @("tab", "Complete command / cycle view"),
        @("enter", "Send message / select"),
        @("up/down", "Navigate menu"),
        @("left/right", "Switch view"),
        @("esc", "Close overlay"),
        @("?", "Open shortcuts"),
        @("ctrl+a", "Go to line start"),
        @("ctrl+e", "Go to line end")
    )
    while ($true) {
        Clear-Host
        $tabs = @("general", "commands", "shortcuts")
        Write-Host "Strata CLI   " -ForegroundColor Cyan -NoNewline
        for ($i = 0; $i -lt 3; $i++) {
            if ($i -eq $tab) { Write-Host "[$($tabs[$i])]  " -ForegroundColor White -NoNewline }
            else { Write-Host "$($tabs[$i])  " -ForegroundColor DarkGray -NoNewline }
        }
        Write-Host "(left/right or tab to cycle)" -ForegroundColor DarkGray
        if ($tab -eq 0) {
            Write-Host "General" -ForegroundColor Cyan
            Write-Host "  Model: $modelId"
            Write-Host "  Workspace: $workspace"
            Write-Host "  Mode: ${script:mode}   Temperature: $temperature"
            Write-Host "  Press Shift+Tab to switch agent modes, or change Agent Mode in /config."
            Write-Host "  Type / for commands, F2 voice on/off, ? shortcuts, exit to quit."
        } elseif ($tab -eq 1) {
            Write-Host "Available Commands" -ForegroundColor Cyan
            $windowSize = 18
            $startAt = [Math]::Max(0, [Math]::Min($sel - 8, $slashCommands.Count - $windowSize))
            if ($slashCommands.Count -le $windowSize) { $startAt = 0 }
            for ($idx = $startAt; $idx -lt $slashCommands.Count -and $idx -lt $startAt + $windowSize; $idx++) {
                $marker = if ($idx -eq $sel) { ">" } else { " " }
                Write-Host ("{0} {1,-14} {2}" -f $marker, $slashCommands[$idx].Name, $slashCommands[$idx].Desc)
            }
            Write-Host "[$($startAt + 1)-$([Math]::Min($startAt + $windowSize, $slashCommands.Count)) of $($slashCommands.Count) items]" -ForegroundColor DarkGray
        } else {
            Write-Host "Keyboard Shortcuts" -ForegroundColor Cyan
            Write-Host "  /keybindings to customize" -ForegroundColor DarkGray
            $windowSize = 18
            $startAt = [Math]::Max(0, [Math]::Min($sel - 8, $shortcuts.Count - $windowSize))
            if ($shortcuts.Count -le $windowSize) { $startAt = 0 }
            for ($idx = $startAt; $idx -lt $shortcuts.Count -and $idx -lt $startAt + $windowSize; $idx++) {
                $marker = if ($idx -eq $sel) { ">" } else { " " }
                Write-Host ("{0} {1,-34} {2}" -f $marker, $shortcuts[$idx][0], $shortcuts[$idx][1])
            }
            Write-Host "[$($startAt + 1)-$([Math]::Min($startAt + $windowSize, $shortcuts.Count)) of $($shortcuts.Count) items]" -ForegroundColor DarkGray
        }
        Write-Host ""
        Write-Host "Keyboard: up/down Navigate   left/right Switch View   esc Close" -ForegroundColor DarkGray
        $key = [Console]::ReadKey($true)
        $count = if ($tab -eq 1) { $slashCommands.Count } elseif ($tab -eq 2) { $shortcuts.Count } else { 1 }
        switch ($key.Key) {
            "Escape" { Clear-Host; Show-Header; return $null }
            "LeftArrow" { $tab = ($tab + 2) % 3; $sel = 0 }
            "RightArrow" { $tab = ($tab + 1) % 3; $sel = 0 }
            "Tab" { $tab = ($tab + 1) % 3; $sel = 0 }
            "UpArrow" { if ($sel -gt 0) { $sel-- } }
            "DownArrow" { if ($sel -lt $count - 1) { $sel++ } }
            "Enter" {
                if ($tab -eq 1) {
                    Clear-Host; Show-Header
                    return $slashCommands[$sel].Name
                }
            }
        }
    }
}



function Speak-Answer($text) {
    if ($script:voiceMuted -or -not $text) { return }
    $kokoroDir = "C:/Program Files/Kokoro"
    $answerWav = "$kokoroDir/answer.wav"
    $errorLog = "$env:TEMP/strata-kokoro-error.log"
    if (-not (Test-Path "$kokoroDir/kokoro-v1.0.onnx")) {
        Write-Host "   Kokoro model not found in $kokoroDir - answer shown above, not spoken." -ForegroundColor Yellow
        return
    }
    # Never replay a stale answer.wav if Kokoro fails.
    Remove-Item $answerWav -Force -ErrorAction SilentlyContinue
    $started = Get-Date
    $ggufExe = "C:/Program Files/KokoroGGUF/llama-voice-cli.exe"
    $ggufModel = "C:/Program Files/KokoroGGUF/kokoro-82m-q8_0.gguf"
    if ($script:voiceBackend -eq "gguf" -and (Test-Path $ggufExe) -and (Test-Path $ggufModel)) {
        $ggufVoice = if ($script:voiceGender -eq "female") { "af_heart" } else { "am_adam" }
        & $ggufExe --kokoro $ggufModel --voice $ggufVoice --text $text --out $answerWav 2> $errorLog | Out-Null
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $answerWav)) {
            Write-Host "   GGUF voice failed - falling back to ONNX." -ForegroundColor Yellow
            $python = (Get-Content "$kokoroDir/python-path.txt" -Raw).Trim()
            & $python "$kokoroDir/kokoro-speak.py" $text $script:voiceGender 2> $errorLog | Out-Null
        }
    } else {
        $python = (Get-Content "$kokoroDir/python-path.txt" -Raw).Trim()
        & $python "$kokoroDir/kokoro-speak.py" $text $script:voiceGender 2> $errorLog | Out-Null
    }
    $wavItem = Get-Item $answerWav -ErrorAction SilentlyContinue
    if ($LASTEXITCODE -ne 0 -or -not $wavItem -or $wavItem.LastWriteTime -lt $started.AddSeconds(-2)) {
        Write-Host "   Kokoro voice failed - answer shown above, not spoken. Error log: $errorLog" -ForegroundColor Yellow
        return
    }
    $player = New-Object System.Media.SoundPlayer $answerWav
    $player.Play()
    $durSec = [Math]::Max(2, ($wavItem.Length - 44) / 48000)
    $waited = 0
    Write-Host "   Speaking... Esc stops voice" -ForegroundColor DarkGray
    while ($waited -lt $durSec) {
        if ([Console]::KeyAvailable -and [Console]::ReadKey($true).Key -eq "Escape") { $player.Stop(); Write-Host "   Voice stopped." -ForegroundColor Cyan; break }
        Start-Sleep -Milliseconds 200; $waited += 0.2
    }
}


Show-Header


while ($true) {
    Write-Host "Press Shift+Tab to switch agent modes, or change Agent Mode in /config." -ForegroundColor DarkGray
    Write-Host "--------------------------------------------------------------------------------" -ForegroundColor DarkGray
    $inputText = Read-ChatInput
    Write-Host "--------------------------------------------------------------------------------" -ForegroundColor DarkGray
    if ([string]::IsNullOrWhiteSpace($inputText)) { continue }
    $inputText = $inputText.Trim()
    if ($inputText -match "^VOICE: (.+)$") { $inputText = $Matches[1]; Write-Host "> You (voice) $inputText" -ForegroundColor Yellow }
    if ($inputText -eq "exit" -or $inputText -eq "quit" -or $inputText -eq "/exit" -or $inputText -eq "/quit") { break }
    if ($inputText -eq "?" -or $inputText -eq "? shortcuts" -or $inputText -eq "/shortcuts" -or $inputText -eq "/help") {
        $action = Show-HelpOverlay
        if ($action) { $inputText = $action } else { continue }
    }
    if ($false) {
        Write-Host "   Shortcuts" -ForegroundColor Cyan
        Write-Host "   /        command menu (arrows scroll, Enter selects)"
        Write-Host "   ?        this shortcuts list"
        Write-Host "   /status  full model status"
        Write-Host "   /context context usage"
        Write-Host "   /clear   new conversation"
        Write-Host "   /copy    copy last answer"
        Write-Host "   Tab      complete command"
        Write-Host "   exit     quit"
        continue
    }
    if ($inputText -match "^/mode-(auto|planning|fast)$") {
        $script:mode = $Matches[1]
        Show-Header
        continue
    }
    if ($inputText -match "^/[a-z-]*$" -and -not ($slashCommands.Name -contains $inputText)) {
        $menuMatches = @($slashCommands | Where-Object { $_.Name -like "$inputText*" })
        if ($menuMatches.Count -eq 1) { $inputText = $menuMatches[0].Name }
        else {
            Write-Host "   Keep typing to narrow it down, Tab completes." -ForegroundColor DarkGray
            continue
        }
    }

    $handled = $false
    switch -Regex ($inputText) {
        "^/status$" { Show-Status; $handled = $true }
        "^/toggle$" { $names=@("Serena","ComfyUI","REA","Git","Context7","Filesystem","SequentialThinking","brainstorming","dispatching-parallel-agents","executing-plans","finishing-a-development-branch","receiving-code-review","requesting-code-review","subagent-driven-development","systematic-debugging","test-driven-development","using-git-worktrees","using-superpowers","verification-before-completion","writing-plans","writing-skills","list_files","read_file","web_search","web_fetch","vision","voice"); foreach($n in $names){ if(-not $script:toolToggles.ContainsKey($n)){$script:toolToggles[$n]=$true} }; $sel=0; while($true){ Clear-Host; Write-Host "  Tools / Skills - Up/Down, Space toggle, Esc done" -ForegroundColor Cyan; for($i=0;$i -lt $names.Count;$i++){ $mark=if($i -eq $sel){">"}else{" "}; $state=if($script:toolToggles[$names[$i]]){"[ON] "}else{"[OFF]"}; Write-Host "  $mark $state $($names[$i])" }; $k=[Console]::ReadKey($true); if($k.Key -eq "Escape"){break}; if($k.Key -eq "UpArrow" -and $sel -gt 0){$sel--}; if($k.Key -eq "DownArrow" -and $sel -lt $names.Count-1){$sel++}; if($k.Key -eq "Spacebar" -or $k.Key -eq "Enter"){$script:toolToggles[$names[$sel]]=-not $script:toolToggles[$names[$sel]]} }; Show-Header; $handled=$true }
        "^/all-off$" { $script:toolsOff=$true; foreach($k in @($script:toolToggles.Keys)){$script:toolToggles[$k]=$false}; Write-Host "   ALL OFF - max tok/s" -ForegroundColor Cyan; $handled=$true }
        "^/all-on$" { $script:toolsOff=$false; foreach($k in @($script:toolToggles.Keys)){$script:toolToggles[$k]=$true}; Write-Host "   ALL ON" -ForegroundColor Cyan; $handled=$true }
        "^/tools-off$" { $script:toolsOff = $true; Write-Host "   Tools OFF - max tok/s" -ForegroundColor Cyan; $handled = $true }
        "^/tools-on$" { $script:toolsOff = $false
$script:toolToggles = @{ get_time=$true; list_files=$true; read_file=$true; web_search=$true; web_fetch=$true; vision=$true; voice=$true }; Write-Host "   Tools ON" -ForegroundColor Cyan; $handled = $true }
        "^/tools$|^/skills$" { Write-Host "   MCPs:" -ForegroundColor Cyan; @("Serena","ComfyUI","REA","Git","Context7","Filesystem","SequentialThinking") | ForEach-Object { Write-Host "   - $_" }; Write-Host "   Skills (14):" -ForegroundColor Cyan; @("brainstorming","dispatching-parallel-agents","executing-plans","finishing-a-development-branch","receiving-code-review","requesting-code-review","subagent-driven-development","systematic-debugging","test-driven-development","using-git-worktrees","using-superpowers","verification-before-completion","writing-plans","writing-skills") | ForEach-Object { Write-Host "   - $_" }; Write-Host "   Tools:" -ForegroundColor Cyan; @("list_files","read_file","web_search","web_fetch","vision","voice") | ForEach-Object { Write-Host "   - $_" }; $handled = $true }
        "^/image\s+(\S+)\s*(.*)$" { $b64=[Convert]::ToBase64String([IO.File]::ReadAllBytes($Matches[1])); $q=if($Matches[2]){$Matches[2]}else{"Describe this image"}; $body=@{model=$modelId;messages=@(@{role="user";content=@(@{type="text";text=$q},@{type="image_url";image_url=@{url="data:image/jpeg;base64,$b64"}})});max_tokens=1024}|ConvertTo-Json -Depth 8; $r=Invoke-RestMethod -Method Post -Uri http://127.0.0.1:18500/v1/chat/completions -ContentType "application/json" -Body $body; Write-Host $r.choices[0].message.content; $handled=$true }
        "^/keybindings$" { $a = Show-HelpOverlay; $handled = $true }
        "^/clear$|^/new$" { $messages = @(); Show-Header; $handled = $true }
        "^/context$" {
            $used = Get-ContextUsed
            Write-Host "   Context: $used / $contextLength tokens used, $($messages.Count) messages" -ForegroundColor DarkGray
            $handled = $true
        }
        "^/usage$|^/quota$" {
            Write-Host "   Session tokens: $totalTokens - local model, no quota, no cost" -ForegroundColor DarkGray
            $handled = $true
        }
        "^/config$|^/settings$" {
            Write-Host "   mode=${script:mode} temp=$temperature workspace=$workspace model=$modelId" -ForegroundColor DarkGray
            $handled = $true
        }
        "^/temp\s+([0-9.]+)$" {
            $temperature = [double]$Matches[1]
            Write-Host "   Temperature set to $temperature" -ForegroundColor DarkGray
            $handled = $true
        }
        "^/fast$" { $script:mode = "fast"; Show-Header; $handled = $true }
        "^/planning$" { $script:mode = "planning"; Show-Header; $handled = $true }
        "^/copy$" {
            if ($lastAnswer) { Set-Clipboard $lastAnswer; Write-Host "   Copied." -ForegroundColor DarkGray }
            $handled = $true
        }
        "^/save$" {
            $stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
            Add-Content $historyFile "`r`n===== $stamp $sessionName ====="
            foreach ($msg in $messages) { Add-Content $historyFile "$($msg.role): $($msg.content)" }
            Write-Host "   Saved to $historyFile" -ForegroundColor DarkGray
            $handled = $true
        }
        "^/resume$" {
            if (Test-Path $historyFile) { Get-Content $historyFile -Tail 40 }
            else { Write-Host "   No saved history yet. Use /save first." -ForegroundColor DarkGray }
            $handled = $true
        }
        "^/rewind$|^/undo$" {
            if ($messages.Count -ge 2) { $messages = $messages[0..($messages.Count - 3)] }
            Write-Host "   Last exchange removed." -ForegroundColor DarkGray
            $handled = $true
        }
        "^/compact$" {
            Send-Chat "Summarize our conversation so far in a short paragraph I can keep as context." $false
            if ($lastAnswer) { $messages = @(@{ role = "system"; content = "Summary so far: $lastAnswer" }) }
            Write-Host "   Context compacted." -ForegroundColor DarkGray
            $handled = $true
        }
        "^/btw\s+(.+)$" { Send-Chat $Matches[1] $false; $handled = $true }
        "^/goal\s+(.+)$" { Send-Chat "Goal: $($Matches[1]). Work toward it step by step and report progress." $true; $handled = $true }
        "^/grill-me\s*(.*)$" { Send-Chat "Interview me with questions to align on this before acting: $($Matches[1])" $true; $handled = $true }
        "^/add-dir\s+(.+)$" {
            $workspace = $Matches[1].Trim()
            Show-Header
            $handled = $true
        }
        "^/artifact$" { Start-Process explorer.exe $workspace; $handled = $true }
        "^/open\s+(.+)$" { Start-Process $Matches[1].Trim(); $handled = $true }
        "^/diff$" {
            Push-Location $workspace
            git diff 2>$null
            Pop-Location
            $handled = $true
        }
        "^/model$|^/agents$" {
            Show-Status
            strata launch --list-presets
            Write-Host "   Switch models from the Strata launcher." -ForegroundColor DarkGray
            $handled = $true
        }
        "^/monitor$|^/tasks$" {
            Start-Process powershell -ArgumentList "-NoExit", "-Command", "strata monitor --url http://127.0.0.1:18500"
            $handled = $true
        }
        "^/rename\s+(.+)$" {
            $sessionName = $Matches[1].Trim()
            $Host.UI.RawUI.WindowTitle = "Strata CLI - $sessionName"
            Show-Header
            $handled = $true
        }
        "^/voice$" {
            if ($global:voiceJob) { Write-Host "   Voice already on. Esc stops it." -ForegroundColor Cyan }
            else {
                Remove-Item $global:voiceFile -Force -ErrorAction SilentlyContinue
                $global:voiceJob = Start-Job -ScriptBlock {
                    param($outFile)
                    $mci = '[DllImport("winmm.dll")] public static extern int mciSendString(string cmd, System.Text.StringBuilder ret, int len, System.IntPtr hwnd);'
                    Add-Type -MemberDefinition $mci -Name WinMM2 -Namespace Voice
                    while ($true) {
                        $heardAll = ""; $silentChunks = 0
                        while ($true) {
                            $wav = "$env:TEMP/strata-voice.wav"
                            [void][Voice.WinMM2]::mciSendString("open new type waveaudio alias rec", $null, 0, [IntPtr]::Zero)
                            [void][Voice.WinMM2]::mciSendString("set rec bitspersample 16 channels 1 samplespersec 16000", $null, 0, [IntPtr]::Zero)
                            [void][Voice.WinMM2]::mciSendString("record rec", $null, 0, [IntPtr]::Zero)
                            Start-Sleep -Seconds 3
                            [void][Voice.WinMM2]::mciSendString("save rec $wav", $null, 0, [IntPtr]::Zero)
                            [void][Voice.WinMM2]::mciSendString("close rec", $null, 0, [IntPtr]::Zero)
                            $chunk = (& "C:/Program Files/Whisper/Release/whisper-cli.exe" -m "C:/Program Files/Whisper/ggml-small.en.bin" --vad --vad-threshold 0.3 -vm "C:/Users/Arin-Mn/AppData/Local/Programs/PolyStrata/ggml-silero-v6.2.0.bin" -f $wav -nt -np 2>$null | Out-String).Trim()
                            if ($chunk -and $chunk -notmatch "^\[.*\]$" -and $chunk -notmatch "^\(.*\)$") { $heardAll = ($heardAll + " " + $chunk).Trim(); $silentChunks = 0 }
                            elseif ($heardAll) { $silentChunks++; if ($silentChunks -ge 2) { break } }
                        }
                        if ($heardAll) { Set-Content $outFile $heardAll }
                        Start-Sleep -Milliseconds 500
                    }
                } -ArgumentList $global:voiceFile
                Write-Host "   Voice ON (background) - chat box stays, type/paste or talk, Esc stops voice" -ForegroundColor Cyan
            }
            $handled = $true
        }
        "^/voice-settings$" {
            Add-Type -AssemblyName System.Speech
            $options = @("Male voice", "Female voice", "Volume up", "Volume down", "Mute / unmute", "Test voice", "Hang up / back")
            $sel = 0
            $frame = 0
            while ($true) {
                Clear-Host
                $frame++
                Write-Host "   Voice settings   Gender: $script:voiceGender   Volume: $script:voiceVolume   Muted: $script:voiceMuted" -ForegroundColor Cyan
                Write-Host ""
                for ($i = 0; $i -lt $options.Count; $i++) {
                    if ($i -eq $sel) { Write-Host " > $($options[$i])" -ForegroundColor Green }
                    else { Write-Host "   $($options[$i])" -ForegroundColor DarkGray }
                }
                Write-Host ""
                Write-Host "   Up/Down or 1-7 select, Enter confirm, Esc back" -ForegroundColor DarkGray
                $key = [Console]::ReadKey($true)
                if ($key.KeyChar -match "[1-7]") { $sel = [int]::Parse($key.KeyChar) - 1; $key = [PSCustomObject]@{ Key = "Enter" } }
                if ($key.Key -eq "Escape") { break }
                elseif ($key.Key -eq "UpArrow") { $sel = ($sel - 1 + $options.Count) % $options.Count }
                elseif ($key.Key -eq "DownArrow") { $sel = ($sel + 1) % $options.Count }
                elseif ($key.Key -eq "Enter") {
                    switch ($sel) {
                        0 { $script:voiceGender = "male" }
                        1 { $script:voiceGender = "female" }
                        2 { $script:voiceVolume = [Math]::Min(100, $script:voiceVolume + 10) }
                        3 { $script:voiceVolume = [Math]::Max(0, $script:voiceVolume - 10) }
                        4 { $script:voiceMuted = -not $script:voiceMuted }
                        5 { $sp = New-Object System.Speech.Synthesis.SpeechSynthesizer; $sp.Volume = $script:voiceVolume; try { $sp.SelectVoiceByHints($(if ($script:voiceGender -eq "female") { [System.Speech.Synthesis.VoiceGender]::Female } else { [System.Speech.Synthesis.VoiceGender]::Male })) } catch {}; $sp.Speak("Hello Arin, I am Qwen4, your local model.") }
                        6 { break }
                    }
                    if ($sel -eq 6) { break }
                }
            }
            Show-Header
            $handled = $true
        }
        "^/voice-male$" { $script:voiceGender = "male"; Write-Host "   Voice: male" -ForegroundColor DarkGray; $handled = $true }
        "^/voice-female$" { $script:voiceGender = "female"; Write-Host "   Voice: female" -ForegroundColor DarkGray; $handled = $true }
        "^/voice-gguf$" { $script:voiceBackend = "gguf"; Write-Host "   Voice backend: GGUF" -ForegroundColor DarkGray; $handled = $true }
        "^/voice-onnx$" { $script:voiceBackend = "onnx"; Write-Host "   Voice backend: ONNX" -ForegroundColor DarkGray; $handled = $true }
        "^/volume-up$" { $script:voiceVolume = [Math]::Min(100, $script:voiceVolume + 10); Write-Host "   Volume: $script:voiceVolume" -ForegroundColor DarkGray; $handled = $true }
        "^/volume-down$" { $script:voiceVolume = [Math]::Max(0, $script:voiceVolume - 10); Write-Host "   Volume: $script:voiceVolume" -ForegroundColor DarkGray; $handled = $true }
        "^/mute$" { $script:voiceMuted = $true; Write-Host "   Voice muted." -ForegroundColor DarkGray; $handled = $true }
        "^/unmute$" { $script:voiceMuted = $false; Write-Host "   Voice unmuted." -ForegroundColor DarkGray; $handled = $true }
        "^/voice-on$" { $script:voiceOn = $true; $script:voiceMuted = $false; Show-Header; $handled = $true }
        "^/voice-off$" { $script:voiceOn = $false; $script:voiceMuted = $true; Show-Header; $handled = $true }
        "^/hangup$" { Write-Host "   Voice session ended." -ForegroundColor DarkGray; $handled = $true }
        "^/changelog$" {
            Write-Host "   Strata CLI: launcher + chat, dynamic presets, GPU line," -ForegroundColor DarkGray
            Write-Host "   /status, slash menu, context bar, modes, history save." -ForegroundColor DarkGray
            $handled = $true
        }
    }
    if ($handled) { continue }
    if ($inputText -match "^/") {
        Write-Host "   Unknown command. Type / to see the menu." -ForegroundColor Red
        continue
    }
    Send-Chat $inputText $true
}
