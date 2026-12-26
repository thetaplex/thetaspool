#Requires -Version 5.1
# Smoke test one ThetaSpool release tag on Windows (PowerShell 5.1 or 7).
#
# Usage: [$env:THETASPOOL_SMOKE_BIN='C:\path\thetaspool.exe';] scripts\smoke.ps1 -Tag TAG [-Model MODEL]
#   -Tag    release tag, e.g. v0.1.2 or v0.1.3-rc.1
#   -Model  model already on this machine (short name or path). Never downloaded.
#   THETASPOOL_SMOKE_BIN  env var: test this local thetaspool.exe instead of the TAG's
#           release. Copied in place of install.ps1 for install and the upgrade's
#           new step. TAG must be the version the local build reports (e.g. v0.1.2).
#
# Prints one PASS, FAIL or SKIP line per check, then a SUMMARY line.
# Exit 1 if any check fails, else 0. Never touches the user's own thetaspool
# or service: a service found already installed makes the service checks FAIL.
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^v\d+\.\d+\.\d+(-rc\.\d+)?$')]
    [string] $Tag,

    [string] $Model = ''
)

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

# Stderr lines ThetaSpool itself prints while `run` works (stderr-clean).
# Sources: the eprintln! calls reachable from `run` in src/main.rs.
$Allow = @(
    'error: ',                # src/main.rs:93 die(); only on a failed run
    'backend: ',              # src/main.rs:624, 629 open_model
    'trunk copy failed ',     # src/main.rs:590 open_model
    'trunk lock failed ',     # src/main.rs:592 open_model
    'trunk not kept in RAM',  # src/main.rs:595 open_model
    'loaded in ',             # src/main.rs:677 run
    'first token ',           # src/main.rs first_line, run
    'prefill ',               # src/main.rs:755 run
    'drafts accepted ',       # src/main.rs:747 run (only with MTP)
    'cuda: ',                 # src/cuda/mod.rs:354, 425 (builds with --features cuda)
    'vulkan: '                # src/vulkan/mod.rs:122, 612 (builds with --features vulkan)
)

$LocalBin = $env:THETASPOOL_SMOKE_BIN
if ($LocalBin -and -not (Test-Path -LiteralPath $LocalBin -PathType Leaf)) {
    [Console]::Error.WriteLine("error: THETASPOOL_SMOKE_BIN is not a file: $LocalBin")
    exit 2
}
if ($LocalBin) { Write-Output "NOTE using local binary $LocalBin" }
$Ver = $Tag.Substring(1)
# An rc build reports the final version (Cargo.toml is not changed for rc tags).
$BaseVer = $Ver -replace '-.*', ''
$Repo = 'https://github.com/thetaplex/thetaspool'
$Port = 8080
$Prompt = 'Explain SSD wear levelling in two sentences.'
$HostExe = (Get-Process -Id $PID).Path
$Work = Join-Path ([IO.Path]::GetTempPath()) ('thetaspool-smoke-' + [guid]::NewGuid().ToString('N'))
$BinDir = Join-Path $Work 'bin'
$Bin = Join-Path $BinDir 'thetaspool.exe'
$script:ServiceOwned = $false
$script:Passed = 0
$script:Failed = 0
$script:Skipped = 0

function Write-Pass([string] $Name) {
    $script:Passed++
    Write-Output "PASS $Name"
}

function Write-Fail([string] $Name, [string] $Detail) {
    $script:Failed++
    Write-Output ("FAIL {0}: {1}" -f $Name, ($Detail -replace '\s*[\r\n]+\s*', ' '))
}

function Write-Skip([string] $Name, [string] $Reason) {
    $script:Skipped++
    Write-Output "SKIP ${Name}: $Reason"
}

function Add-Quotes([string] $Text) {
    return '"' + $Text + '"'
}

function Get-LastLine([string] $Text) {
    return (@($Text -split '\r?\n' | Where-Object { $_ -ne '' }) | Select-Object -Last 1)
}

# Runs a program with its output captured to files (no 2>&1, so native stderr is not an error).
function Invoke-Capture([string] $File, [string] $Arguments) {
    $outFile = [IO.Path]::GetTempFileName()
    $errFile = [IO.Path]::GetTempFileName()
    try {
        $p = Start-Process -FilePath $File -ArgumentList $Arguments -NoNewWindow -Wait -PassThru `
            -RedirectStandardOutput $outFile -RedirectStandardError $errFile
        return [pscustomobject]@{
            Code = $p.ExitCode
            Out  = [IO.File]::ReadAllText($outFile)
            Err  = [IO.File]::ReadAllText($errFile)
        }
    } finally {
        Remove-Item -LiteralPath $outFile, $errFile -Force -ErrorAction SilentlyContinue
    }
}

# Installs the TAG build into $BinDir: the local binary when set, else install.ps1.
function Install-Tag([string] $T) {
    if ($LocalBin) {
        New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
        # Copy to a temp name, then move: a running exe can be renamed away but not overwritten.
        $tmp = "$Bin.tmp.$PID"
        Copy-Item -LiteralPath $LocalBin -Destination $tmp -Force
        Move-Item -LiteralPath $tmp -Destination $Bin -Force
        return
    }
    Install-Release $T
}

# Installs release $T into $BinDir with the release's install.ps1. Throws on failure.
function Install-Release([string] $T) {
    $installer = Join-Path $Work ("install-$T.ps1")
    Invoke-WebRequest -UseBasicParsing -Uri "$Repo/releases/download/$T/install.ps1" -OutFile $installer
    $env:THETASPOOL_DOWNLOAD_URL = "$Repo/releases/download/$T"
    $env:THETASPOOL_INSTALL_DIR = $BinDir
    try {
        $r = Invoke-Capture $HostExe ('-NoProfile -ExecutionPolicy Bypass -File ' + (Add-Quotes $installer))
    } finally {
        Remove-Item Env:\THETASPOOL_DOWNLOAD_URL, Env:\THETASPOOL_INSTALL_DIR -ErrorAction SilentlyContinue
    }
    if ($r.Code -ne 0) {
        throw ("install.ps1 for $T exited " + $r.Code + ': ' + (Get-LastLine ($r.Err + $r.Out)))
    }
    if (-not (Test-Path -LiteralPath $Bin)) { throw "no $Bin after install" }
}

function Get-ServiceStatus {
    return Invoke-Capture $Bin 'service status'
}

function Test-ServiceInstalled {
    return ((Get-ServiceStatus).Out -match '(?m)^installed: yes')
}

function Test-ServiceRunning {
    $s = (Get-ServiceStatus).Out
    return (($s -match '(?m)^state: running') -and ($s -match '(?m)^health: ok'))
}

# Polls up to 120 s for running and healthy.
function Wait-Running {
    for ($i = 0; $i -lt 60; $i++) {
        if (Test-ServiceRunning) { return $true }
        Start-Sleep -Seconds 2
    }
    return $false
}

# One short chat completion; throws on HTTP error. Sets $script:ChatRaw to the raw
# response. gpt-oss reasons before it answers, so the budget is 128 tokens.
function Test-ChatReply {
    $body = '{"messages":[{"role":"user","content":"Say hello."}],"max_tokens":128}'
    $resp = Invoke-WebRequest -UseBasicParsing -Method Post -Uri "http://127.0.0.1:$Port/v1/chat/completions" `
        -ContentType 'application/json' -Body $body -TimeoutSec 120
    $script:ChatRaw = [string]$resp.Content
    $o = $script:ChatRaw | ConvertFrom-Json
    return ([string]$o.choices[0].message.content).Length -gt 0
}

# Stops and uninstalls the service, then checks it is gone. Returns '' on success, else the problem.
function Invoke-Teardown {
    try {
        [void](Invoke-Capture $Bin 'service stop')
        $u = Invoke-Capture $Bin 'service uninstall'
        if ($u.Code -ne 0) { return ('service uninstall failed: ' + (Get-LastLine ($u.Err + $u.Out))) }
        if (-not ((Get-ServiceStatus).Out -match '(?m)^not installed')) {
            return "status after uninstall is not 'not installed'"
        }
        $script:ServiceOwned = $false
        return ''
    } catch {
        return $_.Exception.Message
    }
}

# Runs the steps scriptblock, always tears the service down, then writes one line for $Name.
function Invoke-ServiceCase([string] $Name, [scriptblock] $Steps) {
    $why = ''
    try {
        & $Steps
    } catch {
        $why = $_.Exception.Message
    }
    $tear = Invoke-Teardown
    if ($why) { Write-Fail $Name $why }
    elseif ($tear) { Write-Fail $Name $tear }
    else { Write-Pass $Name }
}

# Newest final release older than $T, from the GitHub API. Empty if none.
function Get-PreviousRelease([string] $T) {
    $target = [version]($T.Substring(1) -replace '-.*', '')
    $rels = Invoke-RestMethod -Uri "https://api.github.com/repos/thetaplex/thetaspool/releases?per_page=100" `
        -Headers @{ Accept = 'application/vnd.github+json' }
    $cands = @($rels | Where-Object { -not $_.prerelease -and $_.tag_name -notmatch '-' -and $_.tag_name -ne $T } |
        ForEach-Object { [pscustomobject]@{ Tag = $_.tag_name; Ver = [version]$_.tag_name.Substring(1) } } |
        Where-Object { $_.Ver -lt $target })
    $best = $cands | Sort-Object -Property Ver -Descending | Select-Object -First 1
    if ($best) { return $best.Tag }
    return ''
}

# winget: validate and install the manifests of $Tag, run the installed binary, uninstall.
function Test-Winget {
    if ($LocalBin) {
        Write-Skip winget 'local binary'
        return
    }
    if (-not (Get-Command winget.exe -ErrorAction SilentlyContinue)) {
        Write-Skip winget 'winget is not installed'
        return
    }
    $list = Invoke-Capture 'winget.exe' 'list --id ThetaPlex.ThetaSpool --exact --accept-source-agreements --disable-interactivity'
    if ($list.Out -match 'ThetaPlex\.ThetaSpool') {
        Write-Skip winget 'ThetaPlex.ThetaSpool is already installed with winget; refusing to touch it'
        return
    }

    $sumsFile = Join-Path $Work 'SHA256SUMS'
    Invoke-WebRequest -UseBasicParsing -Uri "$Repo/releases/download/$Tag/SHA256SUMS" -OutFile $sumsFile
    $sums = @{}
    foreach ($line in [IO.File]::ReadAllText($sumsFile) -split '\r?\n') {
        if ($line -match '^\s*([0-9a-fA-F]{64})\s+(\S+)\s*$') {
            $sums[$Matches[2]] = $Matches[1].ToLowerInvariant()
        }
    }

    # Manifest templates: the files in packaging/winget/ of the repo. Keep this list in sync with that folder.
    $WingetTemplates = @(
        'ThetaPlex.ThetaSpool.yaml',
        'ThetaPlex.ThetaSpool.installer.yaml',
        'ThetaPlex.ThetaSpool.locale.en-US.yaml'
    )
    # From a repo checkout use its folder; a script copied alone fetches the templates of $Tag.
    $tplDir = Join-Path (Split-Path -Parent $PSScriptRoot) 'packaging\winget'
    if (-not (Test-Path -LiteralPath $tplDir -PathType Container)) {
        $tplDir = Join-Path $Work 'templates'
        New-Item -ItemType Directory -Force -Path $tplDir | Out-Null
        foreach ($name in $WingetTemplates) {
            $url = "https://raw.githubusercontent.com/thetaplex/thetaspool/$Tag/packaging/winget/$name"
            try {
                Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile (Join-Path $tplDir $name)
            } catch {
                Write-Fail winget "cannot download ${url}: $($_.Exception.Message)"
                return
            }
        }
    }
    $manDir = Join-Path $Work 'manifests'
    New-Item -ItemType Directory -Force -Path $manDir | Out-Null
    foreach ($name in $WingetTemplates) {
        $path = Join-Path $tplDir $name
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { Write-Fail winget "template missing: $path"; return }
        $text = [IO.File]::ReadAllText($path).Replace('@VERSION@', $Ver)
        foreach ($m in [regex]::Matches($text, '@SHA_([^@]+)@')) {
            $zip = 'thetaspool-' + $m.Groups[1].Value + '.zip'
            if (-not $sums.ContainsKey($zip)) { Write-Fail winget "SHA256SUMS has no $zip"; return }
            $text = $text.Replace($m.Value, $sums[$zip])
        }
        [IO.File]::WriteAllText((Join-Path $manDir $name), $text, (New-Object Text.UTF8Encoding $false))
    }

    $v = Invoke-Capture 'winget.exe' ('validate --manifest ' + (Add-Quotes $manDir))
    if ($v.Code -ne 0) { Write-Fail winget ('validate exited ' + $v.Code + ': ' + (Get-LastLine ($v.Out + $v.Err))); return }

    $i = Invoke-Capture 'winget.exe' ('install --manifest ' + (Add-Quotes $manDir) +
        ' --accept-package-agreements --accept-source-agreements --disable-interactivity')
    if ($i.Code -ne 0) {
        $text = $i.Out + $i.Err
        if ($text -match 'local ?manifest') {
            Write-Skip winget 'winget LocalManifestFiles setting is off; as admin run: winget settings --enable LocalManifestFiles'
        } else {
            Write-Fail winget ('install exited ' + $i.Code + ': ' + (Get-LastLine $text))
        }
        return
    }

    $problem = ''
    $link = Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Links\thetaspool.exe'
    try {
        if (-not (Test-Path -LiteralPath $link)) {
            $problem = "no winget link at $link"
        } else {
            $r = Invoke-Capture $link '--version'
            if (($r.Code -ne 0) -or ($r.Out.Trim() -ne "thetaspool $BaseVer")) {
                $problem = "winget link printed '$($r.Out.Trim())' (exit $($r.Code)), expected 'thetaspool $BaseVer'"
            }
        }
    } catch {
        $problem = $_.Exception.Message
    } finally {
        $u = Invoke-Capture 'winget.exe' 'uninstall --id ThetaPlex.ThetaSpool --exact --disable-interactivity'
        if ($u.Code -ne 0 -and -not $problem) {
            $problem = 'winget uninstall exited ' + $u.Code + ': ' + (Get-LastLine ($u.Out + $u.Err))
        }
    }
    if ($problem) { Write-Fail winget $problem } else { Write-Pass winget }
}

$SavedUserPath = [Environment]::GetEnvironmentVariable('Path', 'User')
New-Item -ItemType Directory -Force -Path $Work | Out-Null

try {
    # --- install -----------------------------------------------------------
    $installed = $false
    try {
        Install-Tag $Tag
        Write-Pass install
        $installed = $true
    } catch {
        Write-Fail install $_.Exception.Message
    }

    # --- version, help, list -----------------------------------------------
    if ($installed) {
        $v = Invoke-Capture $Bin '--version'
        if ($v.Code -ne 0) { Write-Fail version "exit $($v.Code)" }
        elseif ($v.Out.Trim() -eq "thetaspool $BaseVer") { Write-Pass version }
        else { Write-Fail version "expected 'thetaspool $BaseVer', got '$($v.Out.Trim())'" }

        $h = Invoke-Capture $Bin '--help'
        if ($h.Code -ne 0) { Write-Fail help "exit $($h.Code)" }
        elseif ($h.Out.StartsWith('usage:')) { Write-Pass help }
        else { Write-Fail help "stdout does not start with 'usage:'" }

        $l = Invoke-Capture $Bin 'list'
        if ($l.Code -eq 0) { Write-Pass list } else { Write-Fail list ("exit $($l.Code): " + (Get-LastLine $l.Err)) }
    } else {
        foreach ($c in 'version', 'help', 'list') { Write-Skip $c 'install failed' }
    }

    # --- run and stderr-clean ----------------------------------------------
    if (-not $installed) {
        Write-Skip run 'install failed'
        Write-Skip stderr-clean 'install failed'
    } elseif (-not $Model) {
        $cmd = "$Bin run MODEL -p `"$Prompt`" -n 32"
        Write-Skip run "no -Model given; would run: $cmd"
        Write-Skip stderr-clean 'no -Model given'
    } else {
        $r = Invoke-Capture $Bin ('run ' + (Add-Quotes $Model) + ' -p ' + (Add-Quotes $Prompt) + ' -n 32')
        $runOk = $true
        if ($r.Code -ne 0) {
            Write-Fail run ("exit $($r.Code): " + (Get-LastLine $r.Err))
            $runOk = $false
        } elseif ($r.Out.Length -eq 0) {
            Write-Fail run 'stdout is empty'
            $runOk = $false
        } elseif (-not $r.Out.EndsWith([string][char]10)) {
            Write-Fail run 'stdout does not end with a line break'
            $runOk = $false
        } else {
            Write-Pass run
        }

        if (-not $runOk) {
            Write-Skip stderr-clean 'run failed'
        } else {
            $bad = @()
            foreach ($line in ($r.Err -split '\r?\n')) {
                if ($line -eq '') { continue }
                $ok = $false
                foreach ($p in $Allow) {
                    if ($line.StartsWith($p, [StringComparison]::Ordinal)) { $ok = $true; break }
                }
                if (-not $ok) { $bad += $line }
            }
            if ($bad.Count -eq 0) {
                Write-Pass stderr-clean
            } else {
                Write-Fail stderr-clean ("$($bad.Count) stderr line(s) not on the allowlist, shown below")
                foreach ($line in $bad) { Write-Output "    stderr: $line" }
            }
        }
    }

    # --- service -----------------------------------------------------------
    # Shared by service and upgrade: refuse when a service already exists.
    $refuse = $false
    if ($installed) {
        if (Test-ServiceInstalled) {
            Write-Fail service 'existing service installed, refusing to touch it'
            Write-Fail upgrade 'existing service installed, refusing to touch it'
            $refuse = $true
        }
    }

    if (-not $installed) {
        Write-Skip service 'install failed'
        Write-Skip upgrade 'install failed'
    } elseif ($refuse) {
        # already reported above
    } elseif (-not $Model) {
        Write-Skip service 'no -Model given'
        Write-Skip upgrade 'no -Model given'
    } else {
        $script:ServiceOwned = $true
        Invoke-ServiceCase service {
            $i = Invoke-Capture $Bin ('service install ' + (Add-Quotes $Model))
            if ($i.Code -ne 0) { throw ('service install failed: ' + (Get-LastLine ($i.Err + $i.Out))) }
            if (-not (Test-ServiceRunning)) {
                $s = Invoke-Capture $Bin 'service start'
                if ($s.Code -ne 0) { throw ('service start failed: ' + (Get-LastLine ($s.Err + $s.Out))) }
            }
            if (-not (Wait-Running)) { throw ('not running and healthy after 120 s: ' + ((Get-ServiceStatus).Out -replace '\s+', ' ')) }
            if (-not (Test-ChatReply)) {
                $raw = [string]$script:ChatRaw
                throw ("no non-empty content from POST http://127.0.0.1:$Port/v1/chat/completions: " + $raw.Substring(0, [Math]::Min(300, $raw.Length)))
            }
            $st = Invoke-Capture $Bin 'service stop'
            if ($st.Code -ne 0) { throw ('service stop failed: ' + (Get-LastLine ($st.Err + $st.Out))) }
        }

        # --- upgrade -------------------------------------------------------
        $prev = ''
        $prevError = ''
        try { $prev = Get-PreviousRelease $Tag } catch { $prevError = $_.Exception.Message }
        if ($prevError) {
            Write-Skip upgrade "cannot list releases: $prevError"
        } elseif (-not $prev) {
            Write-Skip upgrade "no previous final release found (none older than $Tag)"
        } else {
            $prevVer = $prev.Substring(1)
            $script:ServiceOwned = $true
            Invoke-ServiceCase upgrade {
                Install-Release $prev
                $pv = Invoke-Capture $Bin '--version'
                if ($pv.Out.Trim() -ne "thetaspool $prevVer") { throw "installed $prev reports '$($pv.Out.Trim())'" }
                $i = Invoke-Capture $Bin ('service install ' + (Add-Quotes $Model))
                if ($i.Code -ne 0) { throw ("service install of $prev failed: " + (Get-LastLine ($i.Err + $i.Out))) }
                if (-not (Wait-Running)) { throw "service did not run $prev within 120 s" }

                # Stop before replacing the binary, then start the new one.
                $st = Invoke-Capture $Bin 'service stop'
                if ($st.Code -ne 0) { throw ('service stop before the upgrade failed: ' + (Get-LastLine ($st.Err + $st.Out))) }
                Install-Tag $Tag
                $sa = Invoke-Capture $Bin 'service start'
                if ($sa.Code -ne 0) { throw ('service start after the upgrade failed: ' + (Get-LastLine ($sa.Err + $sa.Out))) }
                if (-not (Wait-Running)) { throw "service did not run $Tag within 120 s" }
                $tv = Invoke-Capture $Bin '--version'
                if ($tv.Out.Trim() -ne "thetaspool $BaseVer") { throw "installed binary reports '$($tv.Out.Trim())'" }

                $task = Get-ScheduledTask -TaskName 'ThetaSpool' -TaskPath '\ThetaPlex\' -ErrorAction Stop
                $action = @($task.Actions) | Select-Object -First 1
                $def = [string]$action.Execute + ' ' + [string]$action.Arguments
                $paths = @($Bin)
                try { $paths += (New-Object -ComObject Scripting.FileSystemObject).GetFile($Bin).Path } catch { }
                $hit = $false
                foreach ($p in $paths) {
                    if ($def.IndexOf($p, [StringComparison]::OrdinalIgnoreCase) -ge 0) { $hit = $true }
                }
                if (-not $hit) { throw "scheduled task does not run $Bin" }
                if ($def -match '[\\/]v?\d+\.\d+\.\d+') { throw 'scheduled task runs a file in a versioned folder' }
            }
        }
    }

    # --- winget --------------------------------------------------------------
    try {
        Test-Winget
    } catch {
        Write-Fail winget $_.Exception.Message
    }
} finally {
    if ($script:ServiceOwned) {
        $left = 'thetaspool binary is missing'
        if (Test-Path -LiteralPath $Bin) { $left = Invoke-Teardown }
        if ($left) {
            # Teardown failed: remove the scheduled task by hand.
            [void](Invoke-Capture 'schtasks.exe' '/End /TN "\ThetaPlex\ThetaSpool"')
            [void](Invoke-Capture 'schtasks.exe' '/Delete /TN "\ThetaPlex\ThetaSpool" /F')
            [Console]::Error.WriteLine("warning: $left; removed the scheduled task")
        }
    }
    if ([Environment]::GetEnvironmentVariable('Path', 'User') -ne $SavedUserPath) {
        # install.ps1 adds its install dir to the user PATH; put back what was there.
        [Environment]::SetEnvironmentVariable('Path', $SavedUserPath, 'User')
    }
    Remove-Item -LiteralPath $Work -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Output "SUMMARY $($script:Passed) passed, $($script:Failed) failed, $($script:Skipped) skipped"
if ($script:Failed -gt 0) { exit 1 }
exit 0
