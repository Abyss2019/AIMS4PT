param([Parameter(Mandatory)][string]$ReleaseRoot)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $ReleaseRoot
$root = (Get-Location).Path
$build = Join-Path $root 'build'
$dist = Join-Path $root 'dist'
$commit = '164171e83ef998fc663afa9dab7cec01dc652708'
$head = git -c "safe.directory=$($root.Replace('\','/'))" rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $head -ne $commit) { throw 'Unexpected release checkout.' }
$marker = Join-Path $build 'verified-release-0.2.1.json'
if (Test-Path -LiteralPath $marker) { Write-Host 'Verification already completed. See the publication window.'; return }
$mutex = [Threading.Mutex]::new($false, 'Local\AIMS4PTVerify021')
try { $locked = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $locked = $true }
if (-not $locked) { Write-Host 'Another recovery process is already running.'; return }
try {
    $env:PYTHONUTF8='1'
    $env:PYTHONIOENCODING='utf-8'
    $env:PYTHONNOUSERSITE='1'
    $win = 'AIMS4PT_cpx-0.2.1-Windows-x64-Setup'
    $mac = 'AIMS4PT_cpx-0.2.1-macOS-arm64'
    $exe = Join-Path $dist "$win.exe"
    $sum = Join-Path $dist "$win-SHA256.txt"
    $dmg = Join-Path $dist "$mac.dmg"
    $macSum = Join-Path $dist "$mac-SHA256.txt"
    $knownMac = '9bc90f0081fab68f70337a88632d1e316c10eb55f56ef1c899996756c886d6bd'
    if ((Get-FileHash -LiteralPath $dmg).Hash -ne $knownMac -or (Get-Content -LiteralPath $macSum -Raw).Trim().Split(' ')[0] -ne $knownMac) { throw 'macOS checksum mismatch.' }
    $iss = Join-Path $build 'installer\AIMS4PT_cpx.iss'
    $unpacker = Join-Path $build 'innounp\innounp.exe'
    $compiler = Join-Path $env:LOCALAPPDATA 'Programs\Inno Setup 6\ISCC.exe'
    if (!(Test-Path -LiteralPath $unpacker)) { throw 'Missing installer verification tool.' }
    while (Get-Process -Name ISCC -ErrorAction SilentlyContinue) {
        $size = (Get-Item -LiteralPath $exe -ErrorAction SilentlyContinue).Length
        Write-Host "Compiler still running; current output $size bytes. Waiting..."
        Start-Sleep 15
    }
    $needBuild = !(Test-Path -LiteralPath $exe)
    if (!$needBuild -and !(Test-Path -LiteralPath $sum)) {
        Write-Host 'Checking whether the existing installer completed before the connection was lost...'
        & $unpacker -t -b -q $exe
        $needBuild = $LASTEXITCODE -ne 0
    }
    if ($needBuild) {
        $scriptText = Get-Content -LiteralPath $iss -Raw
        $payload = [regex]::Match($scriptText, '(?m)^Source: "([^"]+)\\\*";').Groups[1].Value
        if (!$payload -or !(Test-Path -LiteralPath (Join-Path $payload 'python.exe')) -or !$scriptText.Contains($win)) { throw 'Release installer script or staged payload is missing.' }
        Write-Host "Resuming at the installer compilation step using $payload"
        & $compiler $iss
        if ($LASTEXITCODE) { throw "Installer compiler exited with $LASTEXITCODE." }
    }
    $winFiles = @(Get-Item -LiteralPath $exe) + @(Get-ChildItem -LiteralPath $dist -File -Filter "$win-*.bin")
    $sumLines = @($winFiles | ForEach-Object { '{0}  {1}' -f (Get-FileHash -LiteralPath $_.FullName).Hash,$_.Name })
    if (Test-Path -LiteralPath $sum) {
        if (Compare-Object -ReferenceObject @(Get-Content -LiteralPath $sum) -DifferenceObject $sumLines) { throw 'Windows checksum mismatch.' }
    } else { $sumLines | Set-Content -LiteralPath $sum -Encoding ASCII }
    $testRoot = Join-Path $env:TEMP ('A4v' + [guid]::NewGuid().ToString('N').Substring(0,6))
    New-Item -ItemType Directory -Path $testRoot | Out-Null
    Write-Host 'Extracting and checking the compiled installer...'
    & $unpacker -x -b -q "-d$testRoot" $exe
    if ($LASTEXITCODE) { throw 'Could not extract the compiled installer.' }
    $rt = (Get-ChildItem -LiteralPath $testRoot -Directory | Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'python.exe') } | Select-Object -First 1).FullName
    if (!$rt) { throw 'Missing extracted runtime.' }
    $py = Join-Path $rt 'python.exe'
    $env:CONDA_PREFIX = $rt
    $env:PATH = "$rt;$rt\Library\mingw-w64\bin;$rt\Library\usr\bin;$rt\Library\bin;$rt\Scripts;$env:PATH"
    & $py "$rt\Scripts\conda-unpack-script.py"
    if ($LASTEXITCODE) { throw 'Runtime relocation failed.' }
    & $py packaging/windows/runtime_smoke.py --expected-version 0.2.1 --expected-prefix $rt
    if ($LASTEXITCODE) { throw 'Runtime smoke check failed.' }
    & $py packaging/regression/cross_platform_regression.py
    if ($LASTEXITCODE) { throw 'Numerical regression failed.' }
    $listener=[Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback,0)
    $listener.Start()
    $port=$listener.LocalEndpoint.Port
    $listener.Stop()
    $url = "http://127.0.0.1:$port/"
    $server = Start-Process -WindowStyle Hidden -FilePath $py -ArgumentList @('-m','uvicorn','aims4pt_web.main:app','--host','127.0.0.1','--port',"$port") -WorkingDirectory $rt -PassThru -RedirectStandardError "$testRoot\server.err" -RedirectStandardOutput "$testRoot\server.out"
    try {
        $ready = $false
        for ($i=0; $i -lt 120 -and !$ready; $i++) {
            if ($server.HasExited) { throw "Web app exited. See $testRoot\server.err" }
            try { $ready = (Invoke-WebRequest -UseBasicParsing -Uri $url -TimeoutSec 2).StatusCode -eq 200 } catch {}
            if (!$ready) { Start-Sleep 1 }
        }
        if (!$ready) { throw 'Web app startup timed out.' }
        & $py packaging/regression/check_web_selection.py $url
        if ($LASTEXITCODE) { throw 'Model selection or Excel report check failed.' }
    } finally { if (!$server.HasExited) { $server.Kill(); $server.WaitForExit() } }
    $files = @($winFiles) + @(Get-Item -LiteralPath $sum,$dmg,$macSum)
    $assets = @($files | ForEach-Object { @{name=$_.Name; sha256=(Get-FileHash -LiteralPath $_.FullName).Hash.ToLowerInvariant()} })
    $tmp = "$marker.$PID.tmp"
    @{commit=$commit; assets=$assets} | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $tmp -Encoding UTF8
    if (!(Test-Path -LiteralPath $marker)) { [IO.File]::Move($tmp,$marker) }
    Write-Host 'Both installers verified. The existing publication window can proceed.'
} finally { $mutex.ReleaseMutex(); $mutex.Dispose() }
