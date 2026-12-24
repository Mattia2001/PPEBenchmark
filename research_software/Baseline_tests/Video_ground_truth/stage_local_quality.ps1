param(
    [Parameter(Mandatory = $true)][string]$ReplayRoot,
    [string]$Adb = 'C:\Users\matti\AppData\Local\Android\Sdk\platform-tools\adb.exe',
    [string]$Serial,
    [string]$RemoteDirectory = '/data/local/tmp/ppe_quality_replay',
    [int]$MaxFrames = 0,
    [switch]$Execute
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $ReplayRoot).Path
$manifest = Join-Path $root 'frames.csv'
$frames = Join-Path $root 'frames'
if (-not (Test-Path -LiteralPath $manifest -PathType Leaf)) { throw "Missing $manifest" }
if (-not (Test-Path -LiteralPath $frames -PathType Container)) { throw "Missing $frames" }
if (-not (Test-Path -LiteralPath $Adb -PathType Leaf)) { throw "Missing ADB: $Adb" }
$adbArgs = @()
if ($Serial) { $adbArgs += @('-s', $Serial) }
$remote = $RemoteDirectory
if ($remote -notmatch '^/data/local/tmp/[A-Za-z0-9_-]+$') {
    throw 'RemoteDirectory must be a named directory directly under /data/local/tmp'
}
& $Adb @adbArgs shell mkdir -p $remote
if ($LASTEXITCODE -ne 0) { throw 'ADB mkdir failed' }
& $Adb @adbArgs push $manifest "$remote/frames.csv"
if ($LASTEXITCODE -ne 0) { throw 'ADB manifest push failed' }
& $Adb @adbArgs push $frames "$remote/frames"
if ($LASTEXITCODE -ne 0) { throw 'ADB frame push failed' }
& $Adb @adbArgs shell chmod -R a+rX $remote
if ($LASTEXITCODE -ne 0) { throw 'ADB chmod failed' }
Write-Host "Staged replay at $remote. No inference has run."
if ($Execute) {
    $testArgs = @('shell', 'am', 'instrument', '-w', '-e', 'inputDir', $remote,
        '-e', 'class', 'it.polito.ppemobile.QualityReplayNpuTest#replayPreparedFrames')
    if ($MaxFrames -gt 0) { $testArgs += @('-e', 'maxFrames', "$MaxFrames") }
    $testArgs += 'it.polito.ppemobile.test/androidx.test.runner.AndroidJUnitRunner'
    $instrumentOutput = & $Adb @adbArgs @testArgs 2>&1
    $instrumentOutput | ForEach-Object { Write-Host $_ }
    if ($LASTEXITCODE -ne 0 -or
        ($instrumentOutput -join "`n") -notmatch 'OK \(1 test\)') {
        throw 'NPU replay instrumentation failed; inspect the output above'
    }
    Write-Host 'Pull the JSONL from Android/data/it.polito.ppemobile/files/quality_replay/'
}
