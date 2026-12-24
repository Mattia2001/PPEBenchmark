param(
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$adb = 'C:\Users\matti\AppData\Local\Android\Sdk\platform-tools\adb.exe'
$serial = 'NEPR4F0104'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$out = Join-Path $PSScriptRoot 'device_map_v1\predictions'
New-Item -ItemType Directory -Force $out | Out-Null
$linuxRoot = '/mnt/' + $root.Substring(0, 1).ToLowerInvariant() + $root.Substring(2).Replace('\', '/')
$jobs = @(
    @('yolo26n_640', 'NPU', 'w8a32'),
    @('yolo26n_640', 'NPU', 'fp32'),
    @('yolo11n_640', 'NPU', 'w8a32'),
    @('yolo11n_640', 'NPU', 'fp32'),
    @('yolo26n_960', 'NPU', 'w8a32'),
    @('yolo26n_960', 'NPU', 'fp32'),
    @('yolo26n_640', 'GPU', 'w8a32'),
    @('yolo26n_640', 'GPU', 'fp32'),
    @('yolo11n_640', 'GPU', 'w8a32'),
    @('yolo11n_640', 'GPU', 'fp32'),
    @('yolo26n_960', 'GPU', 'w8a32'),
    @('yolo26n_960', 'GPU', 'fp32')
)

foreach ($job in $jobs) {
    $model, $accelerator, $variant = $job
    $name = "device_map_${model}_${accelerator}_${variant}"
    $file = Join-Path $out "$name.jsonl"
    $metrics = Join-Path $out "$name.metrics.json"
    if ((Test-Path $metrics) -and -not $Force) {
        Write-Host "SKIP $name (metrics already present)"
        continue
    }
    Write-Host "START $name $(Get-Date -Format o)"
    $log = & $adb -s $serial shell am instrument -w -e class 'it.polito.ppemobile.PtqImageQualitySmokeTest#exportFrozenTestPredictions' -e modelFilter $model -e variant $variant -e accelerator $accelerator 'it.polito.ppemobile.test/androidx.test.runner.AndroidJUnitRunner'
    if ($LASTEXITCODE -ne 0 -or (($log -join "`n") -notmatch 'OK \(1 test\)')) {
        throw "Android test failed for $name : $($log -join "`n")"
    }
    $remote = "/sdcard/Android/data/it.polito.ppemobile/files/diagnostics/$name.jsonl"
    & $adb -s $serial pull $remote $file
    if ($LASTEXITCODE -ne 0) { throw "ADB pull failed for $name" }
    $linuxFile = "$linuxRoot/final_adjustments/device_map_v1/predictions/$name.jsonl"
    $linuxEvaluator = "$linuxRoot/final_adjustments/evaluate_device_map.py"
    wsl -d Ubuntu-22.04 -- bash -lc "source /home/matti/ppe-ptq-venv/bin/activate && python '$linuxEvaluator' '$linuxFile'"
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $metrics)) { throw "AP evaluation failed for $name" }
    Write-Host "DONE $name $(Get-Date -Format o)"
}
