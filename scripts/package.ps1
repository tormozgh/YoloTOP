# Builds the plugin and makes the .zip that users download.
param([string]$RepoUrl = 'https://github.com/tormozgh/YoloTOP')
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$build = "$root\build\release"
if (-not (Test-Path "$root\3rdParty\directml\DirectML.dll")) {
    throw 'DirectML.dll 1.14.0 is missing from 3rdParty\directml, see "Build from source" in README.md'
}

cmake -S $root -B $build -G 'Visual Studio 17 2022' -A x64
if ($LASTEXITCODE) { throw 'CMake failed' }
cmake --build $build --config Release --target YoloTOP
if ($LASTEXITCODE) { throw 'Build failed' }
$version = (Select-String "$root\CMakeLists.txt" -Pattern 'VERSION (\d+\.\d+) LANGUAGES').Matches[0].Groups[1].Value

$out = "$root\build\package\YoloTOP"
if (Test-Path $out) { Remove-Item $out -Recurse -Force }
New-Item -ItemType Directory "$out\YoloTOP_runtime\licenses", "$out\models" | Out-Null

Copy-Item "$build\Release\YoloTOP.dll" $out
Copy-Item "$root\LICENSE" "$out\LICENSE.txt"
Copy-Item "$root\NOTICE.md" "$out\NOTICE.txt"
(Get-Content "$root\package\README.txt" -Raw).Replace('@REPO@', $RepoUrl) -replace "`r?`n", "`r`n" |
    Set-Content "$out\README.txt" -Encoding utf8 -NoNewline
Copy-Item "$root\package\models\*", "$root\models\yolo11n.onnx", "$root\models\yolo26n-seg.onnx" "$out\models"

$ort = "$root\3rdParty\onnxruntime_dml_1.17.1"
$dml = "$root\3rdParty\directml"
Copy-Item "$ort\lib\onnxruntime.dll" "$out\YoloTOP_runtime\yolo_ort.dll"
Copy-Item "$dml\DirectML.dll" "$out\YoloTOP_runtime\yolo_directml.dll"
foreach ($f in 'LICENSE', 'ThirdPartyNotices.txt') {
    Copy-Item "$ort\$f" "$out\YoloTOP_runtime\licenses\onnxruntime_$([IO.Path]::GetFileNameWithoutExtension($f)).txt"
}
foreach ($f in 'LICENSE.txt', 'ThirdPartyNotices.txt') {
    Copy-Item "$dml\$f" "$out\YoloTOP_runtime\licenses\DirectML_$f"
}

$zip = "$root\YoloTOP_v$version.zip"
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive -Path $out -DestinationPath $zip
Write-Output $zip
