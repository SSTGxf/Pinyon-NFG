param(
    [ValidateSet('benchmark','video','live')][string]$Mode = 'benchmark',
    [ValidateSet('NPU','CPU','GPU')][string]$Device = 'NPU',
    [int]$Width = 640, [int]$Height = 360,
    [int]$Iterations = 30,
    [string]$InputVideo = '', [string]$OutputVideo = 'results/nfg-2x.mp4',
    [int[]]$Region, [int[]]$Preview,
    [int]$Fps = 30,
    [int[]]$TileSize,
    [int[]]$MotionSize,
    [string]$Report = 'results/nfg.json'
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (!(Test-Path '.venv\Scripts\python.exe')) {
    py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Install Python 3.12 x64 first.' }
}
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements-nfg.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
$argv2 = @('nfg.py','--device',$Device,'--width',"$Width",'--height',"$Height",'--report',$Report)
if ($TileSize) {
    if ($TileSize.Count -ne 2) { throw 'Supply -TileSize width,height.' }
    $argv2 += @('--tile-size',"$($TileSize[0])","$($TileSize[1])")
}
if ($MotionSize) {
    if ($MotionSize.Count -ne 2) { throw 'Supply -MotionSize width,height.' }
    $argv2 += @('--motion-size',"$($MotionSize[0])","$($MotionSize[1])")
}
$argv2 += $Mode
switch ($Mode) {
    'benchmark' { $argv2 += @('--iterations',"$Iterations") }
    'video' {
        if (!$InputVideo) { throw 'Supply -InputVideo path.' }
        $argv2 += @('--input',$InputVideo,'--output',$OutputVideo)
    }
    'live' {
        if ($Region.Count -ne 4 -or $Preview.Count -ne 2) { throw 'Supply -Region x,y,w,h and -Preview x,y outside the capture region.' }
        $argv2 += @('--region') + @($Region | ForEach-Object { "$_" }) + @('--preview') + @($Preview | ForEach-Object { "$_" }) + @('--fps',"$Fps")
    }
}
& $python @argv2
exit $LASTEXITCODE
