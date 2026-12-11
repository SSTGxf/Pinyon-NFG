param([string[]]$Device = @('NPU'), [int]$Width = 1280, [int]$Height = 720, [string]$Model = '', [int]$Iterations = 120)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (!(Test-Path '.venv\Scripts\python.exe')) {
    py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Install Python 3.12 x64 first.' }
}
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
$benchArgs = @('benchmark.py','--device') + $Device + @('--width',"$Width",'--height',"$Height",'--iterations',"$Iterations")
if ($Model) { $benchArgs += @('--model',$Model) }
& $python @benchArgs
exit $LASTEXITCODE
