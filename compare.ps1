param([string]$ZipPath='large-v3-results.zip')
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$target='outputs/asr/large-v3/pilot'
Expand-Archive -LiteralPath $ZipPath -DestinationPath $target -Force
.venv/Scripts/python.exe validate.py $target --compare outputs/asr/tiny/pilot
if($LASTEXITCODE){throw 'Comparison failed'}
Write-Output "Verified. Open $target/review.html"
