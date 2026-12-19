param(
    [Parameter(Mandatory=$true,Position=0)][string]$InputPath,
    [ValidateSet('cpu','cuda')][string]$Device='cpu',
    [switch]$Smoke,
    [switch]$CheckLanguage
)
$ErrorActionPreference='Stop'
$src=(Resolve-Path -LiteralPath $InputPath).Path
Push-Location $PSScriptRoot
try {
    $py='.venv/Scripts/python.exe'
    if(!(Test-Path $py)){
        Write-Host 'Creating Python environment...'
        python -m venv .venv
        if($LASTEXITCODE){throw 'Could not create .venv. Install Python 3.11 and check PATH.'}
    }
    $lock=(Get-FileHash requirements-asr.lock).Hash
    if(!(Test-Path .venv/asr-lock) -or (Get-Content .venv/asr-lock) -ne $lock){
        Write-Host 'Installing pinned Python dependencies. Initial setup can take several minutes.'
        & $py -m pip install --disable-pip-version-check -q -r requirements-asr.lock
        if($LASTEXITCODE){throw 'Installing dependencies failed'}
        $lock | Set-Content .venv/asr-lock
    }
    Write-Host 'Checking speech and speaker models...'
    if(!(Test-Path models/speaker.onnx) -or !(Test-Path models/silero_vad.onnx) -or !(Test-Path models/sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx)){./setup-models.ps1}
    $opts=@()
    if($CheckLanguage){
        if($Smoke){throw 'Use CheckLanguage with the full run.'}
        ./setup-lid.ps1
        $opts+='--check-language'
    }
    if($Smoke){
        ./setup-asr.ps1
        $opts+='--smoke'
    }elseif(@('encoder.onnx','ctc_decoder.onnx','languages.json','mel_filters.f32') | Where-Object {!(Test-Path "models/indic/$_")}){
        Write-Host 'Downloading IndicConformer (about 680 MB)...'
        ./setup-indic.ps1
    }
    if(!$Smoke -and !(Test-Path models/large-v3/model.bin)){
        Write-Host 'First transcription will download Whisper Large V3 (about 3 GB).'
    }
    & $py pipeline.py $src --device $Device @opts
    if($LASTEXITCODE){throw 'Pipeline stopped. See diagnostics above.'}
} finally { Pop-Location }
