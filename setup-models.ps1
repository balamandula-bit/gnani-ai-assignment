$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
$files=@{
 'silero_vad.onnx'='https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx'
 'seg.tar.bz2'='https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2'
 'speaker.onnx'='https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx'
}
New-Item -ItemType Directory -Force models | Out-Null
$expected=@{
 'seg.tar.bz2'='24615EE884C897D9D2BA09BB4D30DA6BB1B15E685065962DB5B02E76E4996488'
 'silero_vad.onnx'='9E2449E1087496D8D4CABA907F23E0BD3F78D91FA552479BB9C23AC09CBB1FD6'
 'speaker.onnx'='98DAF9BCF1C8ABF3DB374FEC4C27A5EDA7C58705BB3F180D057B085A72A88BB5'
}
foreach($name in $files.Keys){
 $path=Join-Path models $name
 if(!(Test-Path $path)){
  curl.exe -fsSL --retry 3 $files[$name] -o "$path.part"
  if($LASTEXITCODE -or (Get-FileHash "$path.part").Hash -ne $expected[$name]){throw "Download failed for $name"}
  Move-Item -LiteralPath "$path.part" -Destination $path
 }
 if((Get-FileHash $path).Hash -ne $expected[$name]){throw "Unexpected file content for $name"}
}
tar -xf models/seg.tar.bz2 -C models sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx sherpa-onnx-pyannote-segmentation-3-0/LICENSE
if($LASTEXITCODE){throw 'Model extraction failed'}
