$ErrorActionPreference='Stop'
$id='manasdutta04/indic-conformer-600m-multilingual-onnx'
$rev='93912cbd2a0e7e82a695763ca54edb18c3ece917'
$m=Invoke-RestMethod "https://huggingface.co/api/models/$id/revision/${rev}?blobs=true"
New-Item -ItemType Directory -Force models/indic | Out-Null
foreach($name in 'README.md','languages.json','mel_filters.f32','ctc_decoder.onnx','encoder.onnx'){
 $file="models/indic/$name"
 $spec=$m.siblings | Where-Object rfilename -eq $name
 if(!(Test-Path $file)){
  curl.exe -fsSL --retry 3 "https://huggingface.co/$id/resolve/$rev/$name" -o "$file.part"
  if($LASTEXITCODE){throw $name}
  Move-Item -LiteralPath "$file.part" -Destination $file
 }
 if((Get-Item $file).Length -ne $spec.size -or ($spec.lfs.sha256 -and (Get-FileHash $file).Hash -ne $spec.lfs.sha256)){throw $name}
 Write-Output $name
}
