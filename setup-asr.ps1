$ErrorActionPreference = 'Stop'
$revision = 'd90ca5fe260221311c53c58e660288d3deb8d356'
$hashes = @{
 'model.bin'='DCB76C6586FC06CBDAC6DD21F14CFD129CC4CDD9DCE19BF4FFA62E59CBE6E6D1'
 'config.json'='A73A28CDFE1C43CCC7202FA333D1F89C202477271407AE9A7F19AFA52039CAC8'
 'tokenizer.json'='FB7B63191E9BB045082C79FD742A3106A12C99513AB30DF4A0D47FA6CB6FD0AB'
 'vocabulary.txt'='34CE3FE1C5041027B3F8D42912270993F986DBC4BB34CF27F951E34A1E453913'
}
New-Item -ItemType Directory -Force models/tiny | Out-Null
foreach($name in $hashes.Keys){
 $path=Join-Path models/tiny $name
 if(!(Test-Path $path)){
  curl.exe -fsSL --retry 3 "https://huggingface.co/Systran/faster-whisper-tiny/resolve/$revision/$name" -o "$path.part"
  if($LASTEXITCODE -or (Get-FileHash "$path.part").Hash -ne $hashes[$name]){throw "Download failed for $name"}
  Move-Item -LiteralPath "$path.part" -Destination $path
 }
 if((Get-FileHash $path).Hash -ne $hashes[$name]){throw "Unexpected file content for $name"}
}
$revision | Set-Content models/tiny/revision.txt -Encoding ascii
