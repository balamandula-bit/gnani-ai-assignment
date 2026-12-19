$ErrorActionPreference='Stop'
$base='https://huggingface.co/Xenova/mms-lid-126/resolve/0a867d6b271b76c068b2ce43f7ecebb76c58205d'
New-Item -ItemType Directory -Force models/lid | Out-Null
foreach($file in 'config.json','preprocessor_config.json','onnx/model_q4.onnx'){
 $dest='models/lid/'+(Split-Path $file -Leaf)
 if(!(Test-Path $dest)){
 curl.exe --retry 3 -fsSL "$base/$file" -o "$dest.part"
 if($LASTEXITCODE){throw "Failed $file"}
 Move-Item -LiteralPath "$dest.part" -Destination $dest
 }
}
if((Get-FileHash models/lid/model_q4.onnx).Hash -ne 'f161a01a37e0f92da2edee24bfbf0e6415b8b1b92674dfea62b53ddfcc62dfcf'){throw 'Bad model hash'}
