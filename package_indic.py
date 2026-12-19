from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import json,hashlib
from transcribe import ROOT,read
base=Path('outputs/asr/large-v3/pilot')
rows=read(base/'screened.jsonl')
with ZipFile('outputs/asr/indic-input.zip','w',ZIP_DEFLATED) as z:
    for f in ['transcribe.py','validate.py','indic.py']:
        z.write(f)
    z.write(base/'screened.jsonl')
    for r in rows:
        if r['language']!='und':
            z.write(ROOT/r['file'])
nb=json.loads(Path('notebooks/compare_gpu.ipynb').read_text())
nb['metadata'].pop('accelerator',None)
nb['metadata'].pop('colab',None)
cells=['''# Independent ASR pilot
Use a CPU runtime. Upload indic-input.zip into /content. The language comes from the screened Whisper output. This tests transcription agreement only.''',
'%pip install -q onnxruntime soundfile huggingface_hub',
'''from pathlib import Path
from zipfile import ZipFile
import os,sys,subprocess,hashlib
from huggingface_hub import snapshot_download
os.chdir('/content')
archive=Path('indic-input.zip')
if not archive.exists():
    from google.colab import files
    uploaded=files.upload()
    assert len(uploaded)==1, 'Select only indic-input.zip'
    archive.write_bytes(next(iter(uploaded.values())))
assert hashlib.sha256(archive.read_bytes()).hexdigest() == 'HASH', 'Wrong pilot archive'
with ZipFile(archive) as z:
    z.extractall()
snapshot_download('manasdutta04/indic-conformer-600m-multilingual-onnx',revision='93912cbd2a0e7e82a695763ca54edb18c3ece917',local_dir='models/indic',allow_patterns=['*.onnx','languages.json','mel_filters.f32'])
job=subprocess.run([sys.executable,'indic.py'],capture_output=True,text=True)
print(job.stdout,job.stderr)
job.check_returncode()'''.replace('HASH',hashlib.sha256(Path('outputs/asr/indic-input.zip').read_bytes()).hexdigest()),
'''from google.colab import files
folder=Path('outputs/asr/large-v3/pilot')
with ZipFile('indic-results.zip','w') as z:
    for name in ('indic.jsonl','indic-summary.json'):
        z.write(folder/name,name)
files.download('indic-results.zip')''']
for cell,source in zip(nb['cells'],cells):
    cell['source']=source.splitlines(True)
    if cell['cell_type']=='code' and not source.startswith('%'):compile(source,'indic','exec')
Path('notebooks/indic_check.ipynb').write_text(json.dumps(nb,indent=1),encoding='utf8')
