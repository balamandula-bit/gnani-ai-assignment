"""Build a private, resumable Colab job for every non-withheld clip outside the pilot."""
import hashlib,json,zipfile
from pathlib import Path
from transcribe import ROOT, read,select

def prepare(short_rows=None):
    short=short_rows is not None
    done={} if short else {r['id']:r['clip_sha256'] for r in read(Path('outputs/asr/large-v3/pilot/hypotheses.jsonl'))}
    rows=select(short_rows if short else read(ROOT/'segments.jsonl'),'all')
    rows.sort(key=lambda r:(r['status']!='asr_candidate',r['id']))
    selected=[]
    archive=Path('outputs/asr/short-input.zip' if short else 'outputs/asr/full-input.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        z.write('transcribe.py')
        for r in rows:
            f=ROOT/r['file']
            if f.resolve().parent!=(ROOT/'clips').resolve() or f.name!=r['id']+'.wav':
                raise ValueError(f)
            if r['id'] in done:
                assert hashlib.sha256(f.read_bytes()).hexdigest()==done[r['id']]
                continue
            z.write(f)
            selected.append(r)
        z.writestr('outputs/speech/segments.jsonl',''.join(json.dumps(r)+'\n' for r in selected))
    with archive.open('rb') as f:
        sha=hashlib.file_digest(f,'sha256').hexdigest()
    nb=json.loads(Path('notebooks/compare_gpu.ipynb').read_text(encoding='utf8'))
    nb['cells'][0]['source']=['# Large V3 • Remaining speech clips\n','Connect a T4. Upload full-input.zip to session storage. Optionally upload checkpoint.zip from a prior run. Run all. Save a checkpoint from Files before disconnecting. No Drive mount.']
    cell=nb['cells'][2]
    src=''.join(cell['source']).split('proc =')[0].replace('pilot-input.zip','full-input.zip')
    src=src.replace('with ZipFile(',f"""import hashlib
if not Path('full-input.zip').exists():
    from google.colab import files
    uploads=files.upload()
    assert len(uploads)==1, 'Select only full-input.zip'
    Path('full-input.zip').write_bytes(next(iter(uploads.values())))
    del uploads
with open('full-input.zip','rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest() == '{sha}', 'Invalid archive'
with ZipFile(""")
    worker="""import hashlib,json,os,time
from zipfile import ZipFile,ZIP_DEFLATED
from transcribe import ROOT,read,save,decode,Path,sf
from faster_whisper import WhisperModel
start=time.monotonic()
items=read(ROOT/'segments.jsonl')
tag=hashlib.sha256(Path('transcribe.py').read_bytes()+Path('outputs/speech/segments.jsonl').read_bytes()+b'edaa852ec7e145841d8ffdb056a99866b5f0a478').hexdigest()
done={}
if Path('checkpoint.zip').exists():
    with ZipFile('checkpoint.zip') as z:
        for line in z.read('hypotheses.jsonl').splitlines():
            p=json.loads(line)
            assert p['run']==tag
            done[p['id']]=p
model=WhisperModel('models/large-v3',device='cuda',compute_type='float16',local_files_only=True)
def checkpoint():
    save(Path('hypotheses.jsonl'),done.values())
    save(Path('run.json'),[dict(model='large-v3',run=tag,count=len(done),device='cuda',precision='float16',revision='edaa852ec7e145841d8ffdb056a99866b5f0a478',session_seconds=time.monotonic()-start)])
    with ZipFile('progress.tmp','w',ZIP_DEFLATED) as z:
        for name in ['hypotheses.jsonl','run.json']:z.write(name)
    os.replace('progress.tmp','checkpoint.zip')
    print(len(done),'/',len(items),flush=True)
for r in items:
    path=ROOT/r['file']
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if r['id'] in done:
        assert done[r['id']]['clip_sha256']==digest
        continue
    x,sr=sf.read(path,dtype='float32')
    assert sr==16000 and x.ndim==1 and len(x)==r['end']-r['start']
    done[r['id']]=dict(id=r['id'],run=tag,clip_sha256=digest,**decode(model,x))
    if len(done)%100==0:checkpoint()
assert len(done)==len(items)
checkpoint()
"""
    compile(worker,'worker','exec')
    src+="Path('worker.py').write_text("+repr(worker)+",encoding='utf8')\n"
    src+="""proc=subprocess.Popen([sys.executable,'worker.py'],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
for line in proc.stdout:
    print(line.rstrip(),flush=True)
assert proc.wait()==0, 'Check the failure above. Retain checkpoint.zip.'
"""
    compile(src,'gpu','exec')
    cell['source']=src.splitlines(True)
    nb['cells'][3]['source']=['from google.colab import files\n',"files.download('checkpoint.zip')"]
    if short:
        nb['cells'][0]['source']=['# Large V3 · Short utterances\n','Connect a fresh T4 and run all cells. Choose short-input.zip when prompted. Save short-results.zip in the project folder.']
        for c in nb['cells'][1:]:
            c['source']=[s.replace('full-input.zip','short-input.zip').replace('checkpoint.zip','short-results.zip').replace('%100==0','%25==0') for s in c['source']]
        compile(''.join(nb['cells'][2]['source']),'short','exec')
    Path('notebooks/short_gpu.ipynb' if short else 'notebooks/full_gpu.ipynb').write_text(json.dumps(nb,indent=1),encoding='utf8')
    print(len(selected),archive.stat().st_size,sha)

if __name__=='__main__':
    prepare()
