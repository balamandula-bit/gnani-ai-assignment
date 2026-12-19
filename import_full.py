"""Import full GPU results into a distinct run, retaining both sets of model provenance."""
import argparse, hashlib, json, zipfile
from pathlib import Path
from transcribe import ROOT,read,save,select
from validate import validate


def combine(archive):
    base=Path('outputs/asr/large-v3')
    first=read(base/'pilot/run.json')[0]
    pilot=read(base/'pilot/hypotheses.jsonl')
    with zipfile.ZipFile(archive) as z:
        run=json.loads(z.read('run.json'))
        batch=[json.loads(line) for line in z.read('hypotheses.jsonl').splitlines()]
    if run['model']!='large-v3' or len(batch)!=run['count'] or any(p['run']!=run['run'] for p in batch):
        raise ValueError('Inconsistent checkpoint')
    rows=pilot+batch
    clips={r['id']:r for r in select(read(ROOT/'segments.jsonl'),'all')}
    ids={r['id'] for r in rows}
    if len(ids)!=len(rows) or ids!=set(clips):
        raise ValueError(f'Expected unique results for {len(clips)} clips, got {len(ids)}. Resume the original checkpoint.')
    tag=hashlib.sha256((first['run']+run['run']).encode()).hexdigest()
    for row in rows:
        path=ROOT/clips[row['id']]['file']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['clip_sha256']:
            raise ValueError('Audio hash changed')
        row['source_run']=row['run']
        row['run']=tag
    out=base/'all'
    save(out/'hypotheses.jsonl',rows)
    save(out/'run.json',[dict(run=tag,model='large-v3',count=len(rows),parents=[first,run])])
    validate(out)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path,nargs='?',default=Path('checkpoint.zip'))
    combine(parser.parse_args().archive)
