"""Build a separate, auditable export from the existing checkpoint and local rechecks."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import zipfile
import io
import soundfile as sf
from recheck import finalize,read,save
from export_dataset import package

def report():
    source=Path('outputs/asr/large-v3/all')
    dest=finalize(source)
    out=Path('outputs/dataset/silver-v2')
    package(dest,out)
    baseline=read(out.parent/'silver/metadata.jsonl')
    current=read(out/'metadata.jsonl')
    old={r['id']:r for r in baseline}
    latest={r['id']:r for r in current}
    queue=read(dest/'review-queue.jsonl')
    assert len(latest)==len(current)
    assert set(old)<=set(latest)
    for k,r in old.items():
        assert all(latest[k][field]==r[field] for field in ['clip_sha256','text','language','speaker_id'])
    assert Counter(r['id'] for r in current+queue)==Counter(r['id'] for r in read(Path('outputs/speech/segments.jsonl')))
    reserved=read(Path('outputs/review/sample.jsonl'))
    assert not set(latest).intersection(r['id'] for r in reserved)
    assert not {r['source_sha256'][:16] for r in current}.intersection(r['id'].split('_')[0] for r in reserved if r['split']=='evaluation')
    assert len({r['clip_sha256'] for r in current})==len(current)
    new=[r for r in current if r['id'] not in old]
    with zipfile.ZipFile(out.with_suffix('.zip')) as z:
        for r in current:
            data=z.read(r['file_name'])
            assert hashlib.sha256(data).hexdigest()==r['clip_sha256']
            x,sr=sf.read(io.BytesIO(data))
            assert x.ndim==1 and sr==16000 and len(x)==round(r['duration']*sr)
            assert r['language_score']>=.85 and r['independent_difference']<=.20 and r['avg_logprob_min']>=-.8
    for label,items in [('baseline',baseline),('added',new)]:
        print(label,len(items),Counter(r['language'] for r in items),Counter(f for r in items for f in r.get('resolved_flags',[])))
        print('mean difference',sum(r['independent_difference'] for r in items)/max(1,len(items)))
    print('Added by source',Counter(r['source'] for r in new))
    save(dest/'added.jsonl',new)
    template=Path('blind.html').read_text(encoding='utf8')
    sample=[dict(id=r['id'],file='../../../speech/clips/'+r['id']+'.wav',sha256=r['clip_sha256']) for r in new]
    (dest/'listen-added.html').write_text(template.replace('/*SAMPLE*/[]',json.dumps(sample)).replace('human-labels.json','added-labels.json'),encoding='utf8')

if __name__=='__main__':
    report()
