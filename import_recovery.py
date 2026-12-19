from recovery2040 import *
import numpy as np

def import_colab(path):
    cases=audit.idx(W/'gpu-input.jsonl')
    labels=json.loads((lid.MODEL/'config.json').read_text())['id2label']
    with zipfile.ZipFile(path) as z:
        if z.getinfo('scores.json').file_size>8000000:raise ValueError('Oversize')
        data=json.loads(z.read('scores.json'))
    if data['weights']!=lid.WEIGHTS:raise ValueError('Wrong model')
    expected={r['clip_sha256'] for r in cases.values()}
    preds=data['predictions']
    if len(preds)!=580 or {r['clip_sha256'] for r in preds}!=expected:raise ValueError('Incorrect cohort')
    root=W/'cache'/lid.WEIGHTS[:16]
    results={};compared=0;conflicts=[]
    for r in preds:
        y=np.asarray(r['logits'],dtype='float32')
        if y.shape!=(126,) or not np.isfinite(y).all():raise ValueError('Invalid scores')
        p=np.exp(y-y.max());p/=p.sum()
        top=[[lid.CODES.get(labels[str(i)],labels[str(i)]),float(p[i])] for i in np.argsort(-p)[:3]]
        digest=r['clip_sha256']
        results[digest]=top
        cache=root/(digest+'.json')
        if cache.exists():
            compared+=1
            local=read(cache)[0]['top']
            if (local[0][0]!=top[0][0] or confident(local)!=confident(top)):conflicts.append(digest)
    stats=dict(checked=len(results),overlap=compared,conflicts=conflicts)
    print(stats,flush=True)
    if len(conflicts)>max(1,compared*.02):raise ValueError('Substantial inference mismatch')
    save(W/'gpu-validation.jsonl',[stats])
    for digest,top in results.items():
        cache=root/(digest+'.json')
        if not cache.exists():
            tmp=cache.with_suffix('.gpu')
            tmp.write_text(json.dumps(dict(top=top,origin='colab'))+'\n')
            if not cache.exists():tmp.replace(cache)
if __name__=='__main__':
    import sys
    import_colab(Path(sys.argv[1]))

