"""Pilot disagreement analysis and blinded listening sample."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib,json,unicodedata
from validate import read,save,normalize,repeated

BASE=Path('outputs/asr/large-v3/pilot')
TINY=Path('outputs/asr/tiny/pilot')
OUT=Path('outputs/review')

def dominant(text):
    scripts=Counter(unicodedata.name(c,'UNKNOWN').split()[0] for c in text if c.isalpha())
    return scripts.most_common(1)[0][0] if scripts else 'none'

def analyze():
    tiny={p['id']:p for p in read(TINY/'hypotheses.jsonl')}
    data=read(BASE/'screened.jsonl')
    issues=[]
    groups=defaultdict(list)
    for r in data:
        p=r['prediction']
        b=tiny[r['id']]
        assert b['clip_sha256']==p['clip_sha256']
        if r['comparison_distance']>.20:
            issues.append(dict(id=r['id'],short=r['duration']<2,language_mismatch=p['language']!=b['language'],
                               different_scripts=dominant(p['text'])!=dominant(b['text']),
                               tiny_loop=repeated(b['text']),large_loop=repeated(p['text']),
                               segmentation_flag=r['status']=='review',distance=r['comparison_distance']))
        groups[r['decision']].append(r)
    save(OUT/'disagreements.jsonl',issues)
    print(len(issues),Counter(k for i in issues for k,v in i.items() if v is True))
    # Balance language guesses within each decision and avoid duplicate clips.
    chosen=[]
    for decision,quota in [('retranscribe',4),('audit',12),('review',24)]:
        pool=list(groups[decision])
        for _ in range(min(quota,len(pool))):
            by_source=Counter(r['source'] for r in chosen)
            by_lang=Counter(r['prediction']['language'] for r in chosen)
            r=min(pool,key=lambda x:(by_lang[x['prediction']['language']],by_source[x['source']],
                                     hashlib.sha256(x['id'].encode()).hexdigest()))
            chosen.append(r)
            pool.remove(r)
    chosen.sort(key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())
    sources=sorted({r['sha256'] for r in chosen})
    held=set(sources[::3])
    sample=[dict(id=r['id'],file='../speech/'+r['file'],sha256=r['prediction']['clip_sha256'],
                 split='evaluation' if r['sha256'] in held else 'calibration') for r in chosen]
    print('sample',len(sample),len(sources),Counter(r['split'] for r in sample),Counter(r['prediction']['language'] for r in chosen))
    save(OUT/'sample.jsonl',sample)
    template=Path('blind.html').read_text(encoding='utf8')
    (OUT/'start.html').write_text(template.replace('/*SAMPLE*/[]',json.dumps(sample)),encoding='utf8')

if __name__=='__main__':
    analyze()
