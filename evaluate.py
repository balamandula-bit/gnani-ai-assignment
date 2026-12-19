"""Score human references by source split, without training on the evaluation examples."""
from pathlib import Path
import argparse,json,hashlib
from collections import Counter
from audit import BASE,OUT
from validate import read,save,normalize


def edits(ref,hyp):
    prev=list(range(len(hyp)+1))
    for i,a in enumerate(ref,1):
        curr=[i]
        for j,b in enumerate(hyp,1):
            curr.append(min(prev[j]+1,curr[-1]+1,prev[j-1]+(a!=b)))
        prev=curr
    return prev[-1]


def evaluate(labels,include_evaluation=False):
    sample={r['id']:r for r in read(OUT/'sample.jsonl')}
    predictions={p['id']:p for p in read(BASE/'screened.jsonl')}
    seen=set()
    metrics={s:Counter() for s in ('calibration','evaluation')}
    verified=[]
    for row in labels:
        key=row['id']
        if key in seen or key not in sample or sample[key]['sha256']!=row['sha256']:
            raise ValueError('Unknown, duplicate or stale clip')
        seen.add(key)
        s=sample[key]
        if hashlib.sha256((OUT/s['file']).read_bytes()).hexdigest()!=row['sha256']:
            raise ValueError('Clip changed')
        if s['split']=='evaluation' and not include_evaluation:
            continue
        pred=predictions[key]
        m=metrics[s['split']]
        if row['state'] not in ('unusable','verified','defer'):
            raise ValueError('Invalid review state')
        m[row['state']]+=1
        if row['state']!='verified':
            continue
        lang=row['lang'].strip().lower()
        ref=normalize(row['words'])
        if not lang or lang=='und' or not ref:
            raise ValueError('Incomplete reference')
        hyp=normalize(pred['prediction']['text'])
        m['correct_language']+=int(lang==pred['prediction']['language'])
        m['word_errors']+=edits(ref.split(),hyp.split())
        m['reference_words']+=len(ref.split())
        m['character_errors']+=edits(ref,hyp)
        m['reference_characters']+=len(ref)
        if s['split']=='calibration':
            m['audit_verified']+=int(pred['decision']=='audit')
            m['audit_exact']+=int(pred['decision']=='audit' and lang==pred['language'] and ref==hyp)
        verified.append(dict(id=key,sha256=row['sha256'],split=s['split'],language=lang,
                             transcript=row['words'],source=pred['source'],speaker_id=pred['speaker_id'],
                             file=s['file'],duration=pred['duration'],sample_rate=pred['sample_rate']))
    for m in metrics.values():
        if m['verified']:
            m['wer']=m['word_errors']/m['reference_words']
            m['cer']=m['character_errors']/m['reference_characters']
            m['language_accuracy']=m['correct_language']/m['verified']
    return verified,metrics


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('file',type=Path)
    p.add_argument('--held-out',action='store_true',help='Include evaluation sources after freezing rules')
    args=p.parse_args()
    refs,stats=evaluate(json.loads(args.file.read_text(encoding='utf-8-sig')),args.held_out)
    tag='evaluation' if args.held_out else 'calibration'
    save(OUT/(tag+'-references.jsonl'),refs)
    save(OUT/(tag+'.json'),[stats])
    print(stats)
