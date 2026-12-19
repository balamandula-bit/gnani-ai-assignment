"""Automatic language flags and fresh Indic drafts, isolated from all prior releases."""
import csv,hashlib,json
from pathlib import Path
from collections import Counter
import indic
from transcribe import read,save
from validate import distance,normalize,repeated

D=Path('outputs/language-check')
out=Path('deliverables/Language-audit-204')
out.mkdir(exist_ok=True)
data={r['id']:r for r in read(Path('deliverables/Gnani-ASR-164/all-clips/metadata.jsonl'))}
pilot={r['id'] for r in read(D/'pilot.jsonl')}
contexts={r['id']:r['context'] for r in read(D/'context.jsonl')}
lid=read(D/'lid.jsonl')
assert len(lid)==204 and {a['id'] for a in lid}==pilot | {r['id'] for r in data.values() if r['route']=='silver'}
supported=json.loads((indic.MODEL/'languages.json').read_text(encoding='utf8'))
todo=[];results=[]
for a in lid:
    k=a['id'];r=data[k]
    assert a['clip_sha256']==r['clip_sha256']==hashlib.sha256(Path('outputs/speech/clips',k+'.wav').read_bytes()).hexdigest()
    def accepted(top):return top[0][1]>=.80 and top[0][1]-top[1][1]>=.25
    context=contexts.get(k)
    code,score=a['top'][0]
    lang,source='und','uncertain'
    if accepted(a['top']):
        lang,source=code,'mms_clip'
    elif context and accepted(context) and a['channel_hint']==context[0][0]:
        lang,source=context[0][0],'mms_context_provisional'
    conflict=lang!='und' and lang!=r['hint']
    if conflict and lang in supported:
        todo.append(dict(id=k,file='clips/'+k+'.wav',language=lang,duration=r['duration'],prediction=dict(clip_sha256=r['clip_sha256'],text=r['whisper_text'])))
    results.append(dict(id=k,clip_sha256=r['clip_sha256'],group='pilot' if k in pilot else 'training_164',
        previous_hint=r['hint'],mms_guess=code,mms_score=score,language=lang,language_evidence=source,
        context_guess=context[0][0] if context else None,context_score=context[0][1] if context else None,
        flags=a['flags'],action='rerouted' if conflict else 'uncertain' if lang=='und' else 'matched'))
save(D/'rerouted/screened.jsonl',todo)
indic.run(D/'rerouted')
fresh={r['id']:r for r in read(D/'rerouted/indic.jsonl')}
for a in results:
    k=a['id'];r=data[k];new=fresh.get(k)
    if new:
        assert new['clip_sha256']==r['clip_sha256'] and new['language']==a['language']
    a['indic_text']=new['text'] if new else r['text'] if a['action']=='matched' else ''
    a['draft_status']='missing' if not normalize(a['indic_text']) else 'new_unvalidated' if new else 'prior'
    if new and repeated(new['text']):a['flags'].append('repeated_new_draft')
    a['human_verified']=False
save(out/'language-flags.jsonl',results)
with (out/'language-flags.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader()
    for a in results:writer.writerow(dict(a,flags=' | '.join(a['flags'])))
summary={}
for group in ['pilot','training_164']:
    rows=[r for r in results if r['group']==group]
    summary[group]=dict(decisions=Counter(r['action'] for r in rows),flags=Counter(f for r in rows for f in r['flags']),
        new_drafts=sum(r['draft_status']=='new_unvalidated' for r in rows),no_flags=sum(not r['flags'] for r in rows),
        changes=Counter(r['previous_hint']+'->'+r['language'] for r in rows if r['action']=='rerouted'))
save(out/'summary.json',[summary])
print(summary)
