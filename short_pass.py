from transcribe import read,ROOT,save
from pathlib import Path
from evidence import turn_evidence
from collections import Counter,defaultdict
import json,hashlib,zipfile
from itertools import groupby
import soundfile as sf
import speech
import numpy as np

WORK=Path('outputs/asr/large-v3/short')
BASE=WORK.parent/'rescored'
PREV=Path('outputs/dataset/silver-v2')
ALLOWED={'short','check_clustering','verify_channel'}
RATE=16000

def options(group,track,other,blocked):
    for i,first in enumerate(group):
        parts=[]
        for part in group[i:i+4]:
            if (part['id'] in blocked or not part['file'] or not part['speaker_id'] or
                part['speaker_id']!=first['speaker_id'] or set(part['reasons'])-ALLOWED or
                part['duration']<.5 or len(part['active_clusters'])!=1):
                break
            if parts and not 0<part['start']-parts[-1]['end']<=.6*RATE:
                break
            parts.append(part)
            a,b=first['start'],part['end']
            if b-a>12*RATE or sum(t['duration']>=2 for t in parts)>1:
                break
            if len(parts)<2 or sum(t['duration'] for t in parts)<2:continue
            if other and any(l<b and h>a for l,h in other['speech']):break
            merged=dict(first,end=b,duration=(b-a)/RATE,source_end=part['source_end'])
            ev=turn_evidence(merged,track['turns'])
            if ev['other_speaker']:break
            if ev['turn_coverage']<.9 or ev['edge_gap']>.15:continue
            if not all(turn_evidence(t,track['turns'])['turn_coverage']>=.85 for t in parts):continue
            gaps=[[l['end'],r['start']] for l,r in zip(parts,parts[1:])]
            if sum(h-l for l,h in gaps)>.2*(b-a):continue
            key=first['id'].rsplit('_',1)[0]+'_'+str(b)
            flags=['joined_short']+sorted(set(first['reasons'])-{'short'})
            yield dict(merged,id=key,file='clips/'+key+'.wav',reasons=flags,status='review',
                       parents=[t['id'] for t in parts],gaps=gaps,short_count=sum(t['duration']<2 for t in parts))

def plan():
    sample=read(Path('outputs/review/sample.jsonl'))
    blocked={r['id'] for r in read(PREV/'metadata.jsonl')+sample}
    held={r['id'].split('_')[0] for r in sample if r['split']=='evaluation'}
    versions={(r['source'],r['channel']):r['version'] for r in read(ROOT/'channels.jsonl')}
    rows=read(ROOT/'segments.jsonl')
    result=[]
    for (sha,ch),g in groupby(rows,key=lambda r:(r['sha256'],r['channel'])):
        if sha[:16] in held:continue
        group=list(g)
        def cached(c):
            v=versions.get((group[0]['source'],c))
            return read(ROOT/'cache'/f'{sha}-{c}-{v}.json')[0] if v else None
        opts=list(options(group,cached(ch),cached(1-ch),blocked))
        for r in sorted(opts,key=lambda r:(-r['short_count'],abs(5-r['duration']),r['start'])):
            if not blocked.intersection(r['parents']):
                result.append(r)
                blocked.update(r['parents'])
    return result

def render(rows):
    inventory={r['sha256']:r for r in read(Path('outputs/inventory.jsonl')) if 'sha256' in r}
    parents={r['id']:r for r in read(ROOT/'segments.jsonl')}
    for (digest,ch),group in groupby(rows,key=lambda r:(r['sha256'],r['channel'])):
        item=inventory[digest]
        with (speech.RAW/item['source']).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
                raise ValueError('Changed source audio')
        x=speech.waveform(item,ch)
        for r in group:
            dst=ROOT/r['file']
            if r['id'] in parents:raise ValueError('ID collision')
            temp=dst.with_suffix('.part')
            sf.write(temp,x[r['start']:r['end']],RATE,format='WAV',subtype='PCM_16')
            samples,sr=sf.read(temp,dtype='int16')
            assert sr==RATE and len(samples)==r['end']-r['start']
            for k in r['parents']:
                t=parents[k]
                old,_=sf.read(ROOT/t['file'],dtype='int16')
                assert np.array_equal(samples[t['start']-r['start']:t['end']-r['start']],old)
            temp.replace(dst)
            r['clip_sha256']=hashlib.sha256(dst.read_bytes()).hexdigest()
        print(item['source'],ch,flush=True)
    save(WORK/'segments.jsonl',rows)

def measure(rows):
    import evidence
    speakers={r['speaker_id'] for r in rows}
    parts={k for r in rows for k in r['parents']}
    support=[]
    for r in read(BASE/'screened.jsonl'):
        if r['decision']=='audit' and r['speaker_id'] in speakers and r['id'] not in parts:
            support.append(r)
    pool=[dict(r,flags=r['reasons'],prediction={'clip_sha256':r['clip_sha256']}) for r in rows]+support
    save(WORK/'checks/screened.jsonl',pool)
    evidence.measure(WORK)


def passes(e,flags):
    return (not e['other_speaker'] and e['turn_coverage']>=.9 and e['edge_gap']<=.15
            and e['speech_coverage']>=.80 and e['second_match']>=.50
            and e['second_match']-e['best_other']>=.05
            and ('verify_channel' not in flags or (e.get('opposite_speech',1)==0 and e.get('isolation_db',0)>=15)))

def bundle():
    from package_full import prepare
    es={e['id']:e for e in read(WORK/'checks/evidence.jsonl')}
    selected=[r for r in read(WORK/'segments.jsonl') if passes(es[r['id']],r['reasons'])]
    save(WORK/'selected.jsonl',selected)
    prepare(selected)
    with zipfile.ZipFile('outputs/asr/short-input.zip') as z:
        assert z.testzip() is None
        for r in selected:
            assert hashlib.sha256(z.read('outputs/speech/'+r['file'])).hexdigest()==r['clip_sha256']
    print(sum(r['short_count'] for r in selected),sum(r['duration'] for r in selected))

def predecode():
    """Cache CTC hypotheses only when neighboring language hints agree. No training decisions."""
    from validate import context
    import indic
    original=read(WORK.parent/'all/screened.jsonl')
    history=defaultdict(list)
    byid={r['id']:r for r in original}
    for r in original:
        history[r['speaker_id']].append((r,r['prediction']))
    pool=[]
    for r in read(WORK/'selected.jsonl'):
        hints=set(context(r,history[r['speaker_id']]))
        for k in r['parents']:
            p=byid[k]['prediction']
            if p['probability']>=.70:
                hints.add(p['language'])
        if len(hints)==1:
            pool.append(dict(r,language=hints.pop(),prediction=dict(clip_sha256=r['clip_sha256'],text='')))
    dest=WORK/'ctc'
    save(dest/'screened.jsonl',pool)
    indic.run(dest)
    results=[{k:r[k] for k in ['id','language','text','clip_sha256','revision']} for r in read(dest/'indic.jsonl')]
    save(WORK/'preliminary-indic.jsonl',results)
    save(dest/'indic.jsonl',results)
    save(dest/'indic-summary.json',[dict(clips=len(results),status='provisional_language_only')])

REV='edaa852ec7e145841d8ffdb056a99866b5f0a478'

def load_result(path,selected):
    with zipfile.ZipFile('outputs/asr/short-input.zip') as data:
        tag=hashlib.sha256(data.read('transcribe.py')+data.read('outputs/speech/segments.jsonl')+REV.encode()).hexdigest()
    with zipfile.ZipFile(path) as z:
        run=json.loads(z.read('run.json'))
        rows=[json.loads(line) for line in z.read('hypotheses.jsonl').splitlines()]
    if run['run']!=tag or run['model']!='large-v3' or run['revision']!=REV:
        raise ValueError('Wrong job or model')
    preds={p['id']:p for p in rows}
    if len(rows)!=len(selected) or run['count']!=len(rows) or set(preds)!={r['id'] for r in selected}:
        raise ValueError('Incomplete checkpoint. Resume the short job in Colab.')
    for r in selected:
        p=preds[r['id']]
        if not (p['run']==tag and p['clip_sha256']==r['clip_sha256']==hashlib.sha256((ROOT/r['file']).read_bytes()).hexdigest()):
            raise ValueError('Clip mismatch')
    return run,preds


def aligned(r,p,old):
    for key in r['parents']:
        parent=old[key]
        a=(parent['start']-r['start'])/RATE
        b=(parent['end']-r['start'])/RATE
        if not any(a<=(w['start']+w['end'])/2<b and min(w['end'],b)-max(w['start'],a)>=.08
                   for w in p['words'] if w['text'].strip()):
            return False
    return True


def finish(path):
    from validate import context,screen
    from recheck import resolve
    import indic
    from export_dataset import package
    selected=read(WORK/'selected.jsonl')
    run,preds=load_result(path,selected)
    previous=read(BASE/'screened.jsonl')
    old={r['id']:r for r in previous}
    history=defaultdict(list)
    for r in read(WORK.parent/'all/screened.jsonl'):
        history[r['speaker_id']].append((r,r['prediction']))
    screened=[]
    for r in selected:
        p=preds[r['id']]
        near=[(q,h) for q,h in history[r['speaker_id']] if q['id'] not in r['parents']]
        result=screen(r,p,context(r,near))
        if not aligned(r,p,old):
            result['flags'].append('missing_parent_alignment')
        screened.append(result)
    save(WORK/'hypotheses.jsonl',preds.values())
    save(WORK/'run.json',[run])
    save(WORK/'ctc/screened.jsonl',screened)
    indic.run(WORK/'ctc')
    refs=read(WORK/'ctc/indic.jsonl')
    save(WORK/'indic.jsonl',refs)
    index={q['id']:q for q in refs}
    ev={e['id']:e for e in read(WORK/'checks/evidence.jsonl')}
    updated=[resolve(r,ev[r['id']],index.get(r['id'])) for r in screened]
    original=read(PREV/'metadata.jsonl')
    prior={t['clip_sha256'] for t in original}
    for r in updated:
        if r['clip_sha256'] in prior:
            r['decision']='review'
            r['flags'].append('duplicate_clip')
    save(WORK/'screened.jsonl',updated)
    additions=PREV.parent/'short-additions'
    package(WORK,additions,selected)
    ids={r['id'] for r in read(additions/'metadata.jsonl')}
    accepted=[r for r in selected if r['id'] in ids]
    removed={k for r in accepted for k in r['parents']}
    if removed.intersection(r['id'] for r in original) or len(removed)!=sum(len(r['parents']) for r in accepted):
        raise ValueError('Overlapping replacement')
    final=WORK.parent/'v3'
    segments=[r for r in read(ROOT/'segments.jsonl') if r['id'] not in removed]+accepted
    for _,group in groupby(sorted(segments,key=lambda x:(x['sha256'],x['channel'],x['start'])),key=lambda x:(x['sha256'],x['channel'])):
        end=0
        for r in group:
            if r['start']<end:raise ValueError('Overlapping intervals')
            end=r['end']
    save(final/'segments.jsonl',segments)
    save(final/'screened.jsonl',[r for r in previous if r['id'] not in removed]+[r for r in updated if r['id'] in ids])
    save(final/'indic.jsonl',[r for r in read(BASE/'indic.jsonl') if r['id'] not in removed]+[index[k] for k in sorted(ids)])
    save(final/'run.json',[dict(run,previous_run=read(BASE/'run.json')[0]['run'])])
    out=PREV.parent/'silver-v3'
    package(final,out,segments)
    after={r['id']:r for r in read(out/'metadata.jsonl')}
    assert set(after)==ids.union(r['id'] for r in original)
    assert all(r['clip_sha256']==after[r['id']]['clip_sha256'] and r['text']==after[r['id']]['text'] for r in original)
    print(len(ids),'new clips;',sum(r['short_count'] for r in accepted),'short inputs recovered')


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['prepare']:
        rows=plan()
        render(rows)
        measure(rows)
        bundle()
    elif len(sys.argv)==2:
        finish(Path(sys.argv[1]))
    else:
        raise SystemExit('Use short_pass.py prepare or short_pass.py short-results.zip')
