from pathlib import Path
from collections import Counter
from transcribe import read,save
import lid_check as lid
import sravaani501 as s
from sravaani_pilot import audit,DATA,check
D=Path('outputs/lid957')
OUT=Path('deliverables/Language-957')
def load():
    rows=audit.idx(DATA/'metadata.jsonl')
    cases={k:rows[k] for k,v in audit.idx(Path('deliverables/Submission-audit/decisions.jsonl')).items()
           if v['bucket']=='matched_held' and v['flags'][0]=='language'}
    if len(cases)!=957:raise ValueError('Cohort changed')
    return rows,cases
def detect():
    rows,cases=load()
    lid.audit(list(rows.values()),sorted(cases.values(),key=lambda r:(r['duration']<2,not r['speaker_id'],r['id'])),DATA,D)

LANG_FLAGS={'uncertain_language','context_conflict'}
def precheck(r,x):
    flags=set(audit.rescreen(x)[0]['flags'])-LANG_FLAGS-s.SOFT
    if r['route']!='review':flags.add('retranscribe')
    if not r['speaker_id'] or len(x['active_clusters'])!=1:flags.add('speaker')
    if r['text_issue'] or any(c in r['text'] for c in ('<unk>','\ufffd')):flags.add('text_integrity')
    if min([y['logprob'] for y in x['prediction']['spans']] or [-99])<-.8:flags.add('low_logprob')
    return flags

def speakers():
    _,cases=load()
    orig=audit.idx(audit.PRIOR/'screened.jsonl')
    pool=audit.idx(Path('outputs/sravaani-remaining/checks/evidence.jsonl'))
    prior=audit.idx(audit.PRIOR/'checks/evidence.jsonl')
    sample=audit.idx(Path('outputs/review/sample.jsonl'))
    selected=audit.idx(audit.D/'screened.jsonl')
    base=[k for k,r in cases.items() if not precheck(r,orig[k])]
    for k in base:
        if pool[k]['clip_sha256']!=cases[k]['clip_sha256']:raise ValueError(k)
        if k in prior:pool[k]['best_other']=max(pool[k]['best_other'],prior[k]['best_other'])
    audit.confirm(base,pool,orig,selected,sample)
    save(D/'speaker.jsonl',[pool[k] for k in base])
    print('speaker checks',len(base))

def short_checks():
    _,cases=load()
    orig=audit.idx(audit.PRIOR/'screened.jsonl')
    short=[k for k,r in cases.items() if r['duration']<2 and not precheck(r,orig[k])-{'short','short_context'}]
    folder=D/'short'
    save(folder/'checks/screened.jsonl',[orig[k] for k in short])
    audit.measure(folder)
    pool=audit.idx(Path('outputs/sravaani-remaining/checks/evidence.jsonl'))
    pool.update(audit.idx(folder/'checks/evidence.jsonl'))
    sample=audit.idx(Path('outputs/review/sample.jsonl'))
    selected=audit.idx(audit.D/'screened.jsonl')
    audit.confirm(short,pool,orig,selected,sample)
    save(D/'short_evidence.jsonl',[pool[k] for k in short])

import json,hashlib,zipfile,shutil
from collections import defaultdict
def confident(top):
    return top[0][1]>=.80 and top[0][1]-top[1][1]>=.25

def nearby(rows,preds):
    # Independent, nonoverlapping turns from the same recording, channel and speaker.
    groups=defaultdict(list)
    for k,v in preds.items():
        r=rows[k]
        if not (r['speaker_id'] and r['duration']>=2 and confident(v['top'])):continue
        if v['top'][0][0]!=r['hint'] or v['channel_hint'] not in (None,r['hint']):continue
        groups[r['source_sha256'],r['channel'],r['speaker_id']].append(r)
    for k in preds:
        r=rows[k];close=[]
        for a in groups[r['source_sha256'],r['channel'],r['speaker_id']]:
            gap=max(a['source_start']-r['source_end'],r['source_start']-a['source_end'])
            if 0<=gap<=60*r['source_rate']:
                close.append((gap,a['id']))
        yield k,[j for _,j in sorted(close)[:4]]

def language(v,refs,preds):
    code,score=v['top'][0]
    if confident(v['top']):
        if code!=v['original_hint']:return 'language_conflict'
        if v['channel_hint'] not in (code,None):return 'channel_conflict'
        return 'direct'
    if (score>=.5 and score-v['top'][1][1]>=.25 and code==v['original_hint']==v['channel_hint']
        and len(refs)>=2 and all(preds[j]['top'][0][0]==code for j in refs)):
        return 'context_candidate'
    return 'uncertain'

def pairs():
    comps=audit.idx(Path('deliverables/SraVaani-501/comparison.jsonl'))
    comps.update(audit.idx(Path('deliverables/SraVaani-remaining/comparison.jsonl')))
    return comps

def prior_sets():
    items=[]
    for folder,n in [(s.pilot.OUT/'training',164),(Path('deliverables/SraVaani-501/additional-training'),75),
                     (Path('deliverables/SraVaani-remaining/additional-training'),136)]:
        previous=read(folder/'metadata.jsonl')
        if len(previous)!=n:raise ValueError('Previous cohort changed')
        items.extend(previous)
    return items

def report():
    rows,cases=load()
    predictions=audit.idx(D/'lid.jsonl')
    if set(predictions)!=set(cases):raise ValueError('Incomplete language pass')
    contexts=dict(nearby(rows,predictions))
    validation=D/'gpu-validation.jsonl'
    conflicts=set(read(validation)[0]['conflicts']) if validation.exists() else set()
    orig=audit.idx(audit.PRIOR/'screened.jsonl')
    primary=audit.idx(audit.D/'indic-primary/transcripts.jsonl')
    evidence=audit.idx(D/'speaker.jsonl')
    evidence.update(audit.idx(D/'short_evidence.jsonl'))
    comps=pairs()
    previous=prior_sets()
    sample=audit.idx(Path('outputs/review/sample.jsonl'))
    held={k.split('_')[0] for k,r in sample.items() if r['split']=='evaluation'}
    accepted=[];shortlist=[];decisions=[]
    for k,r in cases.items():
        check(r)
        v=predictions[k];p=primary[k];c=comps[k];x=orig[k]
        if not (r['clip_sha256']==p['clip_sha256']==v['clip_sha256']==c['clip_sha256']==x['prediction']['clip_sha256']
                and r['text']==p['text']==c['indic'] and r['hint']==v['original_hint']==p['language']
                and v['weights_sha256']==lid.WEIGHTS and p['revision']==audit.REV
                and r['speaker_id']==x['speaker_id'] and k not in sample and k.split('_')[0] not in held):
            raise ValueError(k)
        diff,match=s.compare(r['text'],c['tdt'])
        if not match or diff!=c['indic_tdt']:raise ValueError('Mismatch '+k)
        refs=contexts[k]
        method=language(v,refs,predictions)
        short=r['duration']<2
        issues=precheck(r,x)
        if short:issues-={'short','short_context'}
        if not issues:
            issues.update(s.quality(dict(r,language=r['hint']),x,evidence[k],diff,c['tdt'],None,
                                   language_resolved=True,short_audit=short))
        if method!='direct':issues.add(method)
        if r['clip_sha256'] in conflicts:issues.add('gpu_cpu_disagreement')
        if short:
            if not refs or any(predictions[j]['top'][0][0]!=r['hint'] for j in refs):issues.add('missing_short_context')
            if diff>.10:issues.add('short_text_difference')
        status='hold' if issues else 'short_candidate' if short else 'additional'
        record=dict(id=k,clip_sha256=r['clip_sha256'],status=status,duration=r['duration'],hint=r['hint'],
            prediction=v['top'],channel_hint=v['channel_hint'],nearby=refs,method=method,
            difference=diff,blockers=sorted(issues),under_two_seconds=short)
        decisions.append(record)
        if issues:continue
        if short:
            shortlist.append(record)
            continue
        accepted.append(dict(r,route='silver',training_tier='language957',verification='model_verified',
            model_verified=True,needs_review=False,label_type='silver',resolved_flags=r['reasons'],reasons=[],
            original_language=r['language'],original_routing=r['routing'],whisper_language_score=r['language_score'],
            language=r['hint'],language_score=v['top'][0][1],routing='audio_lid',language_model='MMS LID 126 Q4',
            independent_lid=v,nearby_turns=refs,local_evidence=evidence[k],
            whisper_indic_difference=r['independent_difference'],independent_difference=diff,
            validator='SraVaani 1.0 ONNX TDT',validator_text=c['tdt'],validator_threshold=.25,
            whisper_alignment_target='whisper_text'))
    publish(previous,accepted,shortlist,decisions)

def publish(previous,accepted,shortlist,decisions):
    seen=set(); spans=defaultdict(list)
    for r in previous+accepted:
        key=r['source_sha256'],r['channel']
        a,b=r['source_start'],r['source_end']
        if r['clip_sha256'] in seen or any(a<d and b>c for c,d in spans[key]):raise ValueError('Overlap '+r['id'])
        seen.add(r['clip_sha256']);spans[key].append((a,b))
    if len(decisions)!=957 or any(r['duration']<2 or r['language_score']<.8 or
            r['independent_difference']>.25 or r['human_verified'] for r in accepted):
        raise ValueError('Invalid export')
    OUT.mkdir(parents=True,exist_ok=True)
    save(OUT/'decisions.jsonl',decisions)
    save(OUT/'short-candidates.jsonl',shortlist)
    save(OUT/'metadata.jsonl',accepted)
    with zipfile.ZipFile(OUT/'additional-training.zip','w',zipfile.ZIP_DEFLATED) as z:
        z.write(OUT/'metadata.jsonl','metadata.jsonl')
        for r in accepted:z.write(check(r),r['file_name'])
    with zipfile.ZipFile(OUT/'additional-training.zip') as z:
        if z.testzip() or len(z.namelist())!=len(accepted)+1:raise ValueError('Invalid archive')
        for r in accepted:
            if hashlib.sha256(z.read(r['file_name'])).hexdigest()!=r['clip_sha256']:raise ValueError(r['id'])
    summary=dict(checked=len(decisions),language_evidence=Counter(v['method'] for v in decisions),
        outcomes=Counter(v['status'] for v in decisions),new_languages=Counter(r['language'] for r in accepted),
        new_seconds=sum(r['duration'] for r in accepted),previous=len(previous),total=len(seen),
        total_seconds=sum(r['duration'] for r in previous+accepted),
        short_held=sum(r['under_two_seconds'] for r in decisions),short_candidates=len(shortlist))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(summary)

if __name__=='__main__':
    detect()
    speakers()
    short_checks()
    report()
