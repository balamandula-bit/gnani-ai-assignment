"""Run the frozen 40-60% cohort separately from the original release."""
from pathlib import Path
import sravaani_pilot as pilot
from transcribe import read,save
from sravaani_pilot import audit,eligible,Counter
from validate import normalize,distance,repeated
from recheck import SOFT
import hashlib,json,shutil

WORK=Path('outputs/sravaani501')
DEST=Path('deliverables/SraVaani-501')

def select():
    rows=[r for r in read(pilot.DATA/'metadata.jsonl') if r['independent_difference'] is not None
          and .4<=r['independent_difference']<=.6]
    if len(rows)!=501 or len({r['clip_sha256'] for r in rows})!=501:raise ValueError('Cohort changed')
    save(WORK/'selection.jsonl',rows)

def compare(indic,tdt):
    if not normalize(indic) or not normalize(tdt):return None,False
    d=distance(indic,tdt)
    return d,d<=.25

def inputs():
    sample=audit.idx(Path('outputs/review/sample.jsonl'))
    held={k.split('_')[0] for k,r in sample.items() if r['split']=='evaluation'}
    orig=audit.idx(audit.PRIOR/'screened.jsonl')
    selected=audit.idx(audit.D/'screened.jsonl')
    rows=audit.idx(WORK/'selection.jsonl')
    base={k for k,r in rows.items() if k not in sample and k.split('_')[0] not in held
          and eligible(dict(r,independent_difference=0),orig[k])}
    return sample,held,orig,selected,rows,base

def measure():
    sample,held,orig,selected,rows,base=inputs()
    channels={(orig[k]['sha256'],orig[k]['channel']) for k in base}
    old=set(audit.idx(audit.PRIOR/'checks/screened.jsonl'))|set(audit.idx(audit.OUT/'checks/screened.jsonl'))
    pool=[r for k,r in orig.items() if (r['sha256'],r['channel']) in channels and
          (k in base or k in old or (k in selected and k not in sample and r['speaker_id']
           and len(r['active_clusters'])==1 and r['duration']>=2
           and not set(r['reasons'])-{'check_clustering','verify_channel'}))]
    print(len(base),len(pool),flush=True)
    save(WORK/'checks/screened.jsonl',pool)
    audit.measure(WORK)

def script_ok(text,lang):
    start={'hi':0x900,'kn':0xc80,'ta':0xb80,'bn':0x980,'gu':0xa80,'mr':0x900,'ur':0x600,'te':0xc00,'pa':0xa00}.get(lang)
    letters=[ord(c) for c in text if c.isalpha()]
    return bool(start and letters and sum(start<=c<start+(256 if lang=='ur' else 128) for c in letters)>=.7*len(letters))

def quality(r,x,e,d,tdt,lid,*,language_resolved=False,short_audit=False):
    reasons=[]
    for label,text in [('indic',r['text']),('tdt',tdt)]:
        if repeated(text) or '<unk>' in text or '\ufffd' in text:reasons.append(label+'_integrity')
        if not script_ok(text,r['language']):reasons.append(label+'_script')
    if lid:
        if lid['clip_sha256']!=r['clip_sha256']:raise ValueError('Stale language audit')
        reasons.extend(lid['flags'])
    if not audit.sound_check(r):reasons.append('audio_levels')
    if e['clip_sha256']!=r['clip_sha256']:raise ValueError('Stale speaker audit')
    if not audit.clean_support(e):reasons.append('acoustic_support')
    checked,_=audit.rescreen(x)
    flags=set(checked['flags'])
    if language_resolved:
        flags.difference_update({'uncertain_language','context_conflict'})
    if short_audit and checked['duration']<2:
        flags.difference_update({'short','short_context'})
        if set(checked['reasons'])=={'short'}:
            flags.discard('segmentation_review')
    if not flags and checked['decision']=='review':return reasons
    if checked['decision']=='audit':return reasons
    if checked['decision']!='review' or flags-SOFT:
        return reasons+sorted(flags-SOFT or {'unresolved_screen'})
    speaker={'verify_channel','joined_short','check_clustering'}
    if (checked['status']!='asr_candidate' and not speaker.intersection(checked['reasons'])
            and not (short_audit and set(checked['reasons'])=={'short'})):
        reasons.append('segmentation_review')
    if 'verify_channel' in flags and e.get('opposite_speech',1)>0:reasons.append('channel_conflict')
    if 'check_speech' in flags and (e['speech_coverage']<.9 or d is None or d>.10 or
            max(s['no_speech'] for s in x['prediction']['spans'])>=.90):
        reasons.append('speech_conflict')
    if flags&speaker and (len(e.get('reference_ids',[]))<2 or e['second_match']<.50
                         or e['second_match']-e['best_other']<.05):
        reasons.append('speaker_support')
    return reasons

def assess(remaining=False,priority_only=False):
    sample,held,orig,selected,rows,base=inputs()
    train=audit.idx(pilot.OUT/'training/metadata.jsonl')
    refs=audit.idx(audit.D/'indic-primary/transcripts.jsonl')
    evidence=audit.idx(WORK/'checks/evidence.jsonl')
    prior=audit.idx(audit.PRIOR/'checks/evidence.jsonl')
    lids=audit.idx(Path('outputs/language-check/lid.jsonl'))
    if remaining:
        previous=audit.idx(Path('deliverables/SraVaani-501/additional-training/metadata.jsonl'))
        if len(previous)!=75 or set(previous)&set(train) or len(rows)!=2376:raise ValueError('Invalid cohorts')
        train.update(previous)
        if set(rows)&set(train):raise ValueError('Protected clips')
        if priority_only:rows={k:r for k,r in rows.items() if k in base}
        tested=audit.idx(WORK/'checks/retested.jsonl')
        if set(tested)!=base:raise ValueError('Missing speaker checks')
        evidence.update(tested)
    elif priority_only or len(rows)!=501:raise ValueError('Unexpected inputs')
    predictions=audit.idx((WORK/'priority' if priority_only else WORK)/'predictions.jsonl')
    if set(predictions)!=set(rows) or len(train)!=(239 if remaining else 164):raise ValueError('Incomplete inputs')
    for k in base:
        if k in prior:evidence[k]['best_other']=max(evidence[k]['best_other'],prior[k]['best_other'])
    if not remaining:audit.confirm(sorted(base),evidence,orig,selected,sample)
    save(WORK/'confirmed.jsonl',[evidence[k] for k in sorted(base)])
    results=[];accepted=[]
    for k,r in rows.items():
        pilot.check(r)
        v=predictions[k];x=orig[k];p=x['prediction'];ref=refs[k]
        if not (r['clip_sha256']==v['clip_sha256']==p['clip_sha256']==ref['clip_sha256']
                and ref['text']==r['text'] and ref['revision']==audit.REV and p['text']==r['whisper_text']
                and distance(r['text'],p['text'])==r['independent_difference']):
            raise ValueError('Prediction mismatch '+k)
        t=v['tdt']
        d,match=compare(r['text'],t)
        flags=[]
        if k in sample or k.split('_')[0] in held:flags.append('reserved')
        if k in train or r['training_tier']:raise ValueError('Already training')
        if k in base:
            if not (ref['language']==r['hint']==x['language'] and p['probability']==r['language_score']
                    and x['speaker_id']==r['speaker_id']):raise ValueError('Mismatched attribution '+k)
            flags.extend(quality(r,x,evidence[k],d,t,lids.get(k)))
        elif not flags:
            if r['routing']!='screened' or r['language']=='und' or r['language_score']<.8:flags.append('language')
            if not r['speaker_id'] or len(x['active_clusters'])!=1:flags.append('speaker')
            if r['text_issue']:flags.append('text_integrity')
            if not flags:flags.append('asr_screen')
        if not match:flags.append('transcript_difference' if d is not None else 'empty_transcript')
        results.append(dict(id=k,clip_sha256=r['clip_sha256'],source=r['source'],language=r['language'],
             duration=r['duration'],indic=r['text'],whisper=p['text'],tdt=t,ctc=v['ctc'],
             indic_whisper=r['independent_difference'],indic_tdt=d,match=match,
             accepted=not flags,flags=flags,original_reasons=r['reasons']))
        if not flags:
            accepted.append(dict(r,route='silver',training_tier='sravaani_remaining' if remaining else 'sravaani501',label_type='silver',
                verification='model_verified',model_verified=True,needs_review=False,
                reasons=[],resolved_flags=r['reasons'],local_evidence=evidence[k],
                whisper_indic_difference=r['independent_difference'],independent_difference=d,
                validator='SraVaani 1.0 ONNX TDT',validator_text=t,validator_threshold=.25,
                whisper_alignment_target='whisper_text'))
    export(train,accepted,results)

def export(train,accepted,results):
    hashes=set();intervals={}
    for r in list(train.values())+accepted:
        key=r['source_sha256'],r['channel']
        start,end=r['source_start'],r['source_end']
        if r['clip_sha256'] in hashes or any(start<b and a<end for a,b in intervals.get(key,[])):
            raise ValueError('Duplicate or overlapping training audio '+r['id'])
        hashes.add(r['clip_sha256'])
        intervals.setdefault(key,[]).append((start,end))
    folder=DEST/'additional-training'
    (folder/'audio').mkdir(parents=True,exist_ok=True)
    for r in accepted:
        shutil.copyfile(pilot.check(r),folder/r['file_name'])
    save(folder/'metadata.jsonl',accepted)
    save(DEST/'comparison.jsonl',results)
    summary=dict(checked=len(results),matched=sum(r['match'] for r in results),
        threshold=.25,validator='SraVaani 1.0 ONNX TDT',transcript='IndicConformer-CTC',
        additional=len(accepted),by_language=Counter(r['language'] for r in accepted),
        seconds=sum(r['duration'] for r in accepted),previous=len(train),
        matched_but_held=Counter(r['flags'][0] for r in results if r['match'] and r['flags']))
    (DEST/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(summary,flush=True)
    archive=DEST/'additional-training.zip'
    with pilot.zipfile.ZipFile(archive,'w',compression=pilot.zipfile.ZIP_DEFLATED) as z:
        z.write(folder/'metadata.jsonl','metadata.jsonl')
        for r in accepted:z.write(folder/r['file_name'],r['file_name'])
    with pilot.zipfile.ZipFile(archive) as z:
        items=[json.loads(line) for line in z.read('metadata.jsonl').splitlines()]
        if items!=accepted or len(z.namelist())!=len(items)+1:raise ValueError('Invalid export')
        for r in items:
            if hashlib.sha256(z.read(r['file_name'])).hexdigest()!=r['clip_sha256']:raise ValueError(r['id'])

if __name__=='__main__':
    select()
    pilot.infer(WORK)
    measure()
    assess()

