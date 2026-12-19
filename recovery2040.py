from recover957 import *
import indic
W=Path('outputs/recovery2040')
DEST=Path('deliverables/Recovery-2040')
SHORT='short58'
MATCH='matched473'
MISS='missing1509'
def inputs():
    rows,_=load()
    groups={v['id']:SHORT for v in read(OUT/'short-candidates.jsonl')}
    for label,name in [('prior_agreement_held',MATCH),('no_usable_pair',MISS)]:
        groups.update({r['id']:name for r in read(Path('deliverables/Submission-audit/decisions.jsonl')) if r['bucket']==label})
    orig=audit.idx(audit.PRIOR/'screened.jsonl')
    protected=prior_sets()+read(OUT/'metadata.jsonl')
    sample=audit.idx(Path('outputs/review/sample.jsonl'))
    held={k.split('_')[0] for k,v in sample.items() if v['split']=='evaluation'}
    assert len(protected)==510 and Counter(groups.values())=={SHORT:58,MATCH:473,MISS:1509}
    assert not set(groups)&({r['id'] for r in protected}|set(sample)) and not any(k.split('_')[0] in held for k in groups)
    return rows,groups,orig,protected

def structural(r,x):
    flags=precheck(r,x)-{'short','short_context'}
    if r['duration']<1:flags.add('under_one_second')
    return flags

def acoustic():
    rows,g,orig,_=inputs()
    pool=audit.idx(Path('outputs/sravaani-remaining/checks/evidence.jsonl'))
    pool.update(audit.idx(D/'short_evidence.jsonl'))
    ids=[k for k in g if not structural(rows[k],orig[k])]
    missing=[orig[k] for k in ids if k not in pool]
    print(len(ids),len(missing),flush=True)
    save(W/'checks/screened.jsonl',missing)
    audit.measure(W)
    pool.update(audit.idx(W/'checks/evidence.jsonl'))
    prior=audit.idx(audit.PRIOR/'checks/evidence.jsonl')
    for k in ids:
        if k in prior:pool[k]['best_other']=max(pool[k]['best_other'],prior[k]['best_other'])
    sample=audit.idx(Path('outputs/review/sample.jsonl'))
    selected=audit.idx(audit.D/'screened.jsonl')
    audit.confirm(ids,pool,orig,selected,sample)
    save(W/'speaker.jsonl',[pool[k] for k in ids])

def acoustic_flags(x,e):
    flags=set(x['flags'])
    failed=set()
    if not audit.clean_support(e):failed.add('acoustic_support')
    if 'verify_channel' in flags and e.get('opposite_speech',1)>0:failed.add('channel_conflict')
    if 'check_speech' in flags and (e['speech_coverage']<.9 or max(t['no_speech'] for t in x['prediction']['spans'])>=.90):
        failed.add('speech_conflict')
    if flags&{'verify_channel','joined_short','check_clustering'} and (
            len(e.get('reference_ids',[]))<2 or e['second_match']<.50 or e['second_match']-e['best_other']<.05):
        failed.add('speaker_support')
    return failed

def prepare():
    rows,g,x,old=inputs()
    e=audit.idx(W/'speaker.jsonl')
    selected=[]
    for k,label in g.items():
        r=rows[k]
        check(r)
        if structural(r,x[k]) or acoustic_flags(x[k],e[k]):continue
        if label!=SHORT:selected.append(r)
    print(Counter((g[r['id']],r['duration']<2) for r in selected),flush=True)
    save(W/'selection.jsonl',selected)

def expanded_speaker():
    # Rebuild both positive and competing scores on the same reference pool.
    import speech,sherpa_onnx as so,soundfile as sf
    from evidence import embedding
    rows,g,x,old=inputs()
    ev=audit.idx(W/'speaker.jsonl')
    pool=audit.idx(Path('outputs/sravaani-remaining/checks/evidence.jsonl'))
    pool.update(audit.idx(D/'short_evidence.jsonl'))
    pool.update(ev)
    sample=audit.idx(Path('outputs/review/sample.jsonl'))
    selected=audit.idx(audit.D/'screened.jsonl')
    model=so.SpeakerEmbeddingExtractor(so.SpeakerEmbeddingExtractorConfig(model=speech.EMB,num_threads=1))
    cache={}
    def vec(k):
        if k not in cache:
            path=audit.ROOT/x[k]['file']
            if hashlib.sha256(path.read_bytes()).hexdigest()!=pool[k]['clip_sha256']:raise ValueError(k)
            cache[k]=embedding(model,sf.read(path,dtype='float32')[0])
        return cache[k]
    channels=defaultdict(list)
    for k in pool:
        channels[x[k]['sha256'],x[k]['channel']].append(k)
    for k,e in ev.items():
        t=x[k]
        if not set(t['flags'])&{'verify_channel','joined_short','check_clustering'}:continue
        if acoustic_flags(t,e)-{'speaker_support'}:continue
        pos=[];neg=[]
        for j in channels[t['sha256'],t['channel']]:
            u=x[j]
            if j==k or not (u['end']<=t['start'] or t['end']<=u['start']):continue
            same=u['speaker_id']==t['speaker_id']
            if same and (j in sample or j not in selected or u['duration']<2 or
              set(u['reasons'])-{'check_clustering','verify_channel'} or not audit.clean_support(pool[j])):continue
            if vec(k) is None or vec(j) is None:continue
            (pos if same else neg).append((float(vec(k)@vec(j)),j))
        pos.sort(reverse=True)
        e.update(reference_ids=[j for _,j in pos[:2]],clean_support_count=len(pos),
                 second_match=pos[1][0] if len(pos)>1 else -1,
                 best_other=max([e['best_other']]+[v for v,_ in neg]))
    save(W/'expanded.jsonl',ev.values())


def stage2():
    rows,g,x,old=inputs()
    ev=audit.idx(W/'expanded.jsonl')
    ready=[rows[k] for k,e in ev.items() if g[k]!=SHORT and not acoustic_flags(x[k],e)]
    print(Counter(g[r['id']] for r in ready),flush=True)
    prev=audit.idx(W/'predictions.jsonl')
    todo=[r for r in ready if r['id'] not in prev]
    save(W/'additional/selection.jsonl',todo)
    save(W/'pool.jsonl',ready)
    if todo:s.pilot.infer(W/'additional')
    else:save(W/'additional/predictions.jsonl',[])

def lid_full():
    rows,g,x,old=inputs()
    targets=read(W/'pool.jsonl')
    lid.audit(list(rows.values()),targets,DATA,W)

def regenerate():
    rows,g,x,old=inputs()
    langs=json.loads((indic.MODEL/'languages.json').read_text(encoding='utf8'))
    todo=[]
    for v in read(W/'lid.jsonl'):
        k=v['id']
        if g[k]!=MISS:continue
        code=v['top'][0][0]
        if code in langs and confident(v['top']):
            todo.append(dict(id=k,file=x[k]['file'],prediction=x[k]['prediction'],language=code,duration=rows[k]['duration']))
    save(W/'fresh/screened.jsonl',todo)
    indic.run(W/'fresh')

def context(rows,old,pred):
    # Use nearby same-speaker, same-channel labels from independently scored turns
    # or the existing protected training sets. Never borrow from evaluation.
    group=defaultdict(list)
    refs={r['id']:r['language'] for r in old if r['duration']>=2 and r['language_score']>=.85}
    for k,v in pred.items():
        r=rows[k]
        if r['duration']>=2 and confident(v['top']) and v['top'][0][0]==r['hint'] and v['channel_hint'] in (None,r['hint']):
            refs[k]=r['hint']
    for k,l in refs.items():
        r=rows[k]
        group[r['source_sha256'],r['channel'],r['speaker_id']].append((k,l))
    def get(r):
        close=[]
        for k,l in group[r['source_sha256'],r['channel'],r['speaker_id']]:
            a=rows[k]
            gap=max(a['source_start']-r['source_end'],r['source_start']-a['source_end'])
            if 0<=gap<=60*r['source_rate']:close.append((gap,k,l))
        return [(k,l) for _,k,l in sorted(close)[:4]]
    return get

def decide(k,label,r,x,e,v,p,new,refs,conflicts):
    issues=structural(r,x)
    if not issues:issues.update(acoustic_flags(x,e))
    if issues:return None,issues
    if not (r['clip_sha256']==e['clip_sha256']==v['clip_sha256']==p['clip_sha256']==x['prediction']['clip_sha256']
            and v['weights_sha256']==lid.WEIGHTS and r['speaker_id']==x['speaker_id']):
        raise ValueError(k)
    lang,score=v['top'][0]
    if not confident(v['top']):issues.add('uncertain_language')
    if v['channel_hint'] not in (None,lang):issues.add('channel_conflict')
    if r['clip_sha256'] in conflicts:issues.add('gpu_conflict')
    if label==MISS:
        if not new:return None,issues or {'no_supported_language'}
        if new['clip_sha256']!=r['clip_sha256'] or new['language']!=lang or new['revision']!=indic.REV:
            raise ValueError(k)
        text=new['text']
    else:
        if lang!=r['hint']:issues.add('language_conflict')
        text=r['text']
        if r['revision']!=indic.REV:raise ValueError(k)
    short=r['duration']<2
    threshold=.10 if short else .25
    d,agree=s.compare(text,p['tdt'])
    if not agree or d>threshold:issues.add('transcript_difference')
    if short:
        if len(refs)<2 or any(l!=lang for j,l in refs):issues.add('short_context')
        if not s.compare(text,p['ctc'])[1]:issues.add('decoder_conflict')
    if issues:return None,issues
    issues.update(s.quality(dict(r,text=text,language=lang),x,e,d,p['tdt'],None,
                            language_resolved=True,short_audit=short))
    if len(s.normalize(text))/r['duration']>25:issues.add('indic_character_rate')
    if issues:return None,issues
    item=dict(r,route='silver',training_tier=label,verification='model_verified',model_verified=True,
              needs_review=False,human_verified=False,label_type='silver',resolved_flags=r['reasons'],reasons=[],
              original_language=r['language'],original_routing=r['routing'],whisper_language_score=r['language_score'],
              language=lang,language_score=score,routing='audio_lid',language_model='MMS LID 126 Q4',
              independent_lid=v,nearby_turns=[j for j,l in refs],local_evidence=e,
              text=text,model='IndicConformer-CTC',revision=indic.REV,hint=lang,
              whisper_indic_difference=s.compare(text,r['whisper_text'])[0],independent_difference=d,
              validator='SraVaani 1.0 ONNX TDT',validator_text=p['tdt'],validator_threshold=threshold,
              short_turn=short,whisper_alignment_target='whisper_text')
    return item,issues

def finalize(only_short=False):
    rows,g,x,old=inputs()
    e=audit.idx(W/'expanded.jsonl')
    pred=audit.idx(D/'lid.jsonl')
    sr=pairs()
    fresh={};conflicts=set()
    if not only_short:
        pred.update(audit.idx(W/'lid.jsonl'))
        sr.update(audit.idx(W/'predictions.jsonl'))
        sr.update(audit.idx(W/'additional/predictions.jsonl'))
        fresh=audit.idx(W/'fresh/indic.jsonl')
        if (W/'gpu-validation.jsonl').exists():conflicts.update(read(W/'gpu-validation.jsonl')[0]['conflicts'])
    get=context(rows,old,pred)
    actions=[];chosen=[]
    for k,label in g.items():
        if only_short and label!=SHORT:continue
        r=rows[k]
        item,why=decide(k,label,r,x[k],e.get(k),pred.get(k),sr.get(k),fresh.get(k),get(r),conflicts)
        if item:chosen.append(item)
        actions.append(dict(id=k,clip_sha256=r['clip_sha256'],group=label,accepted=bool(item),flags=sorted(why),
                            language_top=pred[k]['top'] if k in pred else None,
                            sravaani=sr[k]['tdt'] if k in sr else None,
                            indic=fresh[k]['text'] if k in fresh else r['text']))
    print(Counter(r['training_tier'] for r in chosen),Counter(f for a in actions for f in a['flags']))
    if only_short:return
    assert len(actions)==2040 and all(bool(a['flags'])!=a['accepted'] for a in actions)
    dest=DEST/'additional'
    dest.mkdir(exist_ok=True,parents=True)
    save(DEST/'decisions.jsonl',actions)
    save(dest/'metadata.jsonl',chosen)
    seen=set();spans=defaultdict(list)
    for r in old+chosen:
        key=r['source_sha256'],r['channel']
        a,b=r['source_start'],r['source_end']
        if r['clip_sha256'] in seen or any(a<d and b>c for c,d in spans[key]):raise ValueError(r['id'])
        spans[key].append((a,b));seen.add(r['clip_sha256'])
    with zipfile.ZipFile(DEST/'additional-training.zip','w',zipfile.ZIP_DEFLATED) as z:
        z.write(dest/'metadata.jsonl','metadata.jsonl')
        for r in chosen:z.write(check(r),r['file_name'])
    with zipfile.ZipFile(DEST/'additional-training.zip') as z:
        if z.testzip() or len(z.namelist())!=len(chosen)+1:raise ValueError('Bad ZIP')
        for r in chosen:
            if hashlib.sha256(z.read(r['file_name'])).hexdigest()!=r['clip_sha256']:raise ValueError(r['id'])
    summary=dict(audited=Counter(g.values()),accepted=Counter(r['training_tier'] for r in chosen),
                 added=len(chosen),previous=len(old),total=len(seen),languages=Counter(r['language'] for r in chosen),
                 short_turns=sum(r['short_turn'] for r in chosen),new_seconds=sum(r['duration'] for r in chosen),
                 all_seconds=sum(r['duration'] for r in old+chosen),fresh_indic=len(fresh))
    (DEST/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary)
