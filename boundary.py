from recovery2040 import *
import short_pass as sp,speech,evidence
from itertools import groupby
import soundfile as sf,numpy as np
R=Path('outputs/boundary')
OUT2=Path('deliverables/Boundary')
def base():
    rows,g,x,old=inputs()
    old+=read(DEST/'additional/metadata.jsonl')
    sample=audit.idx(Path('outputs/review/sample.jsonl'))
    held={k.split('_')[0] for k,v in sample.items() if v['split']=='evaluation'}
    blocked={r['id'] for r in old}|set(sample)
    assert len(old)==710
    usable=[x[k] for k in rows if k not in blocked and k.split('_')[0] not in held]
    return rows,x,old,usable

def plan():
    rows,x,old,usable=base()
    versions={(r['source'],r['channel']):r['version'] for r in read(speech.OUT/'channels.jsonl')}
    out=[]
    for (sha,ch),group in groupby(sorted(usable,key=lambda r:(r['sha256'],r['channel'],r['start'])),key=lambda r:(r['sha256'],r['channel'])):
        items=list(group)
        def cached(c):
            v=versions.get((items[0]['source'],c))
            return read(speech.OUT/'cache'/f'{sha}-{c}-{v}.json')[0] if v else None
        track=cached(ch);other=cached(1-ch)
        options=list(sp.options(items,track,other,set()))
        blocked=set()
        for r in sorted(options,key=lambda r:(-r['short_count'],abs(5-r['duration']),r['start'])):
            if blocked.intersection(r['parents']) or r['id'] in x:continue
            within=[a for a in items if a['start']<r['end'] and a['end']>r['start']]
            if [v['id'] for v in within]!=r['parents']:continue
            if any(v['start']<r['end'] and v['end']>r['start'] and v['id'] not in r['parents'] for v in x.values() if v['sha256']==sha and v['channel']==ch and v['id'] in rows):continue
            flags=['joined_short']+sorted({f for v in within for f in v['reasons'] if f!='short'})
            keep='id source sha256 channel start end sample_rate duration source_start source_end source_rate speaker_id active_clusters parents'.split()
            out.append(dict({k:r[k] for k in keep},file='boundary/'+r['id']+'.wav',reasons=flags,flags=flags,status='review'))
            blocked.update(r['parents'])
    print('usable',len(usable),'joins',len(out),sum(len(r['parents']) for r in out),sum(r['duration'] for r in out))
    print(Counter(r['source'] for r in out).most_common(8))
    return out

def render():
    out=plan()
    (speech.OUT/'boundary').mkdir(exist_ok=True)
    rows,x,old,u=base()
    for (sha,ch),group in groupby(sorted(out,key=lambda r:(r['sha256'],r['channel'])),key=lambda r:(r['sha256'],r['channel'])):
        items=list(group)
        with (speech.RAW/items[0]['source']).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha
        audio=speech.waveform(items[0],ch)
        for r in items:
            path=speech.OUT/r['file']
            sf.write(path,audio[r['start']:r['end']],16000,subtype='PCM_16')
            wav,sr=sf.read(path,dtype='int16')
            for k in r['parents']:
                t=x[k];seg,_=sf.read(check(rows[k]),dtype='int16')
                assert np.array_equal(seg,wav[t['start']-r['start']:t['end']-r['start']])
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            r.update(clip_sha256=digest,prediction={'clip_sha256':digest},file_name=r['file'])
    save(R/'checks/screened.jsonl',out)
    evidence.measure(R)

def support():
    import sherpa_onnx as so
    rows,x,old,u=base()
    sample=audit.idx(Path('outputs/review/sample.jsonl'))
    candidates=audit.idx(R/'checks/screened.jsonl')
    ev=audit.idx(R/'checks/evidence.jsonl')
    pool=audit.idx(Path('outputs/sravaani-remaining/checks/evidence.jsonl'))
    pool.update(audit.idx(W/'expanded.jsonl'))
    pool.update(audit.idx(D/'short_evidence.jsonl'))
    pool.update(ev)
    x.update(candidates)
    groups=defaultdict(list)
    for k in pool:
        t=x[k]
        groups[t['sha256'],t['channel']].append(k)
    model=so.SpeakerEmbeddingExtractor(so.SpeakerEmbeddingExtractorConfig(model=speech.EMB,num_threads=1))
    cache={}
    def vector(k):
        if k not in cache:
            f=speech.OUT/x[k]['file']
            assert hashlib.sha256(f.read_bytes()).hexdigest()==pool[k]['clip_sha256']
            cache[k]=evidence.embedding(model,sf.read(f,dtype='float32')[0])
        return cache[k]
    selected=[]
    for k,r in candidates.items():
        e=ev[k]
        if not audit.clean_support(e) or ('verify_channel' in r['flags'] and e.get('opposite_speech',1)>0):continue
        audio=sf.read(speech.OUT/r['file'],dtype='float32')[0]
        if np.sqrt(np.mean(audio*audio))<.002 or np.mean(np.abs(audio)>=.999)>.005:continue
        if vector(k) is None:continue
        pos=[];neg=[]
        for j in groups[r['sha256'],r['channel']]:
            t=x[j]
            if r['start']<t['end'] and t['start']<r['end']:continue
            same=t['speaker_id']==r['speaker_id']
            if same and (j in sample or j not in rows or t['duration']<2 or
               set(t['reasons'])-{'verify_channel','check_clustering'} or not audit.clean_support(pool[j])):continue
            if vector(j) is None:continue
            (pos if same else neg).append((float(vector(k)@vector(j)),j))
        pos.sort(reverse=True)
        e.update(reference_ids=[j for _,j in pos[:2]],second_match=pos[1][0] if len(pos)>1 else -1,
                 best_other=max([e['best_other']]+[v for v,_ in neg]))
        if sp.passes(e,r['flags']):selected.append(r)
    print('supported',len(selected),flush=True)
    save(R/'evidence.jsonl',ev.values())
    save(R/'selection.jsonl',selected)

def transcribe_new():
    folder=R
    s.pilot.DATA=speech.OUT
    s.pilot.infer(folder)
def languages():
    targets=read(R/'selection.jsonl')
    rows,x,old,u=base()
    engine=lid.Detector()
    contexts=lid.context_map(list(rows.values()))
    preds=[];todo=[]
    langs=json.loads((indic.MODEL/'languages.json').read_text(encoding='utf8'))
    for r in targets:
        k=r['id'];digest=r['clip_sha256']
        top=engine.predict(speech.OUT/r['file'],digest)
        channel=list({contexts[j] for j in r['parents'] if j in contexts})
        lang=top[0][0]
        preds.append(dict(id=k,clip_sha256=digest,top=top,channel=channel,weights_sha256=lid.WEIGHTS))
        save(R/'lid.jsonl',preds)
        if confident(top) and lang in langs and not set(channel)-{lang}:
            todo.append(dict(r,language=lang,prediction={'clip_sha256':digest,'text':''}))
    save(R/'screened.jsonl',todo)
    print(len(todo),'confident',flush=True)
    indic.run(R)

def singles():
    rows,x,old,u=base()
    dec=audit.idx(DEST/'decisions.jsonl')
    c=pairs()
    pred=audit.idx(D/'lid.jsonl')
    pred.update(audit.idx(W/'lid.jsonl'))
    ev=audit.idx(D/'short_evidence.jsonl')
    ev.update(audit.idx(W/'expanded.jsonl'))
    get=context(rows,old,pred)
    accepted=[];status=[]
    for r in u:
        k=r['id']
        if not 1<=r['duration']<2:continue
        item=None
        flags=structural(rows[k],r)
        if k in dec and not dec[k]['accepted']:flags.update(dec[k]['flags'])
        if not flags:
            if k not in c or c[k]['indic_tdt'] is None or c[k]['indic_tdt']>.10:flags.add('short_text_difference')
            elif k not in ev or k not in pred:flags.add('missing_evidence')
            else:
                item,flags=decide(k,SHORT,rows[k],r,ev[k],pred[k],c[k],None,get(rows[k]),set())
        if item:
            item.update(training_tier='short_context_confirmed')
            accepted.append(item)
        status.append(dict(id=k,duration=r['duration'],flags=sorted(flags),eligible=bool(item)))
    print('singles',len(status),len(accepted))
    save(R/'short.jsonl',accepted)
    save(R/'short-status.jsonl',status)

def alignment():
    # Locate the nonblank Indic tokens in each source turn, including the short component.
    import onnxruntime as ort
    cfg=ort.SessionOptions()
    cfg.intra_op_num_threads=2
    cfg.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    def model(name):
        return ort.InferenceSession(str(indic.MODEL/name),cfg,providers=['CPUExecutionProvider'])
    enc,dec=model('encoder.onnx'),model('ctc_decoder.onnx')
    bank=np.fromfile(indic.MODEL/'mel_filters.f32',dtype='<f4').reshape(257,80)
    langs=json.loads((indic.MODEL/'languages.json').read_text(encoding='utf8'))
    rows,x,old,u=base()
    pred=audit.idx(R/'predictions.jsonl')
    items=audit.idx(R/'selection.jsonl')
    output=[]
    for ref in read(R/'indic.jsonl'):
        k=ref['id'];r=items[k]
        if not s.compare(ref['text'],pred[k]['tdt'])[1]:continue
        samples,sr=sf.read(speech.OUT/r['file'],dtype='float32')
        features=indic.features(samples,bank)
        outs=enc.run(None,{'audio_signal':features,'length':np.array([features.shape[2]],np.int64)})
        hidden=next(t for t in outs if t.ndim==3)
        if hidden.shape[1]!=1024:hidden=hidden.transpose(0,2,1)
        scores=dec.run(None,{'encoder_output':hidden})[0][0]
        lang=langs[ref['language']]
        assert indic.ctc(scores,lang)==ref['text']
        ids=scores[:,lang['ids']].argmax(-1)
        times=[(i+.5)*r['duration']/len(ids) for i,j in enumerate(ids) if j!=256 and
               (not i or ids[i-1]!=j) and s.normalize(lang['tokens'][j])]
        counts=[sum(x[a]['start']<=r['start']+t*16000<x[a]['end'] for t in times) for a in r['parents']]
        output.append(dict(id=k,times=times,parent_counts=counts))
        save(R/'alignment.jsonl',output)
    save(R/'alignment.jsonl',output)

def export():
    rows,x,old,u=base()
    ev=audit.idx(R/'evidence.jsonl')
    candidates=audit.idx(R/'checks/screened.jsonl')
    pred=audit.idx(R/'predictions.jsonl')
    languages=audit.idx(R/'lid.jsonl')
    refs=audit.idx(R/'indic.jsonl')
    align=audit.idx(R/'alignment.jsonl')
    assert set(languages)==set(pred)==set(audit.idx(R/'selection.jsonl'))
    chosen=[];decisions=[]
    def assess(k,r):
        if k not in pred:return 'audio_or_speaker'
        v=languages[k]
        if not confident(v['top']):return 'uncertain_language'
        if k not in refs:return 'unsupported_or_channel_conflict'
        ref=refs[k];p=pred[k];e=ev[k];lang=ref['language']
        assert r['clip_sha256']==e['clip_sha256']==ref['clip_sha256']==p['clip_sha256']==v['clip_sha256']
        assert lang==v['top'][0][0] and sp.passes(e,r['flags']) and len(e['reference_ids'])==2
        d,ok=s.compare(ref['text'],p['tdt'])
        if not ok:return 'disagreement'
        for text in (p['tdt'],ref['text']):
            if not s.script_ok(text,lang) or s.repeated(text) or '<unk>' in text or '\ufffd' in text:return 'integrity'
            if len(s.normalize(text))/r['duration']>25:return 'character_rate'
        a=align[k];times=a['times']
        if not all(a['parent_counts']):return 'uncovered_turn'
        if max(times[0],r['duration']-times[-1])>max(.65,.20*r['duration']):return 'uncovered_edge'
        if any(b-a>1.5 for a,b in zip(times,times[1:])):return 'internal_gap'
        item={key:val for key,val in r.items() if key not in ('prediction','file','flags','status','reasons','file_name')}
        item.update(file_name='audio/'+k+'.wav',original_sha256=r['sha256'],source_sha256=r['sha256'],
                    route='silver',training_tier='resegmented',label_type='silver',human_verified=False,
                    verification='model_verified',model_verified=True,needs_review=False,resolved_flags=r['flags'],
                    reasons=[],text=ref['text'],model='IndicConformer-CTC',revision=indic.REV,
                    language=lang,language_score=v['top'][0][1],language_model='MMS LID 126 Q4',routing='audio_lid',
                    independent_lid=v,independent_difference=d,validator='SraVaani 1.0 ONNX TDT',
                    validator_text=p['tdt'],validator_threshold=.25,local_evidence=e,indic_ctc_alignment=a)
        chosen.append(item)
        return 'accepted'
    for k,r in candidates.items():
        decisions.append(dict(id=k,parents=r['parents'],decision=assess(k,r)))
    used={j for r in chosen for j in r['parents']}
    shorts=read(R/'short.jsonl')
    for r in shorts:
        if r['id'] not in used:chosen.append(r)
    spans=defaultdict(list);seen=set()
    for r in old+chosen:
        key=r['source_sha256'],r['channel']
        a,b=r['source_start'],r['source_end']
        if r['clip_sha256'] in seen or any(a<d and b>c for c,d in spans[key]):raise ValueError(r['id'])
        spans[key].append((a,b));seen.add(r['clip_sha256'])
    OUT2.mkdir(exist_ok=True)
    save(OUT2/'decisions.jsonl',decisions)
    save(OUT2/'metadata.jsonl',chosen)
    save(OUT2/'short-status.jsonl',[dict(r,incorporated_in_join=r['id'] in used) for r in read(R/'short-status.jsonl')])
    with zipfile.ZipFile(OUT2/'additional-training.zip','w',zipfile.ZIP_DEFLATED) as z:
        z.write(OUT2/'metadata.jsonl','metadata.jsonl')
        for r in chosen:
            path=speech.OUT/candidates[r['id']]['file'] if r['id'] in candidates else check(r)
            z.write(path,r['file_name'])
    with zipfile.ZipFile(OUT2/'additional-training.zip') as z:
        assert z.testzip() is None and len(z.namelist())==len(chosen)+1
        for r in chosen:assert hashlib.sha256(z.read(r['file_name'])).hexdigest()==r['clip_sha256']
    summary=dict(joins=Counter(d['decision'] for d in decisions),tiers=Counter(r['training_tier'] for r in chosen),
        standalone_eligible=len(shorts),incorporated=len(used.intersection(r['id'] for r in shorts)),
        languages=Counter(r['language'] for r in chosen),new_seconds=sum(r['duration'] for r in chosen),
        previous=len(old),added=len(chosen),total=len(seen),total_seconds=sum(r['duration'] for r in old+chosen))
    (OUT2/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary)
