from reserved1254 import *
import sherpa_onnx as so
F=Path('outputs/alt34')
Z=Path('deliverables/Speaker-34')
def setup():
    rows,x,old,a,test=inputs1254()
    old+=read(B/'additional-training.jsonl')
    used={r['id'] for r in old}|{k for r in old for k in r.get('parents',[])}
    assert len(old)==961
    pool={}
    for f in [Path('outputs/sravaani-remaining/checks/evidence.jsonl'),D/'speaker.jsonl',D/'short_evidence.jsonl',W/'expanded.jsonl',A/'confirmed.jsonl']:
        pool.update(audit.idx(f))
    remaining={k:r for k,r in rows.items() if k not in used|test}
    c=pairs()
    targets={}
    for k,r in remaining.items():
        if structural(r,x[k]) or k not in pool:continue
        if acoustic_flags(x[k],pool[k])-{'speaker_support'}:continue
        if not set(x[k]['flags'])&{'check_clustering','verify_channel','joined_short'}:continue
        if k in c and (not c[k]['match'] or r['duration']<2 and c[k]['indic_tdt']>.1):continue
        targets[k]=r
    return rows,x,old,test,pool,remaining,targets
def extract():
    rows,x,old,test,pool,remaining,targets=setup()
    channels={(r['source'],r['channel']) for r in targets.values()}
    refs=[k for k,r in rows.items() if k in pool and k not in test and (r['source'],r['channel']) in channels
          and r['speaker_id'] and audit.clean_support(pool[k]) and r['duration']>=2 and len(x[k]['active_clusters'])==1]
    ids=sorted(set(refs)|set(targets))
    print(len(remaining),len(targets),len(ids),Counter(v['verification'] for v in targets.values()),flush=True)
    F.mkdir(exist_ok=True)
    assert hashlib.sha256(Path('models/alt34.onnx').read_bytes()).hexdigest()=='ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b'
    model=so.SpeakerEmbeddingExtractor(so.SpeakerEmbeddingExtractorConfig(model='models/alt34.onnx',num_threads=2))
    for k in ids:
        path=F/(k+'.npy')
        if path.exists():continue
        r=rows[k]
        assert pool[k]['clip_sha256']==r['clip_sha256']
        vec=evidence.embedding(model,sf.read(check(r),dtype='float32')[0])
        if vec is not None:np.save(path,vec/np.linalg.norm(vec))
    save(F/'refs.jsonl',[dict(id=k) for k in refs])

def classify():
    rows,x,old,test,pool,remaining,targets=setup()
    refs=defaultdict(list)
    for a in read(F/'refs.jsonl'):
        k=a['id'];r=rows[k]
        refs[r['source'],r['channel']].append(k)
    vec={p.stem:np.load(p) for p in F.glob('*.npy')}
    decisions=[]
    for k,r in targets.items():
        if k not in vec:raise ValueError(k)
        by=defaultdict(list)
        for j in refs[r['source'],r['channel']]:
            u=rows[j]
            if j not in vec or (u['source_start']<r['source_end'] and u['source_end']>r['source_start']):continue
            by[u['speaker_id']].append((float(vec[k]@vec[j]),j))
        scores=[]; reasons=[]
        for speaker,vals in by.items():
            vals.sort(reverse=True)
            centroid=np.mean([vec[j] for _,j in vals],axis=0)
            scores.append((float(vec[k]@centroid/np.linalg.norm(centroid)),speaker,vals))
        scores.sort(reverse=True)
        speaker=r['speaker_id']
        same=sorted(by.get(speaker,[]),reverse=True)
        other=max([v for label,vs in by.items() if label!=speaker for v,j in vs],default=-1.)
        second=same[1][0] if len(same)>1 else -1.
        if second<.5 or second-other<.05:reasons.append('weak_or_ambiguous')
        if not scores or scores[0][1]!=speaker or (len(scores)>1 and scores[0][0]-scores[1][0]<.05):reasons.append('centroid_conflict')
        if len(same)>1 and vec[same[0][1]]@vec[same[1][1]]<.5:reasons.append('inconsistent_references')
        if pool[k]['best_other']>=.5 and pool[k]['best_other']>pool[k]['second_match']+.05:reasons.append('prior_conflict')
        decisions.append(dict(id=k,clip_sha256=r['clip_sha256'],second_match=second,best_other=other,
             reference_ids=[j for v,j in same[:2]],centroid_scores=[(a,b) for a,b,_ in scores],flags=reasons))
    save(F/'speaker.jsonl',decisions)
    print(Counter((targets[d['id']]['verification'],not d['flags']) for d in decisions))
    print(Counter(f for d in decisions for f in d['flags']))
def preds():
    p=pairs()
    for path in (W/'predictions.jsonl',W/'additional/predictions.jsonl',A/'predictions.jsonl'):
        p.update(audit.idx(path))
    return p
def lang():
    rows,x,old,test,pool,remaining,t=setup()
    ids=[a['id'] for a in read(F/'speaker.jsonl') if not a['flags']]
    contexts=lid.context_map([v for k,v in rows.items() if k not in test])
    known={}
    for path in (D,A,W):
        known.update(audit.idx(path/'lid.jsonl'))
        for k in ids:
            r=rows[k]
            cache=path/'cache'/lid.WEIGHTS[:16]/(r['clip_sha256']+'.json')
            if cache.exists():known[k]=dict(id=k,top=read(cache)[0]['top'],weights_sha256=lid.WEIGHTS,clip_sha256=r['clip_sha256'])
    print('missing language',len(set(ids)-set(known)),flush=True)
    if set(ids)-set(known):
        engine=lid.Detector()
        for k in set(ids)-set(known):
            r=rows[k]
            known[k]=dict(id=k,top=engine.predict(check(r),r['clip_sha256']),clip_sha256=r['clip_sha256'],weights_sha256=lid.WEIGHTS)
    out=[];todo=[];fresh=[];p=preds()
    langs=json.loads((indic.MODEL/'languages.json').read_text(encoding='utf8'))
    for k in ids:
        v=known[k];r=rows[k];code=v['top'][0][0]
        out.append(dict(v,channel_hint=contexts.get(k),original_hint=r['hint']))
        if not confident(v['top']) or contexts.get(k) not in (None,code) or r['hint'] not in (None,code):continue
        if r['verification']=='no_pair':
            if code not in langs:continue
            fresh.append(dict(id=k,file=x[k]['file'],prediction=x[k]['prediction'],language=code,duration=r['duration']))
        if k not in p:todo.append(r)
    save(F/'lid.jsonl',out)
    save(F/'selection.jsonl',todo)
    save(F/'fresh/screened.jsonl',fresh)
    print('new inference',len(todo),len(fresh),flush=True)

def export_alt():
    rows,x,old,test,pool,remaining,t=setup()
    spk=audit.idx(F/'speaker.jsonl')
    p=preds()
    if (F/'selection.jsonl').stat().st_size:p.update(audit.idx(F/'predictions.jsonl'))
    fresh=audit.idx(F/'fresh/indic.jsonl')
    known={}
    for path in (D,A,W,F):known.update(audit.idx(path/'lid.jsonl'))
    get=context(rows,[r for r in old if r['id'] in rows],{k:v for k,v in known.items() if k not in test})
    items=[];actions=[]
    for k,d in spk.items():
        r=t[k];issues=set(d['flags']);item=None
        if not issues:
            v=known[k]
            if not confident(v['top']):issues.add('uncertain_language')
            if r['hint'] not in (None,v['top'][0][0]) or v['channel_hint'] not in (None,v['top'][0][0]):issues.add('language_conflict')
            if k not in p:issues.add('no_pair')
        if not issues:
            e=dict(pool[k],**{f:d[f] for f in ('second_match','best_other','reference_ids','centroid_scores')})
            e.update(embedding_model='WeSpeaker ResNet34 LM',prior_second_match=pool[k]['second_match'],prior_best_other=pool[k]['best_other'])
            label=MISS if r['verification']=='no_pair' else MATCH
            item,issues=decide(k,label,r,x[k],e,v,p[k],fresh.get(k),get(r),set())
        if item:items.append(dict(item,training_tier='alt_speaker'))
        actions.append(dict(id=k,accepted=bool(item),reasons=sorted(issues)))
    Z.mkdir(exist_ok=True)
    save(Z/'audit.jsonl',actions)
    save(Z/'metadata.jsonl',items)
    seen=set();spans=defaultdict(list)
    for r in old+items:
        key=r['source_sha256'],r['channel']
        a,b=r['source_start'],r['source_end']
        if r['clip_sha256'] in seen or any(a<d and b>c for c,d in spans[key]):raise ValueError(r['id'])
        spans[key].append((a,b));seen.add(r['clip_sha256'])
    assert not {rows[k]['source_sha256'] for k in test}&{r['source_sha256'] for r in items+old}
    if items:
        with zipfile.ZipFile(Z/'additional-training.zip','w',zipfile.ZIP_DEFLATED) as z:
            z.write(Z/'metadata.jsonl','metadata.jsonl')
            for r in items:z.write(check(rows[r['id']]),r['file_name'])
        with zipfile.ZipFile(Z/'additional-training.zip') as z:
            assert not z.testzip() and len(z.namelist())==len(items)+1
            for r in items:
                assert hashlib.sha256(z.read(r['file_name'])).hexdigest()==r['clip_sha256']
                assert r['duration']>=1 and r['independent_difference']<=r['validator_threshold']
    summary=dict(remaining=len(remaining),rechecked=len(spk),passed_speaker=sum(not d['flags'] for d in spk.values()),
                 previous=len(old),added=len(items),total=len(seen),languages=Counter(r['language'] for r in items),
                 new_seconds=sum(r['duration'] for r in items),total_seconds=sum(r['duration'] for r in old+items),
                 short=sum(r['duration']<2 for r in items))
    print(summary)
    (Z/'summary.json').write_text(json.dumps(summary,indent=2))
