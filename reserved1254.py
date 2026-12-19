from boundary import *
A=Path('outputs/reserved1254')
B=Path('deliverables/Reserved-1254')
def inputs1254():
    rows,x,old,u=base()
    old+=read(OUT2/'metadata.jsonl')
    assert len(old)==770
    a={v['id']:rows[v['id']] for v in read(Path('deliverables/Submission-audit/decisions.jsonl')) if v['bucket']=='protected'}
    m=audit.idx(Path('outputs/review/sample.jsonl'))
    hold={rows[k]['source'] for k,v in m.items() if v['split']=='evaluation'}-{'combined_audio/audio_'+n+'.wav' for n in ('017','038','042')}
    test={k for k,r in a.items() if r['source'] in hold}
    assert len(a)==1254 and not hold.intersection(r['source'] for r in old) and test=={k for k,r in rows.items() if r['source'] in hold}
    return rows,x,old,a,test
def prepare1254():
    rows,x,old,a,test=inputs1254()
    print(len(test),flush=True)
    save(A/'test.jsonl',[r for k,r in a.items() if k in test])
    for r in a.values():check(r)
    save(A/'checks/screened.jsonl',[x[k] for k in a if len(x[k]['active_clusters'])==1 and a[k]['speaker_id']])
    evidence.measure(A)

def references():
    rows,x,old,a,test=inputs1254()
    e=audit.idx(A/'checks/evidence.jsonl')
    targets=audit.idx(A/'targets.jsonl')
    keys=[k for k in targets if audit.clean_support(e[k]) and e[k]['second_match']>=.5 and e[k]['second_match']-e[k]['best_other']>=.05]
    audit.confirm(keys,e,x,a,{})
    save(A/'confirmed.jsonl',e.values())

def new_text():
    rows,x,old,a,test=inputs1254()
    todo=[]
    langs=json.loads((indic.MODEL/'languages.json').read_text(encoding='utf8'))
    for v in read(A/'lid.jsonl'):
        k=v['id'];r=a[k];lang=v['top'][0][0]
        if r['verification']=='no_pair' and confident(v['top']) and lang in langs:
            todo.append(dict(id=k,file=x[k]['file'],prediction=x[k]['prediction'],language=lang,duration=r['duration']))
    save(A/'fresh/screened.jsonl',todo)
    indic.run(A/'fresh')

def package1254():
    rows,x,old,a,test=inputs1254()
    ev=audit.idx(A/'confirmed.jsonl')
    pred=audit.idx(A/'lid.jsonl')
    sr=pairs()
    sr.update(audit.idx(A/'predictions.jsonl'))
    fresh=audit.idx(A/'fresh/indic.jsonl')
    targets=audit.idx(A/'targets.jsonl')
    assert set(pred)==set(targets) and set(targets)<=set(sr)
    conflicts=set(read(A/'gpu-validation.jsonl')[0]['conflicts']) if (A/'gpu-validation.jsonl').exists() else set()
    get=context(rows,[r for r in old if r["id"] in rows],pred)
    actions=[];new=[];held=[];test_ok=[]
    for k in sorted(a,key=lambda j:j not in test):
        r=a[k];check(r)
        issue=structural(r,x[k])
        item=None
        if k in targets:
            item,issue=decide(k,MISS if r['verification']=='no_pair' else MATCH,r,x[k],ev[k],pred[k],sr[k],fresh.get(k),get(r),conflicts)
        elif not issue:
            assert not s.compare(r['text'],sr[k]['tdt'])[1] or (r['duration']<2 and sr[k]['indic_tdt']>.10)
            issue.add('transcript_difference')
        assert bool(issue)!=bool(item)
        split='test' if k in test else 'training' if item else 'exclude'
        actions.append(dict(id=k,source=r['source'],clip_sha256=r['clip_sha256'],split=split,
                            passes=bool(item),reasons=sorted(issue),duration=r['duration']))
        if k in test:
            held.append(dict(id=k,file_name=r['file_name'],source=r['source'],source_sha256=r['source_sha256'],
                             speaker_id=r['speaker_id'],clip_sha256=r['clip_sha256'],duration=r['duration'],
                             split='test',human_verified=False,needs_reference=True))
            if item:test_ok.append(dict(item,split='test',training_tier=None))
        elif item:new.append(dict(item,training_tier='released_reserve',split='training'))
    seen=set();spans=defaultdict(list)
    for r in old+new:
        key=r['source_sha256'],r['channel']
        a0,b=r['source_start'],r['source_end']
        if r['clip_sha256'] in seen or any(a0<d and b>c for c,d in spans[key]):raise ValueError(r['id'])
        spans[key].append((a0,b));seen.add(r['clip_sha256'])
    assert not {r['source_sha256'] for r in held}&{r['source_sha256'] for r in old+new}
    assert not {r['clip_sha256'] for r in held}&seen
    assert len(actions)==1254 and len(held)==204
    save(B/'audit.jsonl',actions)
    save(B/'test-model-drafts.jsonl',test_ok)
    for name,items in [('additional-training',new),('test',held)]:
        meta=B/(name+'.jsonl')
        save(meta,items)
        archive=B/(name+'.zip')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            z.write(meta,'metadata.jsonl')
            for r in items:z.write(check(rows[r['id']]),r['file_name'])
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None and len(z.namelist())==len(items)+1
            for r in items:assert hashlib.sha256(z.read(r['file_name'])).hexdigest()==r['clip_sha256']
    summary=dict(audited=len(actions),added=len(new),previous=len(old),total=len(seen),
        test_clips=len(held),test_recordings=len({r['source'] for r in held}),test_drafts=len(test_ok),
        excluded=1050-len(new),languages=Counter(r['language'] for r in new),
        new_seconds=sum(r['duration'] for r in new),total_seconds=sum(r['duration'] for r in old+new),
        short_new=sum(r['duration']<2 for r in new),human_reference_test=False)
    print(summary)
    (B/'summary.json').write_text(json.dumps(summary,indent=2))

