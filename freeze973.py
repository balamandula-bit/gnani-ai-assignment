"""Build the private, frozen assignment release from the original local run artifacts."""
from alt34 import *
from build_explorer import peaks
from validate import normalize,distance
import io,wave
OUTPUT=Path('deliverables/Submission')
def build():
    rows,x,old,test,pool,rem,t=setup()
    train=old+read(Z/'metadata.jsonl')
    assert len(train)==973 and len(test)==204 and len(rows)==5585
    assert not {r['source_sha256'] for r in train}&{rows[k]['source_sha256'] for k in test}
    warnings=audit.idx(Path('deliverables/Language-audit-204/language-flags.jsonl'))
    held=audit.idx(B/'test.jsonl')
    seen=set();intervals=defaultdict(list)
    for r in train:
        k=r['id']
        r['review_first']=warnings.get(k,{}).get('flags',[])
        if r['needs_review'] and not r['review_first']:r['review_first']=['prior_review']
        r['needs_review']=bool(r['review_first'])
        r['default_training']=not r['needs_review']
        r.setdefault('validator','Whisper Large V3')
        r.setdefault('validator_text',r.get('whisper_text',''))
        r.setdefault('validator_threshold',.25 if r['training_tier']=='extended' else .20)
        assert normalize(r['text']) and normalize(r['validator_text']) and r['speaker_id'] and not r['human_verified']
        assert abs(distance(r['text'],r['validator_text'])-r['independent_difference'])<1e-6,k
        assert r['independent_difference']<=r['validator_threshold'] and r['duration']>=1
        key=r['source_sha256'],r['channel']
        a,b=r['source_start'],r['source_end']
        assert not any(a<d and b>c for c,d in intervals[key]) and r['clip_sha256'] not in seen
        intervals[key].append((a,b));seen.add(r['clip_sha256'])
        r['split']='review_first' if r['needs_review'] else 'train'
        r['file_name']='audio/'+k+'.wav'
        r.setdefault('language_guess','und')
        r.setdefault('whisper_text','')
        r.setdefault('text_issue',None)
        r.setdefault('resolved_flags',[])
        r.setdefault('hint',r['language'])
        rows[k]=r
    assert len(rows)==5632 and sum(r['default_training'] for r in train)==951
    for k in test:rows[k]['route']='reserved'
    for r in rows.values():
        if r['id'] not in test and r['route']=='reserved':r['route']='review'
    def blob(r):
        path=speech.OUT/'boundary'/(r['id']+'.wav') if r.get('training_tier')=='resegmented' else DATA/r['file_name']
        raw=path.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==r['clip_sha256']
        return raw
    OUTPUT.mkdir(parents=True,exist_ok=True)
    cards={}
    for k,r in rows.items():
        raw=blob(r)
        card={key:r.get(key) for key in 'id file_name source speaker_id channel duration text language language_score language_guess route reasons resolved_flags text_issue whisper_text hint routing independent_difference verification model_verified human_verified clip_sha256 source_start source_rate source_end training_tier independent_lid review_first default_training'.split()}
        if r.get('validator','').startswith('SraVaani'):card['validator_text']=r['validator_text']
        card['peaks']=peaks(raw,dict(r,start=0,end=round(16000*r['duration'])))
        cards[k]=card
    def lines(items):return ''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in items)
    for name,items in [('ASR-Training-Dataset',train),('Review-all',list(rows.values()))]:
        info=dict(playable=len(items),training=973,withheld=762,tiers=Counter(r['training_tier'] for r in train),
                  routes=Counter(r['route'] for r in items),recordings=len({r['source'] for r in items}),
                  seconds=sum(r['duration'] for r in items if r.get('training_tier')!='resegmented' or name=='ASR-Training-Dataset'))
        payload=json.dumps(dict(info=info,rows=[cards[r['id']] for r in items]),ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
        html=Path('explorer.html').read_text(encoding='utf8').replace('/*DATA*/',payload)
        with zipfile.ZipFile(OUTPUT/(name+'.zip'),'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            z.writestr('dashboard.html',html)
            z.writestr('all-clips/metadata.jsonl',lines(items))
            z.writestr('all-clips/train.jsonl',lines(r for r in train if r['default_training']))
            z.writestr('all-clips/review-first.jsonl',lines(r for r in train if r['needs_review']))
            z.writestr('START-HERE.txt','Extract the whole archive and open dashboard.html. Use all-clips/train.jsonl for the 951 default candidates. Paths are relative to all-clips. The other 22 need review. All labels are machine generated. Do not train on the full review inventory.')
            for r in items:z.writestr('all-clips/'+r['file_name'],blob(r))
        print(name,info,flush=True)
    shutil.copyfile(B/'test.zip',OUTPUT/'Test-204.zip')
if __name__=='__main__':build()
