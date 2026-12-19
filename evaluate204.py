from alt34 import *
import base64,io
from evaluate import edits
out=Path('deliverables/Evaluation-204')
def run():
    rows,x,old,a,test=inputs1254()
    train=old+read(B/'additional-training.jsonl')+read(Z/'metadata.jsonl')
    assert len(train)==973 and len(test)==204
    for key in ('source_sha256','clip_sha256','speaker_id'):
        assert not ({rows[k][key] for k in test}&{r[key] for r in train}-{None})
    ev=audit.idx(A/'confirmed.jsonl')
    pred=audit.idx(A/'lid.jsonl')
    sr=pairs()
    sr.update(audit.idx(A/'predictions.jsonl'))
    fresh=audit.idx(A/'fresh/indic.jsonl')
    targets=audit.idx(A/'targets.jsonl')
    conflicts=set(read(A/'gpu-validation.jsonl')[0]['conflicts'])
    get=context(rows,[r for r in old if r['id'] in rows],pred)
    drafts=audit.idx(B/'test-model-drafts.jsonl')
    original=audit.idx(B/'audit.jsonl')
    data=[];sounds={}
    with zipfile.ZipFile(B/'test.zip') as z:
        assert not z.testzip()
        for k in sorted(test,key=lambda j:(j not in drafts,j)):
            r=rows[k];blob=z.read(r['file_name'])
            assert hashlib.sha256(blob).hexdigest()==r['clip_sha256']==original[k]['clip_sha256']
            info=sf.info(io.BytesIO(blob))
            assert (info.channels,info.samplerate,info.subtype)==(1,16000,'PCM_16') and abs(info.duration-r['duration'])<.0001
            check(r)
            item=None;issue=structural(r,x[k])
            if k in targets:
                item,issue=decide(k,MISS if r['verification']=='no_pair' else MATCH,r,x[k],ev[k],pred[k],sr[k],fresh.get(k),get(r),conflicts)
            elif not issue:
                assert not s.compare(r['text'],sr[k]['tdt'])[1] or (r['duration']<2 and sr[k]['indic_tdt']>.1)
                issue.add('transcript_difference')
            assert sorted(issue)==original[k]['reasons'] and bool(item)==(k in drafts)
            if item:assert item['text']==drafts[k]['text'] and item['language']==drafts[k]['language']
            hyp=item or fresh.get(k) or r
            data.append(dict(id=k,sha=r['clip_sha256'],source=Path(r['source']).name,duration=r['duration'],passed=bool(item),language=hyp['language'],text=hyp['text'],whisper=r['whisper_text'],flags=sorted(issue)))
            sounds[k]=base64.b64encode(blob).decode()
    out.mkdir(exist_ok=True)
    save(out/'predictions.jsonl',data)
    summary=dict(total=len(data),seconds=sum(r['duration'] for r in data),accepted=len(drafts),accepted_seconds=sum(r['duration'] for r in drafts.values()),by_source=Counter(r['source'] for r in data),accepted_languages=Counter(r['language'] for r in drafts.values()),overlapping_flags=Counter(f for r in data for f in r['flags']),human_accuracy=None)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary)
    page=Path('verify204.html').read_text(encoding='utf8')
    (out/'Review-204.html').write_text(page.replace('/*BATCH*/',json.dumps(data,ensure_ascii=False).replace('<',r'\u003c')).replace('/*AUDIO*/',json.dumps(sounds)),encoding='utf8')
def score(path):
    refs=json.loads(Path(path).read_text(encoding='utf-8-sig'))['labels']
    preds=audit.idx(out/'predictions.jsonl')
    assert len(refs)==len({r['id'] for r in refs})
    for r in refs:assert r['sha']==preds[r['id']]['sha']
    for passed in (True,False):
        group=[r for r in refs if preds[r['id']]['passed']==passed]
        clear=[r for r in group if r['quality']=='clear' and s.normalize(r['text']) and not r['revealed']]
        print('Accepted' if passed else 'Held',Counter(r['quality'] for r in group),'independent clear references',len(clear))
        if not clear:continue
        for key in ('text','whisper'):
            for unit in ('CER','WER'):
                errors=total=0
                for r in clear:
                    a,b=s.normalize(r['text']),s.normalize(preds[r['id']][key])
                    if unit=='WER':a,b=a.split(),b.split()
                    errors+=edits(a,b);total+=len(a)
                print(key,unit,errors/total)
        print('Language matches',sum(r['language']==preds[r['id']]['language'] for r in clear),len(clear))
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:score(sys.argv[1])
    else:run()
