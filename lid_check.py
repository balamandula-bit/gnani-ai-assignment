"""Optional, independent, audio-only MMS LID audit. No auto-promotions."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json
import numpy as np
import onnxruntime as ort
import soundfile as sf
from transcribe import read,save
from validate import normalize,repeated

MODEL=Path(__file__).resolve().parent/'models/lid'
WEIGHTS='f161a01a37e0f92da2edee24bfbf0e6415b8b1b92674dfea62b53ddfcc62dfcf'
LABELS='c507c43ea3921d19733540442d7921c73caa756b14c99dfb80676a62f979a22c'
CODES=dict(hin='hi',tel='te',kan='kn',tam='ta',ben='bn',urd='ur',eng='en',guj='gu',
           mar='mr',mal='ml',pan='pa',asm='as',ory='or',npi='ne',san='sa',snd='sd')
SCRIPTS={'hi':0x900,'mr':0x900,'bn':0x980,'ta':0xb80,'kn':0xc80,'te':0xc00,
         'ml':0xd00,'gu':0xa80,'pa':0xa00}
def context_map(rows):
    groups=defaultdict(Counter)
    for r in rows:
        if r['language']!='und' and r['language_score']>=.85 and r['duration']>=2:
            groups[r['source_sha256'],r['channel']][r['language']]+=1
    result={}
    for r in rows:
        votes=groups[r['source_sha256'],r['channel']].copy()
        if r['language']!='und' and r['language_score']>=.85 and r['duration']>=2:
            votes[r['language']]-=1
        if votes.total()>=5:
            lang,n=votes.most_common(1)[0]
            if n/votes.total()>=.90:result[r['id']]=lang
    return result


def flags(r,top,context):
    code,score=top[0]
    reasons=[]
    if score<.80 or score-top[1][1]<.25:reasons.append('independent_language_uncertain')
    elif code!=r['hint']:reasons.append('independent_language_conflict')
    if context and context!=r['hint']:reasons.append('channel_language_outlier')
    if not r['hint'] or r['language']=='und':reasons.append('unscreened_language')
    if not normalize(r['text']):reasons.append('missing_indic_text')
    if any(s in r['text'] for s in ('<unk>','\ufffd')) or r.get('text_issue'):reasons.append('check_text_integrity')
    if repeated(r['text']):reasons.append('repeated_indic_text')
    if r['hint'] in SCRIPTS:
        start=SCRIPTS[r['hint']]
        letters=[c for c in r['text'] if c.isalpha()]
        if letters and sum(start<=ord(c)<start+128 for c in letters)<.7:reasons.append('check_script_or_mixed_speech')
    return reasons


class Detector:
    def __init__(self):
        for name,sha in [('model_q4.onnx',WEIGHTS),('config.json',LABELS)]:
            with (MODEL/name).open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=sha:raise ValueError(name)
        self.labels=json.loads((MODEL/'config.json').read_text())['id2label']
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=4
        opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self.net=ort.InferenceSession(str(MODEL/'model_q4.onnx'),opts,providers=['CPUExecutionProvider'])
        print([(i.name,i.type) for i in self.net.get_inputs()],flush=True)

    def predict(self,path,digest):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('Clip changed')
        x,sr=sf.read(path,dtype='float32')
        if sr!=16000 or x.ndim!=1 or not np.isfinite(x).all():raise ValueError(path)
        x=((x-x.mean())/np.sqrt(x.var()+1e-7))[None,:].astype('float32')
        inputs={'input_values':x,'attention_mask':np.ones_like(x,dtype=np.int64)}
        y=self.net.run(None,{i.name:inputs[i.name] for i in self.net.get_inputs()})[0][0]
        if not np.isfinite(y).all(): raise ValueError('Invalid scores')
        p=np.exp(y-y.max());p/=p.sum()
        return [(CODES.get(self.labels[str(i)],self.labels[str(i)]),float(p[i])) for i in np.argsort(-p)[:3]]


def audit(rows,targets,root,dest):
    contexts=context_map(rows)
    engine=Detector()
    out=[]
    for r in targets:
        digest=r['clip_sha256']
        path=root/r['file_name']
        cache=dest/'cache'/WEIGHTS[:16]/(digest+'.json')
        if cache.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('Clip changed')
            top=read(cache)[0]['top']
        else:
            top=engine.predict(path,digest)
            save(cache,[dict(top=top)])
        c=contexts.get(r['id'])
        out.append(dict(id=r['id'],clip_sha256=digest,original_hint=r['hint'],channel_hint=c,
                        top=top,flags=flags(r,top,c),weights_sha256=WEIGHTS))
        if len(out)<=4 or len(out)%10==0:
            print(len(out),top[0],c,out[-1]['flags'],flush=True)
            save(dest/'lid.jsonl',out)
    save(dest/'lid.jsonl',out)
    return out


def gate(folder):
    """Flag questionable candidates before packaging. Preserve the ASR evidence."""
    from export_dataset import decide
    screened=read(folder/'screened.jsonl')
    refs={r['id']:r for r in read(folder/'indic.jsonl')}
    rows=[];targets=[]
    for s in screened:
        ref=refs.get(s['id'])
        p=s['prediction']
        r=dict(id=s['id'],source_sha256=s['sha256'],channel=s['channel'],duration=s['duration'],
               language=s['language'],language_score=p['probability'],hint=s['language'],
               text=ref['text'] if ref else '',text_issue='\ufffd' in p['text'],
               file_name=s['file'],clip_sha256=p['clip_sha256'])
        rows.append(r)
        if decide(s,ref,'large-v3')[0]=='silver':
            targets.append(r)
    if not targets:return
    checks={a['id']:a for a in audit(rows,targets,Path('outputs/speech'),folder/'lid')}
    for s in screened:
        info=checks.get(s['id'])
        if info:
            s['independent_lid']=info
            if info['flags']:
                s['flags'].extend(info['flags'])
                s['decision']='review'
    save(folder/'screened.jsonl',screened)


if __name__=='__main__':
    root=Path('deliverables/Gnani-ASR-164/all-clips')
    dest=Path('outputs/language-check')
    rows=read(root/'metadata.jsonl')
    pilot=read(dest/'pilot.jsonl')
    training=[r for r in rows if r['route']=='silver']
    assert len({r['id'] for r in pilot+training})==204
    audit(rows,pilot+training,root,dest)
