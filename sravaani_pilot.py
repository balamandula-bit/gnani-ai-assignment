"""Isolated SraVaani 1.0 disagreement pilot. Never modifies dataset labels."""
from pathlib import Path
from collections import Counter
import base64, hashlib, html, json, zipfile
import numpy as np
import soundfile as sf
import audit606 as audit
from build164 import OUT, eligible
from validate import distance, normalize, repeated
from transcribe import read, save

DATA=OUT/'all-clips'
P=Path('outputs/sravaani30')
M=Path('models/sravaani')
DEST=Path('deliverables/SraVaani-30')
QUOTA={'hi':(5,3),'kn':(4,4),'ta':(3,4),'bn':(3,4)}

def check(r):
    path=DATA/r['file_name']
    if hashlib.sha256(path.read_bytes()).hexdigest()!=r['clip_sha256']:
        raise ValueError(r['id'])
    return path

def select():
    sample=audit.idx(Path('outputs/review/sample.jsonl'))
    held={k.split('_')[0] for k,r in sample.items() if r['split']=='evaluation'}
    orig=audit.idx(audit.PRIOR/'screened.jsonl')
    indic=audit.idx(audit.D/'indic-primary/transcripts.jsonl')
    pool=[]
    for k,r in audit.idx(DATA/'metadata.jsonl').items():
        d=r['independent_difference']
        if (d is None or not .40<=d<=.60 or k in sample or k.split('_')[0] in held
            or r['language'] not in QUOTA or r['training_tier']):continue
        x=orig[k]
        # Reuse structural gates with the obsolete text-agreement test disabled for sampling only.
        if not eligible(dict(r,independent_difference=0),x) or not audit.sound_check(r):continue
        p=x['prediction']
        if not (indic[k]['clip_sha256']==r['clip_sha256']==p['clip_sha256'] and
                indic[k]['text']==r['text'] and r['whisper_text']==p['text'] and
                normalize(r['text']) and normalize(p['text']) and distance(r['text'],p['text'])==d):
            raise ValueError(k)
        screen,_=audit.rescreen(x)
        pool.append(dict(r,screen_flags=screen['flags'],screen_decision=screen['decision']))
    selected=[]; sources=Counter(); seen=set()
    for lang,counts in QUOTA.items():
        for upper,n in enumerate(counts):
            for _ in range(n):
                r=min((r for r in pool if r['language']==lang and r['clip_sha256'] not in seen
                       and (r['independent_difference']>=.5)==upper),
                      key=lambda r:(sources[r['source']],r['screen_decision']!='audit',r['clip_sha256']))
                check(r)
                sources[r['source']]+=1
                seen.add(r['clip_sha256'])
                selected.append(r)
    manifest=P/'selection.jsonl'
    if manifest.exists() and read(manifest)!=selected:raise ValueError('Selection changed')
    save(manifest,selected)
    print(len(pool),len(selected),len(sources),Counter(r['language'] for r in selected),
          Counter(r['screen_decision'] for r in selected),sum(r['duration'] for r in selected))
    save(P/'checks/screened.jsonl',[orig[r['id']] for r in selected])
    audit.measure(P)

# Match the publisher's uncentered, Slaney-normalized 128-bin log-mel input.
def features(path):
    x,sr=sf.read(path,dtype='float32')
    if sr!=16000 or x.ndim!=1:raise ValueError(path)
    frames=np.lib.stride_tricks.sliding_window_view(x,512)[::160]
    window=np.pad(np.hanning(401)[:-1],56)
    power=np.abs(np.fft.rfft(frames*window).astype('complex64'))**2
    step=np.log(6.4)/27
    m=np.linspace(0,15+np.log(8)/step,130)
    f=np.where(m<15,m*200/3,1000*np.exp(step*(m-15)))
    ramps=f[:,None]-np.fft.rfftfreq(512,1/16000)
    slopes=np.diff(f)[:,None]
    mel=np.maximum(0,np.minimum(-ramps[:-2]/slopes[:-1],ramps[2:]/slopes[1:])).astype('float32')
    mel*=2/(f[2:]-f[:-2])[:,None]
    z=np.log(mel@power.T+2**-24).astype('float32')
    return ((z-z.mean(1,keepdims=True))/(z.std(1,keepdims=True)+1e-5))[None]

def decode(enc,n,tdt):
    # Publisher ONNX example's greedy path, including its 10-symbol bound.
    h=c=np.zeros((1,1,640),np.float32)
    tokens=[];last=5000;t=0
    while t<n:
        for _ in range(10):
            out=tdt.run(None,dict(encoder_outputs=enc[:,:,t:t+1],
                targets=np.array([[last]],np.int32),target_length=np.array([1],np.int32),
                input_states_1=h,input_states_2=c))
            logits=out[0][0,0,0]
            pred=int(logits[:5001].argmax())
            if pred==5000:
                t+=max(1,int(logits[5001:].argmax()))
                break
            tokens.append(pred)
            h,c=out[2:4]
            last=pred
        else:t+=1
    return tokens

def infer(folder=P,stop=None):
    import sentencepiece as sp
    import onnxruntime as ort
    root=M/'sravaani_onnx'
    with (M/'release.zip').open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!='f33333d3e87d2d56fd07793f54744652c9cc1388522bee7a1f304066ff0499b2':
            raise ValueError('Unexpected ONNX release')
    with zipfile.ZipFile(M/'release.zip') as archive:
        for name in ('encoder-sravaani.onnx','decoder_joint-sravaani.onnx','ctc-sravaani.onnx','tokenizer.model'):
            archive.extract('sravaani_onnx/'+name,M)
    tokenizer=sp.SentencePieceProcessor(model_file=str(root/'tokenizer.model'))
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=4
    opts.add_session_config_entry('session.disable_prepacking','1')
    opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    def session(name):
        return ort.InferenceSession(str(root/(name+'-sravaani.onnx')),opts,providers=['CPUExecutionProvider'])
    encoder=session('encoder')
    tdt=session('decoder_joint')
    ctc=session('ctc')
    records=read(folder/'selection.jsonl')
    results=read(folder/'predictions.jsonl') if stop and (folder/'predictions.jsonl').exists() else []
    if any((p['id'],p['clip_sha256'])!=(r['id'],r['clip_sha256']) for p,r in zip(results,records)):
        raise ValueError('Wrong checkpoint')
    for r in records[len(results):]:
        if stop and len(results)%10==0 and stop():return
        z=features(check(r))
        enc,length=encoder.run(None,dict(audio_signal=z,length=np.array([z.shape[-1]],np.int64)))
        n=int(length[0])
        t=decode(enc,n,tdt)
        seq=ctc.run(None,{ctc.get_inputs()[0].name:enc})[0][0,:n].argmax(-1).tolist()
        u=[v for i,v in enumerate(seq) if v!=5000 and (i==0 or seq[i-1]!=v)]
        results.append(dict(id=r['id'],clip_sha256=r['clip_sha256'],tdt=tokenizer.decode(t),ctc=tokenizer.decode(u)))
        if not stop or len(results)%10==0 or len(results)==len(records):
            save(folder/'predictions.jsonl',results)
        print(len(results),len(t),len(u),flush=True)

def outcome(i,w,t):
    if not all(map(normalize,[i,w,t])):return 'missing',None,None
    a,b=distance(i,t),distance(w,t)
    return ('both' if max(a,b)<=.2 else 'Indic' if a<=.2 else 'Whisper' if b<=.2 else 'neither'),a,b

def report():
    preds=audit.idx(P/'predictions.jsonl')
    evidence=audit.idx(P/'checks/evidence.jsonl')
    rows=read(P/'selection.jsonl')
    if len(preds)!=30 or set(preds)!={r['id'] for r in rows}:raise ValueError('Incomplete pilot')
    results=[]
    for r in rows:
        k=r['id'];p=preds[k];e=evidence[k]
        if p['clip_sha256']!=r['clip_sha256'] or e['clip_sha256']!=p['clip_sha256']:raise ValueError(k)
        check(r)
        i,w=r['text'],r['whisper_text']
        vote,a,b=outcome(i,w,p['tdt'])
        diagnostic,c,d=outcome(i,w,p['ctc'])
        flags=list(r['screen_flags'])
        start={'hi':0x900,'bn':0x980,'kn':0xc80,'ta':0xb80}[r['language']]
        for model,text in [('indic',i),('tdt',p['tdt'])]:
            letters=[ord(c) for c in text if c.isalpha()]
            if not letters or sum(start<=c<start+128 for c in letters)<.7*len(letters):
                flags.append(model+'_script_mismatch')
        if not audit.clean_support(e):flags.append('acoustic_review')
        if repeated(i) or repeated(p['tdt']):flags.append('repetition')
        if r['screen_decision']!='audit' and not flags:flags.append('review')
        results.append(dict(id=k,clip_sha256=p['clip_sha256'],source=r['source'],language=r['language'],
            indic=i,whisper=w,tdt=p['tdt'],ctc=p['ctc'],indic_whisper=distance(i,w),
            indic_tdt=a,whisper_tdt=b,indic_ctc=c,whisper_ctc=d,match=vote,ctc_match=diagnostic,
            flags=flags,retain_indic=vote=='Indic' and not flags,training_added=False,
            language_score=r['language_score'],duration=r['duration'],model='SraVaani 1.0 ONNX'))
    DEST.mkdir(parents=True,exist_ok=True)
    save(DEST/'comparison.jsonl',results)
    print(Counter(x['match'] for x in results),Counter(x['ctc_match'] for x in results))
    print('Retain',sum(x['retain_indic'] for x in results))
    render(rows,results)

def render(rows,results):
    esc=html.escape
    def pct(v):return '—' if v is None else f'{v:.1%}'
    def count(key):return sum(x['match']==key for x in results)
    cards=[]
    for r,x in zip(rows,results):
        audio=base64.b64encode(check(r).read_bytes()).decode()
        tags=esc(', '.join(x['flags'])) or 'No remaining screen flags'
        texts=''.join(f'<div><small>{name}</small>{esc(x[key]) or "—"}</div>'
                      for name,key in [('Indic · original','indic'),('Whisper Large v3','whisper'),
                                       ('SraVaani · TDT','tdt'),('SraVaani · CTC diagnostic','ctc')])
        cards.append(f"""<article data-match="{x['match']}" data-language="{x['language']}">
          <header><strong>{esc(Path(x['source']).name)} · {x['language'].upper()} · {r['duration']:.1f}s</strong>
          <b>{x['match']} · {'keep Indic draft' if x['retain_indic'] else 'hold'}</b></header>
          <small>{esc(x['id'])}</small>
          <audio controls preload="none" src="data:audio/wav;base64,{audio}"></audio>
          <section>{texts}</section>
          <p>Indic ↔ Whisper {pct(x['indic_whisper'])}　 ·　 TDT ↔ Indic {pct(x['indic_tdt'])}　 ·　 TDT ↔ Whisper {pct(x['whisper_tdt'])}</p>
          <small>{tags}</small></article>""")
    page="""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SraVaani · 30-clip comparison</title><style>
body{font:16px/1.55 system-ui;color:#193641;background:#f1f5f5;max-width:960px;margin:auto;padding:4vw}
article{background:white;border:1px solid #dae4e7;border-radius:15px;margin:20px 0;padding:24px}
header{display:flex;justify-content:space-between;flex-wrap:wrap}b{color:#00675d}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(330px,100%),1fr));gap:20px;font-size:18px}
small{display:block;font:13px/1.7 system-ui;color:#536973;overflow-wrap:anywhere}
audio{margin:16px 0;width:min(460px,100%)}select{padding:9px;border-radius:8px;margin-right:10px}
p{font-size:15px}h1{line-height:1.1}</style>
<small>ASR CURATION　 /　 PRIVATE PILOT　 /　 30 CLIPS</small><h1>Which transcript does SraVaani support?</h1>"""
    page+=f"""<strong>Indic only {count('Indic')}　 Whisper only {count('Whisper')}　 Both {count('both')}　 Neither {count('neither')}　 Missing {count('missing')}</strong>
<p>All clips had 40–60% Indic–Whisper disagreement. A match means at most 20% normalized character difference from TDT. CTC shares the encoder and has no extra vote. Language labels are inherited. Agreement cannot establish accuracy. No training labels changed.</p>
<select id="match" aria-label="Agreement"><option value="">All outcomes</option>""" 
    page+=''.join(f'<option>{s}</option>' for s in sorted({x['match'] for x in results}))
    page+='</select><select id="language" aria-label="Language"><option value="">All languages</option>'
    page+=''.join(f'<option>{s}</option>' for s in QUOTA)+'</select><span id="total">30 clips</span>'
    page+=''.join(cards)+"""<script>
document.onchange=()=>{let n=0;for(const a of document.querySelectorAll('article')){
a.hidden=[...document.querySelectorAll('select')].some(s=>s.value&&s.value!==a.dataset[s.id]);
if(a.hidden)a.querySelector('audio').pause();else n++}document.querySelector('#total').textContent=n+' clips'}
</script>"""
    (DEST/'index.html').write_text(page,encoding='utf8')

if __name__=='__main__':
    select()
    infer()
    report()

