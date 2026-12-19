"""CPU IndicConformer CTC scoring on supported, confidently routed speech."""
from pathlib import Path
import json,time
import numpy as np
import soundfile as sf
import onnxruntime as ort
from transcribe import ROOT,read,save
from validate import distance, normalize

MODEL = Path('models/indic')
PILOT = Path('outputs/asr/large-v3/pilot')
REV = '93912cbd2a0e7e82a695763ca54edb18c3ece917'


def features(x,bank):
    signal=x.copy()
    signal[1:] -= .97*x[:-1]
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(signal,256,mode='reflect'),512)[::160]
    window=np.pad(np.hanning(400),56)
    power=np.abs(np.fft.rfft(frames*window,axis=1))**2
    mel=np.log(power@bank+2**-24)
    mel=(mel-mel.mean(0))/(mel.std(0,ddof=1)+1e-5)
    return np.ascontiguousarray(mel.T[None],dtype=np.float32)


def ctc(scores,lang):
    best=scores[:,lang['ids']].argmax(axis=-1)
    ids=best[np.r_[True,best[1:]!=best[:-1]]]
    return ''.join(lang['tokens'][i] for i in ids if i!=256).replace('▁',' ').strip()


def run(folder=PILOT, shortlist=False):
    import hashlib
    start=time.monotonic()
    langs=json.loads((MODEL/'languages.json').read_text(encoding='utf8'))
    eligible=[r for r in read(folder/'screened.jsonl') if r['language'] in langs
              and (not shortlist or r['decision']=='audit')]
    if not eligible:
        save(folder/'indic.jsonl',[])
        return
    bank=np.fromfile(MODEL/'mel_filters.f32',dtype='<f4').reshape(257,80)
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=4
    opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    def load(name):
        return ort.InferenceSession(str(MODEL/name),opts,providers=['CPUExecutionProvider'])
    encoder,decoder=load('encoder.onnx'),load('ctc_decoder.onnx')
    print([(a.name,a.shape) for a in encoder.get_inputs()+encoder.get_outputs()],flush=True)
    rows=[]
    fingerprint=hashlib.sha256(Path(__file__).read_bytes()+REV.encode()).hexdigest()[:16]
    for r in eligible:
        lang=r['language']
        if lang not in langs:
            continue
        path=ROOT/r['file']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=r['prediction']['clip_sha256']:
            raise ValueError(path)
        cache=folder/'ctc-cache'/fingerprint/(r['prediction']['clip_sha256']+'-'+lang+'.json')
        if cache.exists():
            text=read(cache)[0]['text']
        else:
            x,sr=sf.read(path,dtype='float32')
            assert sr==16000 and x.ndim==1
            f=features(x,bank)
            outs=encoder.run(None,{'audio_signal':f,'length':np.array([f.shape[2]],np.int64)})
            enc=next(v for v in outs if v.ndim==3)
            if enc.shape[1]!=1024:
                enc=enc.transpose(0,2,1)
            scores=decoder.run(None,{'encoder_output':enc})[0][0]
            text=ctc(scores,langs[lang])
            save(cache,[dict(text=text)])
        diff=distance(r['prediction']['text'],text)
        rows.append(dict(id=r['id'],clip_sha256=r['prediction']['clip_sha256'],language=lang,
                         text=text,revision=REV,distance=diff,seconds=r['duration'],
                         needs_review=not normalize(text) or diff>.2))
        if len(rows)%10==0: print(len(rows),flush=True)
    if not rows:raise ValueError('No eligible clips')
    save(folder/'indic.jsonl',rows)
    stats=dict(clips=len(rows),seconds=sum(r['seconds'] for r in rows),elapsed=time.monotonic()-start,
               within_20_percent=sum(not r['needs_review'] for r in rows))
    save(folder/'indic-summary.json',[stats])
    print(stats)


if __name__=='__main__':
    run()
