"""Measure local speaker support, channel isolation and VAD agreement without changing clip bytes."""
import hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np
import soundfile as sf
import sherpa_onnx as so
from transcribe import ROOT, read, save
import speech


def coverage(start,end,spans):
    intervals=sorted((max(start,a),min(end,b)) for a,b in spans if b>start and a<end)
    cursor=start
    total=0
    for a,b in intervals:
        total+=max(0,b-max(a,cursor))
        cursor=max(cursor,b)
    return total/(end-start)


def turn_evidence(r,turns):
    a,b=r['start'],r['end']
    k=r['active_clusters'][0]
    own=[(l,h) for l,h,i in turns if i==k and h>a and l<b]
    return dict(turn_coverage=coverage(a,b,own),other_speaker=any(
        l<b and h>a and i!=k for l,h,i in turns),
        edge_gap=max(0,min((l for l,h in own),default=b)-a,b-max((h for l,h in own),default=a))/16000)


def embedding(model,x):
    stream=model.create_stream()
    stream.accept_waveform(16000,x)
    stream.input_finished()
    if not model.is_ready(stream):
        return None
    vec=np.asarray(model.compute(stream),dtype=float)
    length=np.linalg.norm(vec)
    return vec/length if length>0 and np.isfinite(length) else None


def measure(folder):
    candidates=read(folder/'checks/screened.jsonl')
    if not candidates:
        save(folder/'checks/evidence.jsonl',[])
        return
    inventory={r['sha256']:r for r in read(Path('outputs/inventory.jsonl')) if 'sha256' in r}
    versions={(r['source'],r['channel']):r['version'] for r in read(ROOT/'channels.jsonl')}
    groups=defaultdict(list)
    for r in candidates:
        groups[r['sha256']].append(r)
    extractor=so.SpeakerEmbeddingExtractor(so.SpeakerEmbeddingExtractorConfig(model=speech.EMB,num_threads=1))
    evidence=[]
    for digest,group in groups.items():
        raw=inventory[digest]
        file=speech.RAW/group[0]['source']
        with file.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
                raise ValueError('Changed source')
        tracks={}
        for ch in range(raw['channels']):
            ver=versions.get((group[0]['source'],ch))
            if ver:
                tracks[ch]=read(ROOT/'cache'/f'{digest}-{ch}-{ver}.json')[0]
        vectors=[]
        local=[]
        with sf.SoundFile(file) as original:
            for r in group:
                path=ROOT/r['file']
                if hashlib.sha256(path.read_bytes()).hexdigest()!=r['prediction']['clip_sha256']:
                    raise ValueError('Changed segment')
                x,rate=sf.read(path,dtype='float32')
                if rate!=16000 or x.ndim!=1 or len(x)!=r['end']-r['start']:
                    raise ValueError('Bad segment')
                ch=r['channel']
                e=dict(id=r['id'],clip_sha256=r['prediction']['clip_sha256'],
                       **turn_evidence(r,tracks[ch]['turns']))
                e['speech_coverage']=coverage(0,len(x),speech.speech(x))
                if 'verify_channel' in r['flags'] and len(tracks)==2 and raw['channels']==2:
                    a,b=r['start'],r['end']
                    other=tracks[1-ch]
                    e['opposite_speech']=coverage(a,b,other['speech'])
                    original.seek(r['source_start'])
                    stereo=original.read(r['source_end']-r['source_start'],always_2d=True)
                    power=np.mean(stereo**2,axis=0)
                    e['isolation_db']=float(10*np.log10((power[ch]+1e-14)/(power[1-ch]+1e-14)))
                vectors.append(embedding(extractor,x))
                local.append(e)
        for i,e in enumerate(local):
            same=[];other=[]
            for j,v in enumerate(vectors):
                if i==j or v is None or vectors[i] is None or group[i]['channel']!=group[j]['channel']:
                    continue
                if group[i]['prediction']['clip_sha256']==group[j]['prediction']['clip_sha256']:
                    continue
                bucket=same if group[i]['speaker_id']==group[j]['speaker_id'] else other
                bucket.append(float(vectors[i]@v))
            e['support_count']=len(same)
            e['second_match']=sorted(same,reverse=True)[1] if len(same)>=2 else -1
            e['best_other']=max(other,default=-1)
        evidence.extend(local)
        print(len(evidence),'measured',flush=True)
    save(folder/'checks/evidence.jsonl',evidence)


if __name__=='__main__':
    measure(Path('outputs/asr/large-v3/all'))
