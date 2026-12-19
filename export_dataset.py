"""Release machine-labelled audio only after screening. Keep review rows separate."""
import argparse
import hashlib
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path
import numpy as np
import soundfile as sf
from transcribe import ROOT,read,save
from validate import normalize,distance

POLICY = dict(language_score=.85, max_difference=.20, min_logprob=-.8,
              min_rms=.002, max_full_scale_fraction=.005)


def decide(r,ref,model):
    flags=list(r['flags'])
    if r['decision']!='audit':
        return r['decision'],flags
    p=r['prediction']
    if model!='large-v3':
        flags.append('baseline_only')
    if not r['speaker_id'] or r['status']!='asr_candidate' or r['language']=='und':
        flags.append('missing_attribution')
    if p['probability']<POLICY['language_score']:
        flags.append('low_release_language_score')
    if min((s['logprob'] for s in p['spans']),default=-99)<POLICY['min_logprob']:
        flags.append('low_release_logprob')
    if not normalize(p['text']):
        flags.append('empty_text')
    if ref is None:
        flags.append('independent_check_unavailable')
    elif any(ch in ref['text'] for ch in ('\ufffd','<unk>')):
        flags.append('unreadable_indic_text')
    elif not normalize(ref['text']) or distance(p['text'],ref['text'])>POLICY['max_difference']:
        flags.append('independent_disagreement')
    return ('review' if flags else 'silver'),flags


def package(folder, destination, segments=None):
    rows=read(folder/'screened.jsonl')
    byid={r['id']:r for r in rows}
    run=read(folder/'run.json')[0]
    if segments is None:
        segments=read(ROOT/'segments.jsonl')
    if len(byid)!=len(rows) or set(byid)!={r['id'] for r in segments if r['file']}:
        raise ValueError('Incomplete screening')
    refs=read(folder/'indic.jsonl')
    indic={p['id']:p for p in refs}
    if len(indic)!=len(refs) or not set(indic)<=set(byid):
        raise ValueError('Unexpected independent result')
    sample=Path('outputs/review/sample.jsonl')
    reserved={r['id']:r['split'] for r in read(sample)} if sample.exists() else {}
    held={r['sha256'] for r in rows if reserved.get(r['id'])=='evaluation'}
    reserved_sources={key.split('_')[0] for key,split in reserved.items() if split=='evaluation'}
    mapping=Path('outputs/input-map.jsonl')
    original={r['source']:r for r in read(mapping) if 'source' in r} if mapping.exists() else {}
    out=destination
    out.mkdir(parents=True,exist_ok=True)
    audio=out/'audio'
    audio.mkdir(exist_ok=True)
    selected,queue,display=[],[],[]
    seen=set()
    for item in segments:
        key=item['id']
        if item['file'] is None:
            queue.append(dict(**item,route='withheld'))
            continue
        r=byid[key]
        p=r['prediction']
        ref=indic.get(key)
        if ref and (ref['clip_sha256']!=p['clip_sha256'] or ref['language']!=r['language']):
            raise ValueError('Independent result mismatch')
        route,flags=decide(r,ref,run['model'])
        if route=='silver':
            if r['sha256'] in held or r['sha256'][:16] in reserved_sources or key in reserved:
                route='reserved'
                flags.append('held_out_source' if r['sha256'] in held else 'reference_sample')
            elif p['clip_sha256'] in seen:
                route='review'
                flags.append('duplicate_clip')
        path=ROOT/item['file']
        if route=='silver':
            x,sr=sf.read(path,dtype='float32')
            if sr!=16000 or x.ndim!=1 or len(x)!=item['end']-item['start'] or not np.isfinite(x).all():
                raise ValueError(path)
            if hashlib.sha256(path.read_bytes()).hexdigest()!=p['clip_sha256']:
                raise ValueError('Stale clip')
            if np.sqrt(np.mean(x*x))<POLICY['min_rms'] or np.mean(np.abs(x)>=.999)>POLICY['max_full_scale_fraction']:
                flags.append('level_check')
                route='review'
        source=original.get(item['source'],{})
        display.append(dict(source=source.get('original',item['source']),speaker_id=r['speaker_id'],
            channel=r['channel'],active_clusters=r['active_clusters'],start=r['start'],duration=r['duration'],
            sample_rate=16000,file='../../../speech/'+r['file'],status=route,reasons=flags,
            language=r['language'],hypothesis=p['text'],guess=p['language'],score=p['probability']))
        if ref:
            display[-1].update(model=run['model'],baseline='IndicConformer',other_language='routed '+r['language'],
                other_text=ref['text'],distance=distance(p['text'],ref['text']))
        common=dict(id=key,source=source.get('original',item['source']),
                    original_sha256=source.get('original_sha256',item['sha256']),
                    source_sha256=item['sha256'],source_rate=item['source_rate'],
                    source_start=item['source_start'],source_end=item['source_end'],
                    channel=item['channel'],speaker_id=item['speaker_id'],duration=item['duration'],
                    sample_rate=16000,language=r['language'],language_score=p['probability'],
                    text=p['text'],clip_sha256=p['clip_sha256'],model=run['model'],
                    run=p.get('source_run',p['run']),human_verified=False,
                    independent_difference=distance(p['text'],ref['text']) if ref else None)
        if item.get('parents'):
            common.update(parent_ids=item['parents'],pause_samples=item['gaps'])
        if route!='silver':
            queue.append(dict(**common,route=route,reasons=flags,file=item['file']))
            continue
        seen.add(p['clip_sha256'])
        target=audio/(key+'.wav')
        shutil.copyfile(path,target)
        selected.append(dict(**common,file_name='audio/'+target.name,label_type='silver',
                       resolved_flags=r.get('prior_flags',[]),local_evidence=r.get('evidence'),
                       min_word_score=min(w['probability'] for w in p['words']),
                       avg_logprob_min=min(s['logprob'] for s in p['spans']),
                       validator='IndicConformer-CTC',validator_revision=ref['revision']))
    if len(selected)+len(queue)!=len(segments):
        raise ValueError('Missing decisions')
    stats=dict(intervals=len(segments),transcribed=len(rows),independent_checks=len(refs),
               silver=len(selected),verified=0,seconds=round(sum(r['duration'] for r in selected),3),
               sources=len({r['source_sha256'] for r in selected}),
               languages=Counter(r['language'] for r in selected),other_routes=Counter(r['route'] for r in queue),
               policy=POLICY)
    save(out/'metadata.jsonl',selected)
    save(out/'summary.json',[stats])
    save(folder/'review-queue.jsonl',queue)
    template=Path('listen.html').read_text(encoding='utf8')
    payload=json.dumps(display,ensure_ascii=False).replace('<',r'\u003c')
    (folder/'final.html').write_text(template.replace('/*MANIFEST*/[]',payload).replace(
        'Tiny is for comparison only.', 'Silver means filtered machine labels. IndicConformer uses the screened language.'),
        encoding='utf8')
    (out/'README.txt').write_text('Machine-labelled ASR training subset. No human reference approval.\n'
        'Load metadata.jsonl and resolve file_name relative to this folder. Audio is 16 kHz mono PCM16.\n'
        'Use text as the Whisper target. Language scores and normalized character differences are not accuracy.\n'
        'Speaker IDs are local to each source and channel. Do not use as ground truth for evaluation.\n'
        'Keep this dataset private. Review rights and personal information before distribution.\n',encoding='utf8')
    archive=out.with_suffix('.zip')
    tmp=archive.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ['metadata.jsonl','summary.json','README.txt']+[r['file_name'] for r in selected]:
            z.write(out/name,name)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() or len(z.namelist())!=len(selected)+3:
            raise ValueError('Export archive mismatch')
        for r in selected:
            if hashlib.sha256(z.read(r['file_name'])).hexdigest()!=r['clip_sha256']:
                raise ValueError('Exported audio changed')
    tmp.replace(archive)
    print(stats)


if __name__=='__main__':
    package(Path('outputs/asr/large-v3/all'),Path('outputs/dataset/silver'))
