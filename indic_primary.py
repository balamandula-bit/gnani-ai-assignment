"""Use IndicConformer as the transcript source. Never promote context-only predictions."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib
import json
import indic
from transcribe import read,save
from validate import distance, normalize


def route(rows, languages):
    """The vocabulary is a decoding hint, not a new language label."""
    anchors = defaultdict(list)
    for r in rows:
        if r['language']!='und' and r['prediction']['probability']>=.85:
            anchors[r['sha256'],r['channel']].append(r)
    result={}
    for r in rows:
        key=r['id']
        lang=r['language']
        if lang!='und':
            result[key]=(lang,'screened') if lang in languages else (None,'unsupported')
            continue
        p=r['prediction']
        top=p.get('top_languages',[])
        margin=p['probability']-(top[1][1] if len(top)>1 else 0)
        confident=p['probability']>=.75 and margin>=.25
        candidates=[q for q in anchors[r['sha256'],r['channel']] if abs(q['start']-r['start'])<=90*16000]
        same=[q for q in candidates if r['speaker_id'] and q['speaker_id']==r['speaker_id']]
        pick=None
        reason='unresolved'
        for group,minimum,threshold,mode in [(same,2,.85,'speaker_context'),(candidates,3,.85,'channel_context')]:
            if len(group)<minimum:
                continue
            best,count=Counter(q['language'] for q in group).most_common(1)[0]
            if count/len(group)>=threshold and best in languages:
                pick,reason=best,mode
            break
        if confident:
            if pick and p['language']!=pick:
                pick,reason=None,'conflict'
            elif p['language'] in languages:
                pick,reason=p['language'],'tentative_clip'
            else:
                pick,reason=None,'unsupported_guess'
        result[key]=(pick,reason)
    return result


def run(folder, speech_root=Path('outputs/speech')):
    rows=read(folder/'screened.jsonl')
    routing=route(rows,json.loads((indic.MODEL/'languages.json').read_text(encoding='utf8')))
    print('Language routing',Counter(mode for _,mode in routing.values()),flush=True)
    known={r['id']:r for r in read(folder/'indic.jsonl')}
    todo=[]
    for r in rows:
        key=r['id']
        lang,_=routing[key]
        if lang and key not in known:
            todo.append(dict(r,language=lang))
    dest=folder/'indic-primary'
    save(dest/'screened.jsonl',todo)
    previous=indic.ROOT
    try:
        indic.ROOT=speech_root
        indic.run(dest)
    finally:
        indic.ROOT=previous
    known.update({r['id']:r for r in read(dest/'indic.jsonl')})
    output=[]
    for r in rows:
        key=r['id']
        p=r['prediction']
        lang,mode=routing[key]
        ref=known.get(key)
        if (bool(lang)!=bool(ref) or (ref and (ref['clip_sha256']!=p['clip_sha256']
            or ref['revision']!=indic.REV or ref['language']!=lang))):
            raise ValueError('Incorrect Indic output for '+key)
        text=ref['text'] if ref else ''
        diff=distance(text,p['text']) if normalize(text) and normalize(p['text']) else None
        output.append(dict(id=key,clip_sha256=p['clip_sha256'],language=lang,routing=mode,
                           text=text,revision=indic.REV if ref else None,distance=diff))
    save(dest/'transcripts.jsonl',output)
    print('Primary transcripts',len(output),sum(bool(r['text'].strip()) for r in output),flush=True)
    return output


if __name__=='__main__':
    run(Path('outputs/asr/large-v3/v3'))
