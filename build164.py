"""Create the extended release, leaving the original review folder unchanged."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile
from collections import Counter
import audit606 as audit
from build_explorer import read,write,require,render,package
from export_dataset import POLICY
from recheck import SOFT
from validate import distance

OUT=Path('deliverables/Gnani-ASR-164')
LANG=.80
MAX_DIFF=.25


def eligible(r,x):
    return (r['route']=='review' and not r['text_issue'] and r['routing']=='screened'
            and r['speaker_id'] and r['hint']==r['language'] and r['language_score']>=LANG
            and r['independent_difference'] is not None and r['independent_difference']<=MAX_DIFF
            and '<unk>' not in r['text'] and '\ufffd' not in r['text']
            and len(x['active_clusters'])==1 and x['prediction']['spans']
            and min(s['logprob'] for s in x['prediction']['spans'])>=POLICY['min_logprob'])


def extended(rows,training,reviews,sample,held,primary,orig,selected,base):
    previous=audit.idx(audit.OUT/'metadata.jsonl')
    acoustic=audit.idx(audit.OUT/'checks/evidence.jsonl')
    prior=audit.idx(audit.PRIOR/'checks/evidence.jsonl')
    direct={}
    retest={}
    for k,r in rows.items():
        if k in sample or k.split('_')[0] in held or k in previous or r['route']!='review':continue
        x=orig[k]
        if not eligible(r,x):continue
        p=x['prediction']
        require(primary[k]['text']==r['text'] and primary[k]['revision']==audit.REV
                and primary[k]['clip_sha256']==r['clip_sha256']==p['clip_sha256']
                and p['text']==r['whisper_text'] and p['probability']==r['language_score']
                and x['language']==r['language'] and x['speaker_id']==r['speaker_id']
                and distance(r['text'],p['text'])==r['independent_difference'],'Incorrect pair '+k)
        if not audit.sound_check(r):continue
        checked,changed=audit.rescreen(x)
        if checked['decision']=='audit':
            direct[k]=None
            continue
        flags=set(checked['flags'])
        if checked['decision']!='review' or flags-SOFT:continue
        if checked['status']!='asr_candidate' and not set(checked['reasons'])&{'verify_channel','joined_short','check_clustering'}:continue
        e=acoustic.get(k)
        if not e or not audit.clean_support(e):continue
        require(e['clip_sha256']==r['clip_sha256'],'Stale evidence')
        if 'verify_channel' in flags and e.get('opposite_speech',1)>0:continue
        if 'check_speech' in flags and (e['speech_coverage']<.9 or r['independent_difference']>.10
                                        or max(s['no_speech'] for s in p['spans'])>=.90):continue
        if flags&{'verify_channel','check_clustering','joined_short'}:
            if k in prior:e['best_other']=max(e['best_other'],prior[k]['best_other'])
            if e['second_match']<.50 or e['second_match']-e['best_other']<.05:continue
            retest[k]=e
        else:
            direct[k]=e
    audit.confirm(retest,acoustic,orig,selected,sample)
    for k,e in retest.items():
        if e['second_match']>=.50 and e['second_match']-e['best_other']>=.05:
            direct[k]=e
    require(len(previous)==3 and len(direct)==46,'Unexpected release count. Inspect source versions.')
    require(not (set(direct)&set(training)) and not (set(direct)&set(previous)),'Overlapping tiers')
    return previous,direct


def build():
    require(not OUT.exists(),'Use a new output path to preserve existing exports')
    args=audit.load()
    rows,training,reviews,sample,held,primary,orig,selected,base=args
    previous,added=extended(*args)
    print('Additional candidates',len(added),flush=True)
    cards=audit.idx(audit.DATA/'display.jsonl')
    allrows=[];chosen=[];original=[]
    for folder in ('training','all-clips'):
        (OUT/folder/'audio').mkdir(parents=True,exist_ok=True)
    for k,r in rows.items():
        tier='original' if k in training else 'rechecked' if k in previous else 'extended' if k in added else None
        data=(audit.DATA/'all-clips'/r['file_name']).read_bytes()
        require(hashlib.sha256(data).hexdigest()==r['clip_sha256'],'Invalid audio '+k)
        (OUT/'all-clips'/r['file_name']).write_bytes(data)
        item=dict(r,original_route=r['route'],training_tier=tier)
        if tier:
            require(k not in sample and k.split('_')[0] not in held and r['text'].strip()
                and r['language_score']>=LANG and r['independent_difference']<=MAX_DIFF
                and r['routing']=='screened' and not r['human_verified'],'Ineligible '+k)
            if tier=='rechecked':
                item.update(previous[k])
            if tier=='extended':
                item.update(route='silver',resolved_flags=r['reasons'],reasons=[],needs_review=False,
                            label_type='silver',local_evidence=added[k])
            if tier!='original':
                item['whisper_word_timestamps']=audit.rescreen(orig[k])[0]['prediction']['words']
            chosen.append(item)
            (OUT/'training'/r['file_name']).write_bytes(data)
            original.append(dict(id=k,file_name=r['file_name'],text=r['whisper_text'],model=r['whisper_model'],
                                 clip_sha256=r['clip_sha256'],training_tier=tier))
        allrows.append(item)
        card=cards[k]
        require(card['clip_sha256']==r['clip_sha256'] and card['text']==r['text'] and
                card['whisper_text']==r['whisper_text'],'Display mismatch')
        card.update(training_tier=tier,route=item['route'],reasons=item['reasons'],resolved_flags=item['resolved_flags'])
    require(len(chosen)==len({r['clip_sha256'] for r in chosen})==164,'Duplicate training audio')
    write(OUT/'training/metadata.jsonl',chosen)
    write(OUT/'training/whisper-original.jsonl',original)
    write(OUT/'training/check-before-use.jsonl',(r for r in chosen if r['needs_review'] or r['training_tier']=='extended'))
    write(OUT/'all-clips/metadata.jsonl',allrows)
    write(OUT/'display.jsonl',cards.values())
    for name in ('pipeline-summary.json','withheld.jsonl'):
        shutil.copyfile(audit.DATA/name,OUT/name)
    def cohort(group):
        return dict(count=len(group),seconds=round(sum(r['duration'] for r in group),3),
                    model_verified=sum(r['model_verified'] for r in group),
                    languages=Counter(r['language'] for r in group))
    info=json.loads((audit.DATA/'summary.json').read_text())
    info.update(training=len(chosen),routes=Counter(r['route'] for r in allrows),
                training_stats=cohort(chosen),tiers={t:cohort([r for r in chosen if r['training_tier']==t])
                for t in ('original','rechecked','extended')},
                extended_policy=dict(language_score=LANG,max_difference=MAX_DIFF))
    (OUT/'summary.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    (OUT/'training/README.txt').write_text("""164 machine-labelled training candidates. No human certification.
Use text in metadata.jsonl as the IndicConformer target. Resolve file_name relative to this folder.
Each WAV is 16 kHz mono PCM16. Speaker IDs are local to a recording and channel.
training_tier separates 115 original, 3 strict rechecks and 46 extended candidates.
The strict rules require 85% language confidence and at most 20% normalized text difference.
The extended rules use 80% and 25% respectively. Acoustic safeguards still apply.
The model_verified flag always uses the stricter 20% text comparison.
Check-before-use lists all 46 additions and 6 original clips with damaged Whisper comparison text.
Review before training. Never mix with the other training or all-clips folders. Keep private.
""",encoding='utf8')
    print(json.dumps(info['tiers']),info['training_stats'],flush=True)


def finish():
    render(OUT)
    with (OUT/'START-HERE.txt').open('a',encoding='utf8') as f:
        f.write("""
This extended release uses 115 original, 3 rechecked, and 46 extended candidates.
The 46 use 80% language confidence and up to 25% character difference. Listen to
these first. Filter by training tier. See training/README.txt for label provenance.
pipeline-summary.json describes the earlier strict selection. summary.json is current.
""")
    with zipfile.ZipFile(OUT.parent/'Training-164.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted((OUT/'training').rglob('*')):
            if f.is_file():z.write(f,f.relative_to(OUT/'training'))
    package(OUT,Path('deliverables/gnani-pipeline.zip'))


if __name__=='__main__':
    import sys
    if '--finish' not in sys.argv:build()
    if '--prepare' not in sys.argv:finish()
