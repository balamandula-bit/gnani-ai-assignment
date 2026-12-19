"""Read-only reassessment of the 606 matching review clips. Write separate audit artifacts."""
from pathlib import Path
from collections import Counter
import hashlib, json, zipfile, shutil
import numpy as np
import soundfile as sf
from transcribe import read,save,ROOT
from validate import screen,normalize,distance
from export_dataset import POLICY,decide
from recheck import resolve, eligible, SOFT
from evidence import measure
from indic import REV

D=Path('outputs/asr/large-v3/v3')
DATA=Path('deliverables/Gnani-ASR-Review')
OUT=Path('outputs/audit-606')
PRIOR=D.parent/'all'
def idx(path):
    rows=read(path)
    index={r['id']:r for r in rows}
    if len(index)!=len(rows): raise ValueError('Duplicate ID in '+str(path))
    return index

def load():
    rows=idx(DATA/'all-clips/metadata.jsonl')
    training=idx(DATA/'training/metadata.jsonl')
    reviews={k:r for k,r in rows.items() if r['route']=='review' and r['model_verified']}
    if len(reviews)!=606 or len(training)!=115 or set(training)&set(reviews): raise ValueError('Unexpected release')
    sample=idx(Path('outputs/review/sample.jsonl'))
    held={k.split('_')[0] for k,r in sample.items() if r['split']=='evaluation'}
    primary=idx(D/'indic-primary/transcripts.jsonl')
    orig=idx(PRIOR/'screened.jsonl')
    selected=idx(D/'screened.jsonl')
    base=[]
    for k,r in reviews.items():
        x=orig[k]
        pred=x['prediction']
        if (r['clip_sha256']!=pred['clip_sha256'] or r['whisper_text']!=pred['text']
            or primary[k]['text']!=r['text'] or primary[k]['clip_sha256']!=r['clip_sha256']
            or primary[k]['revision']!=REV or primary[k]['language']!=r['hint']
            or x['language']!=r['language'] or x['speaker_id']!=r['speaker_id']
            or r['language_score']!=pred['probability'] or not normalize(r['text']) or not normalize(pred['text'])
            or distance(r['text'],pred['text'])!=r['independent_difference'] or r['independent_difference']>POLICY['max_difference']):
            raise ValueError('Prediction mismatch '+k)
        if (k not in sample and k.split('_')[0] not in held and r['routing']=='screened'
            and r['language_score']>=POLICY['language_score'] and r['speaker_id']
            and len(x['active_clusters'])==1 and pred['spans'] and min(s['logprob'] for s in pred['spans'])>=POLICY['min_logprob']):
            base.append(k)
    return rows,training,reviews,sample,held,primary,orig,selected,base

def expand():
    rows,training,reviews,sample,held,primary,orig,selected,base=load()
    # Keep every original competing reference. Add non-overlapping turns with
    # unambiguous attribution, regardless of the transcript or target language.
    channels={(orig[k]['sha256'],orig[k]['channel']) for k in base}
    old=idx(PRIOR/'checks/screened.jsonl')
    pool={k:orig[k] for k in base}
    for k,r in orig.items():
        if (r['sha256'],r['channel']) not in channels or k in pool: continue
        if k in old or (k in selected and k not in sample and r['speaker_id'] and len(r['active_clusters'])==1
                        and r['duration']>=2 and not set(r['reasons'])-{'check_clustering','verify_channel'}):
            pool[k]=r
    print('Target and support counts',len(base),len(pool),flush=True)
    save(OUT/'checks/screened.jsonl',pool.values())
    measure(OUT)



def rescreen(x):
    # Only drop zero-length whitespace tokens. Never alter a real word's time or the label.
    p=x['prediction']
    words=[w for w in p['words'] if w['text'].strip() or w['start']!=w['end']]
    item={k:v for k,v in x.items() if k not in ('prediction','language','neighbor_languages','language_margin',
          'comparison_distance','flags','decision','approved')}
    return screen(item,dict(p,words=words),x['neighbor_languages']),len(words)!=len(p['words'])


def sound_check(r):
    path=DATA/'all-clips'/r['file_name']
    if hashlib.sha256(path.read_bytes()).hexdigest()!=r['clip_sha256']:raise ValueError('Bad clip '+r['id'])
    x,sr=sf.read(path,dtype='float32')
    if sr!=16000 or x.ndim!=1 or len(x)!=round(16000*r['duration']) or sf.info(path).subtype!='PCM_16':
        raise ValueError('Format mismatch '+r['id'])
    return np.sqrt(np.mean(x*x))>=POLICY['min_rms'] and np.mean(np.abs(x)>=.999)<=POLICY['max_full_scale_fraction']


def clean_support(e):
    return not e['other_speaker'] and e['turn_coverage']>=.90 and e['edge_gap']<=.15 and e['speech_coverage']>=.80 and (
        'opposite_speech' not in e or (e['opposite_speech']==0 and e['isolation_db']>=15))


def confirm(choices,acoustic,orig,selected,sample):
    # Verify the two strongest clean, unique same-speaker references against
    # the hardest competing speaker from the entire expanded pool.
    import speech,sherpa_onnx as so
    from evidence import embedding
    extractor=so.SpeakerEmbeddingExtractor(so.SpeakerEmbeddingExtractorConfig(model=speech.EMB,num_threads=1))
    cache={}
    def vector(k):
        if k not in cache:
            cache[k]=embedding(extractor,sf.read(ROOT/orig[k]['file'],dtype='float32')[0])
        return cache[k]
    for k in choices:
        r=orig[k]
        if not set(r['flags'])&{'verify_channel','check_clustering','joined_short'}:continue
        def match(j):
            ref=orig[j]
            return (j!=k and j not in sample and j in selected and ref['speaker_id']==r['speaker_id']
                    and ref['duration']>=2 and ref['channel']==r['channel'] and ref['sha256']==r['sha256']
                    and not set(ref['reasons'])-{'check_clustering','verify_channel'}
                    and (r['end']<=ref['start'] or ref['end']<=r['start']) and clean_support(acoustic[j]))
        scores=sorted(((float(vector(k)@vector(j)),j) for j in acoustic if match(j) and vector(j) is not None),reverse=True)
        e=acoustic[k]
        e['reference_ids']=[j for _,j in scores[:2]]
        e['clean_support_count']=len(scores)
        e['second_match']=min(e['second_match'], scores[1][0] if len(scores)>1 else -1)


def report():
    rows,training,reviews,sample,held,primary,orig,selected,base=load()
    acoustic=idx(OUT/'checks/evidence.jsonl')
    prior=idx(PRIOR/'checks/evidence.jsonl')
    digests={r['clip_sha256'] for r in training.values()}
    assert len({r['clip_sha256'] for r in rows.values()})==len(rows)
    records={}
    candidates={}
    def qualify(k):
        r,ref=candidates[k],primary[k]
        revised=resolve(r,acoustic[k],ref)
        return decide(revised,ref,'large-v3')
    for k,r in reviews.items():
        x=orig[k]
        blockers=[]
        if k in sample or k.split('_')[0] in held: blockers.append('protected_reference_or_source')
        if r['routing']!='screened' or r['language']=='und' or r['language']!=r['hint']:blockers.append('language_unresolved')
        if r['language_score']<POLICY['language_score']:blockers.append('low_language_score')
        if not r['speaker_id'] or len(x['active_clusters'])!=1:blockers.append('speaker_unresolved')
        if min((s['logprob'] for s in r['whisper_spans']),default=-99)<POLICY['min_logprob']:blockers.append('low_logprob')
        if r['text_issue'] or any(t in r['text'] for t in ('<unk>','\ufffd')):blockers.append('damaged_text')
        if r['clip_sha256'] in digests: blockers.append('duplicate')
        if not sound_check(r):blockers.append('level_check')
        record=dict(id=k,source=r['source'],clip_sha256=r['clip_sha256'],language=r['language'],
                    language_score=r['language_score'],duration=r['duration'],text_difference=r['independent_difference'],
                    previous_reasons=r['reasons'],blockers=blockers,decision='hold')
        records[k]=record
        if k not in base:continue
        e=acoustic[k]
        if e['clip_sha256']!=r['clip_sha256']:raise ValueError('Bad evidence')
        if k in prior:
            e['best_other']=max(e['best_other'],prior[k]['best_other'])
            record['prior_second_match']=prior[k]['second_match']
            record['prior_best_other']=prior[k]['best_other']
        record['acoustic']=e
        check,changed=rescreen(x)
        record['whitespace_cleaned']=changed
        if not changed and check['flags']!=x['flags']:raise ValueError('Screen mismatch '+k)
        if check['decision']!='audit' and not eligible(check):
            blockers.extend([f for f in check['flags'] if f not in SOFT] or check['flags'])
        if not blockers:candidates[k]=check
    initial=[k for k in candidates if qualify(k)[0]=='silver']
    print('Provisional passes',len(initial),flush=True)
    confirm(initial,acoustic,orig,selected,sample)
    additions=[]
    for k,x in candidates.items():
        decision,reasons=qualify(k)
        a=records[k]
        if decision!='silver':
            a['blockers'].extend([f for f in reasons if f not in SOFT] or reasons)
            continue
        if k not in initial or a['blockers']:raise ValueError('Inconsistent pass')
        a['decision']='additional_candidate'
        r=reviews[k]
        if r['clip_sha256'] in digests:raise ValueError('Duplicate')
        digests.add(r['clip_sha256'])
        additions.append(dict(r,original_route=r['route'],route='silver',label_type='silver',needs_review=False,
                              reasons=[],resolved_flags=r['reasons'],audit=a,
                              whisper_word_timestamps=x['prediction']['words']))
    assert all(a['blockers'] or a['decision']=='additional_candidate' for a in records.values())
    stats=dict(audited=len(records),acoustic_rechecks=len(base),reference_pool_including_targets=len(acoustic),
               additional=len(additions),duration=round(sum(r['duration'] for r in additions),3),
               languages=Counter(r['language'] for r in additions),retained_for_review=len(records)-len(additions),
               first_blocker=Counter(a['blockers'][0] for a in records.values() if a['blockers']),
               policy=POLICY,original_training_unchanged=len(training),human_verified=0)
    save(OUT/'audit.jsonl',records.values())
    save(OUT/'summary.json',[stats])
    save(OUT/'metadata.jsonl',additions)
    print(stats)
    for r in additions:print(r['id'],r['language'],r['independent_difference'],r['resolved_flags'])

def export():
    out=Path('deliverables/Additional-606-audit.zip')
    additions=idx(OUT/'metadata.jsonl')
    stats=read(OUT/'summary.json')[0]
    note=f"""REVIEW AUDIT  /  SUPPLEMENT ONLY

{stats['audited']} review clips had matching model text within the 20% character-distance cutoff.
{stats['additional']} additional machine-labelled candidates passed the rechecks ({stats['duration']} seconds).
{stats['retained_for_review']} stay out of training. The earlier 115 candidates remain separate and unchanged.
No new candidate is human verified. Listen before adopting any addition.

metadata.jsonl and audio/ contain only the additions. Use text for the IndicConformer
target and whisper_text for comparison. Resolve file_name from this folder.
audit.jsonl contains every decision and blocker. summary.json counts the first
blocking reason per held clip. The full reasons can overlap.

The audit verified all WAV hashes, formats, levels, text distances and source exclusions.
It used the existing language, speaker, timing, no-speech, channel and signal thresholds.
Only zero-length whitespace tokens were removed for a second timing check. No spoken
word was retimed. The original audio, transcript and screening outputs are untouched.
For clips needing speaker confirmation, the pool includes additional same-channel
turns from the same recording. Two distinct clean speaker references must match at
0.50 or above and exceed the strongest competitor by at least 0.05. The comparison
keeps the previous competing score whenever it is higher. Protected sources and
sampled clips cannot be additions. This audit measures eligibility, not accuracy.

Reproduce locally in the original processed workspace with the full intermediate
outputs and source WAVs available. Run audit606.py using the project environment.
"""
    (OUT/'README.txt').write_text(note,encoding='utf8')
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ('metadata.jsonl','summary.json','audit.jsonl','README.txt'):z.write(OUT/name,name)
        z.write('audit606.py')
        for r in additions.values():
            z.write(DATA/'all-clips'/r['file_name'],r['file_name'])
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None and len(z.namelist())==len(additions)+5
        assert len(z.read('audit.jsonl').splitlines())==606
        with zipfile.ZipFile(DATA.with_suffix('.zip')) as source:
            assert source.read('training/metadata.jsonl')==(DATA/'training/metadata.jsonl').read_bytes()
            for r in read(DATA/'training/metadata.jsonl'):
                assert source.read('training/'+r['file_name'])==(DATA/'training'/r['file_name']).read_bytes()
            for r in additions.values():
                blob=z.read(r['file_name'])
                assert hashlib.sha256(blob).hexdigest()==r['clip_sha256']
                assert blob==source.read('all-clips/'+r['file_name'])
    print(out,out.stat().st_size,'bytes checked')

if __name__=='__main__':
    expand()
    report()
    export()
