from pathlib import Path
from validate import distance,normalize
from transcribe import read,save
from export_dataset import POLICY
import indic

SOFT={'verify_channel','segmentation_review','check_clustering','check_speech','joined_short'}

def eligible(r):
    p=r['prediction']
    return (r['decision']=='review' and bool(r['flags']) and not set(r['flags'])-SOFT
            and (r['status']=='asr_candidate' or bool({'check_clustering','verify_channel','joined_short'} & set(r['reasons'])))
            and r['language']!='und' and r['speaker_id'] and len(r['active_clusters'])==1
            and p['probability']>=POLICY['language_score'] and p['spans']
            and min(s['logprob'] for s in p['spans'])>=POLICY['min_logprob'])

def prepare(folder):
    dest=folder/'checks'
    pool=[r for r in read(folder/'screened.jsonl') if eligible(r)]
    pool.sort(key=lambda r:('verify_channel' not in r['flags'],'check_clustering' not in r['flags']))
    print('Checking',len(pool),flush=True)
    save(dest/'screened.jsonl',pool)
    indic.run(dest)


def resolve(r,e,ref):
    """Resolve only the original review hints with positive clip-level evidence."""
    if not eligible(r) or not e or not ref:
        return r
    p=r['prediction']
    if any(x['id']!=r['id'] or x['clip_sha256']!=p['clip_sha256'] for x in (ref,e)):
        raise ValueError('Recheck identity mismatch')
    if ref['language']!=r['language'] or ref['revision']!=indic.REV:
        raise ValueError('Recheck model or language mismatch')
    failed=[]
    if e['other_speaker'] or e['turn_coverage']<.90 or e['edge_gap']>.15:
        failed.append('insufficient_turn_support')
    if e['speech_coverage']<.80:
        failed.append('insufficient_voice_activity')
    if 'verify_channel' in r['flags']:
        if e.get('opposite_speech',1)>0 or e.get('isolation_db',-1)<15:
            failed.append('channel_not_isolated')
    if set(r['flags']) & {'check_clustering','verify_channel','joined_short'}:
        if e['second_match']<.50 or e['second_match']-e['best_other']<.05:
            failed.append('ambiguous_cluster')
    diff=distance(p['text'],ref['text'])
    if not normalize(ref['text']) or diff>POLICY['max_difference']:
        failed.append('independent_disagreement')
    if 'check_speech' in r['flags'] and (
            e['speech_coverage']<.90 or diff>.10 or max(s['no_speech'] for s in p['spans'])>=.90):
        failed.append('unresolved_silence_score')
    if failed:
        return dict(r,flags=r['flags']+failed)
    return dict(r,decision='audit',status='asr_candidate',flags=[],
                prior_flags=r['flags'],prior_status=r['status'],evidence=e)


def finalize(folder):
    dest=folder.parent/'rescored'
    checks=folder/'checks'
    rows=read(folder/'screened.jsonl')
    refs=read(checks/'indic.jsonl')
    evidence=read(checks/'evidence.jsonl')
    byid={r['id']:r for r in refs}
    support={r['id']:r for r in evidence}
    if set(support)!={r['id'] for r in rows if eligible(r)} or not set(byid)<=set(support):
        raise ValueError('Incomplete or stale segment evidence')
    updated=[resolve(r,support.get(r['id']),byid.get(r['id'])) for r in rows]
    save(dest/'screened.jsonl',updated)
    save(dest/'indic.jsonl',read(folder/'indic.jsonl')+refs)
    save(dest/'run.json',read(folder/'run.json'))
    return dest


def improve(folder):
    from evidence import measure
    prepare(folder)
    measure(folder)
    return finalize(folder)

if __name__=='__main__':
    prepare(Path('outputs/asr/large-v3/all'))
