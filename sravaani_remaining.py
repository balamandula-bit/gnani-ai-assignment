from pathlib import Path
import sravaani501 as s
from sravaani_pilot import audit,read,save
s.WORK=Path('outputs/sravaani-remaining')
s.DEST=Path('deliverables/SraVaani-remaining')
def prepare():
    old=audit.idx(Path('outputs/sravaani501/selection.jsonl'))
    protected=audit.idx(s.pilot.OUT/'training/metadata.jsonl')
    extra=audit.idx(Path('deliverables/SraVaani-501/additional-training/metadata.jsonl'))
    assert len(old)==501 and len(protected)==164 and len(extra)==75 and set(extra)<=set(old)
    rows=[r for r in read(s.pilot.DATA/'metadata.jsonl') if r['verification']=='disagreement'
          and r['id'] not in old and r['id'] not in protected]
    assert len(rows)==2376 and len({r['clip_sha256'] for r in rows})==2376
    save(s.WORK/'selection.jsonl',rows)
    *_,base=s.inputs()
    for name,flag in [('priority',True),('rest',False)]:
        save(s.WORK/name/'selection.jsonl',[r for r in rows if (r['id'] in base)==flag])

def cloud_result():
    import json,zipfile
    for path in Path('downloads').glob('remaining-results*.zip'):
        try:
            with zipfile.ZipFile(path) as z:
                item=z.getinfo('remaining-predictions.jsonl')
                if item.file_size>16_000_000:continue
                preds=[json.loads(line) for line in z.read(item).splitlines()]
            expected=read(s.WORK/'rest/selection.jsonl')
            if len(preds)==len(expected) and all(
                p['id']==r['id'] and p['clip_sha256']==r['clip_sha256'] and
                all(isinstance(p[key],str) for key in ('tdt','ctc')) for r,p in zip(expected,preds)):
                return preds
        except (ValueError,KeyError,TypeError,OSError,zipfile.BadZipFile):
            continue

def rest():
    cloud=cloud_result()
    if not cloud:
        s.pilot.infer(s.WORK/'rest',stop=cloud_result)
        cloud=cloud_result()
    tail=cloud or read(s.WORK/'rest/predictions.jsonl')
    print('Colab' if cloud else 'Local',len(tail))
    save(s.WORK/'predictions.jsonl',read(s.WORK/'priority/predictions.jsonl')+tail)

def confirm_speakers():
    sample,_,orig,selected,_,base=s.inputs()
    e=audit.idx(s.WORK/'checks/evidence.jsonl')
    audit.confirm(sorted(base),e,orig,selected,sample)
    save(s.WORK/'checks/retested.jsonl',[e[k] for k in sorted(base)])

if __name__=='__main__':
    prepare()
    s.pilot.infer(s.WORK/'priority')
    s.measure()
    confirm_speakers()
    rest()
    s.assess(remaining=True)
