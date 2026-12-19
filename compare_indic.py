from pathlib import Path
import hashlib,json,zipfile,sys
from validate import distance,read,save,normalize
from audit import BASE

def merge(path):
    if path.suffix=='.zip':
        with zipfile.ZipFile(path) as z:
            raw=z.read('indic.jsonl').decode('utf8')
        rows=[json.loads(line) for line in raw.splitlines()]
    else:
        rows=read(path)
    whisper={r['id']:r for r in read(BASE/'screened.jsonl') if r['language']!='und'}
    if set(whisper)!={r['id'] for r in rows} or len(whisper)!=len(rows):
        raise ValueError('Mismatch in Indic selection')
    report=[]
    for r in rows:
        w=whisper[r['id']]
        if r['clip_sha256']!=w['prediction']['clip_sha256'] or w['language']!=r['language']:
            raise ValueError('Clip or language mismatch')
        d=distance(w['prediction']['text'],r['text'])
        report.append(dict(id=r['id'],language=w['language'],whisper=w['prediction']['text'],
                           indic=r['text'],difference=d,file='../../../speech/'+w['file'],
                           decision='review' if w['decision']=='audit' and (d>.20 or not normalize(r['text'])) else w['decision'],
                           approved=False))
    save(BASE/'independent-comparison.jsonl',report)
    print(len(report),'compared,',sum(r['difference']<=.20 for r in report),'within 20% difference')
    template=Path('listen.html').read_text(encoding='utf8')
    display=[]
    for r in report:
        w=whisper[r['id']]
        display.append(dict(source=w['source'],channel=w['channel'],active_clusters=w['active_clusters'],
            speaker_id=w['speaker_id'],start=w['start'],duration=w['duration'],sample_rate=w['sample_rate'],
            file=r['file'],language=r['language'],status=r['decision'],reasons=w['flags']+(['indic_disagreement'] if r['difference']>.20 else []),
            hypothesis=r['whisper'],guess=w['prediction']['language'],score=w['prediction']['probability'],
            model='Large V3',baseline='IndicConformer',other_language='routed '+r['language'],
            other_text=r['indic'],distance=r['difference']))
    page=template.replace('/*MANIFEST*/[]',json.dumps(display).replace('<',r'\u003c')).replace('Tiny is for comparison only.','IndicConformer uses the screened language. Agreement cannot establish correctness.')
    (BASE/'independent.html').write_text(page,encoding='utf8')

if __name__=='__main__':
    merge(Path(sys.argv[1]) if len(sys.argv)>1 else BASE/'indic.jsonl')
