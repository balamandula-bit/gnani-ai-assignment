"""Check private ZIPs without extracting them or loading models."""
import hashlib, io, json, sys, wave, zipfile
from collections import defaultdict
from pathlib import Path

def require(ok, message):
    if not ok:
        raise ValueError(message)

def manifest(z,name):
    rows=[json.loads(line) for line in z.read(name).splitlines()]
    index={r['id']:r for r in rows}
    require(len(index)==len(rows),name)
    return index

def inspect(path, count, prefix):
    with zipfile.ZipFile(path) as z:
        require(len(set(z.namelist()))==len(z.namelist()),'Duplicate ZIP names')
        rows=manifest(z,prefix+'metadata.jsonl')
        require(len(rows)==count and len({r['clip_sha256'] for r in rows.values()})==count,'Wrong count or duplicate audio')
        if prefix:
            train=manifest(z,prefix+'train.jsonl')
            review=manifest(z,prefix+'review-first.jsonl')
            require(len(train)==951 and len(review)==22 and not train.keys()&review.keys(),'Invalid split')
            for k,r in (train|review).items():
                require(rows[k]==r and bool(r['needs_review'])==(k in review),k)
            require('dashboard.html' in z.namelist(),'Dashboard missing')
        for k,r in rows.items():
            data=z.read(prefix+r['file_name'])
            require(hashlib.sha256(data).hexdigest()==r['clip_sha256'],k)
            with wave.open(io.BytesIO(data)) as f:
                require((f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,16000,2),k)
                require(abs(f.getnframes()/16000-r['duration'])<.001,k)
        print(path.name,len(rows),'files checked')
        return rows

def main(root):
    archive = root / 'ASR-Training-Dataset.zip'
    if not archive.exists():
        archive = root / 'Candidates-973.zip'  # Original release
    candidates=inspect(archive,973,'all-clips/')
    test=inspect(root/'Test-204.zip',204,'')
    for key in ('source_sha256','clip_sha256'):
        require(not {r[key] for r in test.values()} & {r[key] for r in candidates.values()},'Test overlap')
    ranges=defaultdict(list)
    for k,r in candidates.items():
        require(r['text'].strip() and r['speaker_id'] and r['language']!='und' and r['validator_text'].strip(),k)
        require(0<=r['independent_difference']<=r['validator_threshold']<=.25,k)
        a,b=r['source_start'],r['source_end']
        spans=ranges[r['source_sha256'],r['channel']]
        require(a<b and not any(a<d and b>c for c,d in spans),'Overlap '+k)
        spans.append((a,b))
    if (root/'Review-all.zip').exists():
        allrows=inspect(root/'Review-all.zip',5632,'all-clips/')
        require({k for k,v in allrows.items() if v['route']=='reserved'}==set(test),'Test index')
        require(all(allrows[k]==v for k,v in candidates.items()),'Candidate mismatch')
    print('PASS. No recording overlap between candidates and test.')
if __name__=='__main__':
    main(Path(sys.argv[1]))
