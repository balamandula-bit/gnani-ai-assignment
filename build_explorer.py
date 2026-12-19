"""Build an offline ASR listening package from a completed local run."""
import argparse
import hashlib
import io
import json
import shutil
import wave
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from validate import distance,normalize
from indic import REV
from export_dataset import POLICY

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / 'deliverables/Gnani-ASR-Review'


def verification(a,b):
    if not normalize(a) or not normalize(b):
        return None,'no_pair'
    diff=distance(a,b)
    return diff,'model_verified' if diff<=POLICY['max_difference'] else 'disagreement'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(file):
    with file.open(encoding='utf8') as f:
        for line in f:
            yield json.loads(line)


def write(file, rows):
    with file.open('w', encoding='utf8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def index(file):
    result = {}
    for row in read(file):
        require(row['id'] not in result, f'Duplicate ID in {file}')
        result[row['id']] = row
    return result


def peaks(blob, item):
    with wave.open(io.BytesIO(blob)) as f:
        n = f.getnframes()
        require((f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, 16000)
                and n == item['end'] - item['start'] and abs(n/16000-item['duration']) < .001,
                'Unexpected audio format or length for ' + item['id'])
        pcm = np.frombuffer(f.readframes(n), dtype='<i2')
    require(len(pcm) == n and n > 0, 'Truncated audio')
    # Equal time bins, scaled per clip for display only.
    edges = np.arange(120, dtype=np.int64) * n // 120
    envelope = np.maximum.reduceat(np.abs(pcm.astype(np.int32)), edges)
    return np.rint(100 * envelope / max(1, int(envelope.max()))).astype(int).tolist()


def collect(root, results, training, out):
    clips = out / 'all-clips'
    train = out / 'training'
    for folder in clips, train:
        (folder / 'audio').mkdir(parents=True, exist_ok=True)
    selected = index(training / 'metadata.jsonl')
    queue = index(results / 'review-queue.jsonl')
    screened = index(results / 'screened.jsonl')
    refs = index(results / 'indic.jsonl')
    primary = index(results / 'indic-primary/transcripts.jsonl')
    require(primary.keys() == screened.keys(), 'Missing Indic routing decisions')
    held = {k: r for k,r in queue.items() if r['route'] == 'withheld'}
    require(not (selected.keys() & queue.keys()), 'Training and queue overlap')
    require(screened.keys() == (selected.keys() | queue.keys()) - held.keys()
            and refs.keys() <= screened.keys(), 'Incomplete screening or unexpected validator IDs')
    segments = index(results / 'segments.jsonl' if (results / 'segments.jsonl').exists()
                     else root / 'speech/segments.jsonl')
    require(segments.keys() == selected.keys() | queue.keys(), 'Missing decisions')
    write(out / 'withheld.jsonl', held.values())
    rows, subset, display = [], [], []
    for i, (key, s) in enumerate(screened.items(), 1):
        item = segments[key]
        p = s['prediction']
        ref = refs.get(key)
        main = primary[key]
        is_train = key in selected
        a = selected[key] if is_train else queue[key]
        route = 'silver' if is_train else a['route']
        require(p['id'] == key and s['file'] == item['file'] == 'clips/'+key+'.wav'
                and Path(key).name == key and a['source_sha256'] == item['sha256']
                and a['speaker_id'] == item['speaker_id'] and a['language'] == s['language']
                and a['text'] == p['text'] and a['language_score'] == p['probability']
                and all(a[k] == item[k] for k in ('source_start','source_end','source_rate','channel','duration')),
                'Metadata mismatch for ' + key)
        blob = (root / 'speech' / item['file']).read_bytes()
        digest = hashlib.sha256(blob).hexdigest()
        require(a['clip_sha256'] == digest == p['clip_sha256'], 'Audio mismatch for ' + key)
        require(main['clip_sha256'] == digest and
                (main['revision'] == REV if main['language'] else not main['text']),
                'Indic identity mismatch for '+key)
        diff,verdict = verification(main['text'],p['text'])
        require(diff == main['distance'], 'Incorrect model comparison for '+key)
        if ref:
            require(ref['clip_sha256'] == digest and ref['language'] == a['language']
                    and main['text'] == ref['text'] and main['language'] == ref['language']
                    and abs(ref['distance'] - a['independent_difference']) < 1e-6, 'Validator mismatch for ' + key)
        else:
            require(a['independent_difference'] is None, 'Missing validator result')
        wave_data = peaks(blob, item)
        name = 'audio/' + key + '.wav'
        (clips / name).write_bytes(blob)
        warning = 'empty' if not a['text'].strip() else 'replacement' if '\ufffd' in a['text'] else ''
        row = {k:v for k,v in a.items() if k not in ('file','validator','validator_revision','run','min_word_score','avg_logprob_min')}
        row.update(file_name=name, route=route, reasons=a.get('reasons', []),
                   independent_lid=s.get('independent_lid'),
                   text=main['text'], model='IndicConformer-CTC' if main['language'] else None,
                   revision=main['revision'], hint=main['language'], routing=main['routing'],
                   independent_difference=diff, verification=verdict, model_verified=verdict=='model_verified',
                   whisper_model=a['model'], whisper_run=a['run'],
                   whisper_text=a['text'], whisper_word_timestamps=p['words'], whisper_spans=p['spans'],
                   text_issue=warning or None, needs_review=bool(warning or route in ('review','retranscribe')),
                   language_guess=p['language'], top_languages=p['top_languages'],
                   active_clusters=item['active_clusters'], resolved_flags=s.get('prior_flags', []))
        if is_train:
            require(main['routing']=='screened' and ref and diff is not None and diff<=.2
                    and not any(token in main['text'] for token in ('<unk>','\ufffd')),
                    'Unsafe Indic training transcript for '+key)
            require(a['file_name'] == name and (training/name).read_bytes() == blob,
                    'Training copy mismatch for ' + key)
            (train/name).write_bytes(blob)
            subset.append(row)
        rows.append(row)
        card = {k:row[k] for k in ('id','file_name','source','speaker_id','channel','duration','text',
            'language','language_score','language_guess','route','reasons','resolved_flags','text_issue',
            'whisper_text','hint','routing','independent_difference','verification','model_verified',
            'human_verified','clip_sha256','source_start','source_rate','source_end')}
        card['peaks'] = wave_data
        if row['independent_lid']:
            card['independent_lid']=row['independent_lid']
        display.append(card)
        if i % 1000 == 0:
            print(i,'clips checked',flush=True)
    write(clips/'metadata.jsonl', rows)
    write(train/'metadata.jsonl', subset)
    write(train/'whisper-original.jsonl', selected.values())
    write(train/'check-before-use.jsonl', (r for r in subset if r['needs_review']))
    shutil.copyfile(training/'summary.json', out/'pipeline-summary.json')
    summary = dict(playable=len(rows), withheld=len(held), training=len(subset),
                   recordings=len({r['source_sha256'] for r in rows}),
                   seconds=round(sum(r['duration'] for r in rows),3),
                   with_text=sum(bool(r['text'].strip()) for r in rows),
                   with_whisper_text=sum(bool(r['whisper_text'].strip()) for r in rows),
                   with_either_text=sum(bool(r['text'].strip() or r['whisper_text'].strip()) for r in rows),
                   routing=Counter(r['routing'] for r in rows),
                   indic_attempts=sum(bool(r['hint']) for r in rows),
                   text_pairs=sum(r['independent_difference'] is not None for r in rows),
                   verification=Counter(r['verification'] for r in rows),
                   max_difference=POLICY['max_difference'],
                   whisper_text_issues=Counter(r['text_issue'] for r in rows if r['text_issue']),
                   training_warnings=sum(r['needs_review'] for r in subset),
                   routes=Counter(r['route'] for r in rows),
                   languages=Counter(r['language'] for r in rows))
    print(summary,flush=True)
    (out/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
    write(out/'display.jsonl', display)
    (train/'README.txt').write_text(f"""This is a separate copy of the {len(subset)} machine-selected candidates.
They are already present in all-clips. Do not concatenate the folders.
Use metadata.jsonl for IndicConformer targets. whisper-original.jsonl preserves the original
Whisper training candidates for comparison only. The selected IDs and audio are unchanged.
No labels are human certified. Check the {summary['training_warnings']} records in check-before-use.jsonl
for unreadable characters in the Whisper comparison before using them in training.
""", encoding='utf8')


def render(out):
    info = json.loads((out/'summary.json').read_text(encoding='utf8'))
    cards = list(read(out/'display.jsonl'))
    require(len(cards) == info['playable'], 'Incomplete display data')
    payload = json.dumps(dict(info=info,rows=cards), separators=(',',':'),ensure_ascii=False,allow_nan=False)
    template = (HERE / 'explorer.html').read_text(encoding='utf8')
    require(template.count('/*DATA*/') == 1, 'Missing dashboard template marker')
    (out/'dashboard.html').write_text(template.replace('/*DATA*/',payload.replace('<',r'\u003c')), encoding='utf8')
    (out/'START-HERE.txt').write_text(f"""MULTILINGUAL ASR  /  PRIVATE REVIEW COPY

Extract the whole archive first, then open dashboard.html in a browser.
Keep it beside all-clips. No login, server, installation or network is needed.
Audio and transcripts may contain personal information. Keep this copy private.
To record a correction, use + Review beside the Indic transcript. Use the Notes
download button before closing or refreshing the tab. Notes stay separate from labels.

all-clips/metadata.jsonl    {info['playable']:,} playable segments, including the training candidates.
training/metadata.jsonl     {info['training']} machine-selected clips copied separately for convenience.
withheld.jsonl             {info['withheld']} intervals with no playable export. They are outside the explorer.
summary.json               Counts and duration for this release.
pipeline-summary.json      Original decisions and thresholds.

Each JSONL line represents one clip. Resolve file_name within its own folder.
Audio is mono 16 kHz PCM16 WAV. Source frame indices are zero-based and end-exclusive.
Whisper word and span times in seconds refer only to whisper_text. Channels start at zero.
Speaker identifiers are local to a recording and channel. A missing speaker is unresolved.
The dashboard shows screened language. 'und' means uncertain. Language scores refer to
the Whisper guess. Difference is normalized character distance between both outputs
where both have usable text. Neither score establishes transcription accuracy.
Model verified means the two non-empty normalized texts have character distance
at most 20%. This checks agreement only. Language screening, audio quality,
review status and training membership are independent. human_verified remains false.

text = IndicConformer output ({info['with_text']:,} non-empty). whisper_text = earlier Whisper output
({info['with_whisper_text']:,} non-empty). Empty strings are intentional. No silent substitution.
hint = vocabulary selected for Indic decoding. routing explains how it was chosen.
All context-based hints are tentative. Decisions and reasons refer to original screening.
text_issue refers to the original Whisper text. U+FFFD is preserved in that comparison.
{info['training_warnings']} training candidates need a text check. See training/check-before-use.jsonl.
Reserved clips must remain outside training. Review and retranscription labels are provisional.
Do not combine all-clips and training for model training. No clip is human certified.
If a pipeline folder is included, see pipeline/README.md for the single-command runner.
""", encoding='utf8')


def package(out, source=None):
    dest = out.parent/(out.name+'.zip')
    tmp = dest.with_suffix('.zip.tmp')
    audio = {}
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for name in ('START-HERE.txt','dashboard.html','summary.json','pipeline-summary.json','withheld.jsonl',
                     'training/README.txt','training/check-before-use.jsonl','training/whisper-original.jsonl'):
            z.write(out/name,name)
        for folder in ('training','all-clips'):
            name = folder+'/metadata.jsonl'
            z.write(out/name,name)
            for r in read(out/name):
                path = folder+'/'+r['file_name']
                require(path not in audio, 'Duplicate clip path')
                audio[path] = r['clip_sha256']
                z.write(out/path,path)
        if source:
            with zipfile.ZipFile(source) as src:
                for name in src.namelist():
                    z.writestr('pipeline/'+name,src.read(name))
    with zipfile.ZipFile(tmp) as z:
        require(len(z.namelist()) == len(set(z.namelist())), 'Duplicate ZIP entries')
        for name in z.namelist():
            data = z.read(name)
            if name in audio:
                require(hashlib.sha256(data).hexdigest() == audio[name], 'Bad ZIP member ' + name)
    tmp.replace(dest)
    print(dest,dest.stat().st_size,'bytes verified')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run',type=Path, help='Use a local run folder containing outputs.')
    p.add_argument('--out',type=Path)
    p.add_argument('--stage',choices=['collect','render','archive','all'],default='all')
    p.add_argument('--source-zip',type=Path)
    args = p.parse_args()
    root = (args.run or HERE)/'outputs'
    out = args.out or (args.run/'explorer' if args.run else DEFAULT)
    results = root/'asr/large-v3'/('rescored' if args.run else 'v3')
    training = root/'dataset'/('silver' if args.run else 'silver-v3')
    if args.stage in ('all','collect'):
        if out.exists():
            raise SystemExit('Choose a fresh destination with --out to preserve previous exports.')
        collect(root, results, training, out)
    if args.stage in ('all','render'):
        render(out)
    if args.stage in ('all','archive'):
        package(out,args.source_zip)
