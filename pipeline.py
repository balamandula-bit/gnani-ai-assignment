"""Isolated local batch runner. No speech leaves the device."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

import av
import soundfile as sf
import curate, speech, segment, verify, transcribe, validate, indic
from export_dataset import package

HERE=Path(__file__).resolve().parent
MODELS=HERE/'models'
FORMATS={'.wav','.wave','.flac','.ogg','.opus','.mp3','.m4a','.aac','.wma','.aif','.aiff','.webm','.mp4','.mka','.m4b'}
REV='edaa852ec7e145841d8ffdb056a99866b5f0a478'


def convert(src,target):
    with av.open(str(src)) as media:
        stream=next(iter(media.streams.audio),None)
        if stream is None:
            raise ValueError('No audio stream')
        rate=stream.codec_context.sample_rate
        layout=stream.codec_context.layout
        if not rate or not layout or len(layout.channels)>8:
            raise ValueError('Unsupported layout or sample rate')
        resampler=av.AudioResampler(format='fltp',layout=layout,rate=rate)
        with sf.SoundFile(target,'w',samplerate=rate,channels=len(layout.channels),subtype='PCM_24') as out:
            for frame in media.decode(stream):
                for audio in resampler.resample(frame):
                    out.write(audio.to_ndarray().T)
            for audio in resampler.resample(None):
                out.write(audio.to_ndarray().T)
            if not out.tell():
                raise ValueError('No samples')


def stage(src,root):
    raw=root/'raw'
    raw.mkdir()
    mapping=[]
    def add(name,stream):
        i=len(mapping)
        suffix=Path(name).suffix.lower()
        if suffix not in FORMATS:
            mapping.append(dict(original=name,skipped='unsupported_format'))
            return
        dest=raw/f'{i:07}.wav'
        tmp=root/('input'+suffix)
        digest=hashlib.sha256()
        with tmp.open('wb') as f:
            while block:=stream.read(1024*1024):
                digest.update(block)
                f.write(block)
        try:
            if suffix in ('.wav','.wave'):
                try:
                    sf.info(tmp)
                    tmp.replace(dest)
                except sf.LibsndfileError:
                    convert(tmp,dest)
            else:
                convert(tmp,dest)
            mapping.append(dict(original=name,source=dest.name,original_sha256=digest.hexdigest()))
        except (av.error.FFmpegError,ValueError,sf.LibsndfileError) as exc:
            dest.unlink(missing_ok=True)
            mapping.append(dict(original=name,original_sha256=digest.hexdigest(),
                                error=str(exc).replace(str(tmp),name)))
        finally:
            tmp.unlink(missing_ok=True)
    if src.is_file() and src.suffix.lower()=='.zip':
        with zipfile.ZipFile(src) as z:
            entries=sorted((e for e in z.infolist() if not e.is_dir()),key=lambda e:e.filename)
            if sum(e.file_size for e in entries)>shutil.disk_usage(root).free:
                raise ValueError('Insufficient disk space')
            for entry in entries:
                with z.open(entry) as f:
                    add(entry.filename,f)
    else:
        files=sorted(src.rglob('*')) if src.is_dir() else [src]
        for path in files:
            if path.is_file() and not path.is_symlink():
                name=path.relative_to(src).as_posix() if src.is_dir() else path.name
                if path.suffix.lower() not in FORMATS:
                    mapping.append(dict(original=name,skipped='unsupported_format'))
                    continue
                with path.open('rb') as f:
                    add(name,f)
    return mapping


def models(name):
    path=MODELS/name
    if name=='large-v3':
        from huggingface_hub import snapshot_download
        ready=path/'.revision'
        if not ready.exists() or ready.read_text()!=REV or not (path/'model.bin').exists():
            snapshot_download('Systran/faster-whisper-large-v3',revision=REV,local_dir=path,
                              allow_patterns=['model.bin','*.json','vocabulary.*'])
            ready.write_text(REV)
    return path


def reuse_predictions(rows,folder):
    """Reuse this project's GPU run only if every exported clip matches by ID and SHA-256."""
    prior=HERE/'outputs/asr/large-v3/all'
    if not (prior/'hypotheses.jsonl').is_file() or not (prior/'run.json').is_file():
        return False
    run=transcribe.read(prior/'run.json')[0]
    if run['model']!='large-v3' or not any(p.get('revision')==REV for p in run.get('parents',[])):
        return False
    old={p['id']:p for p in transcribe.read(prior/'hypotheses.jsonl')}
    keep=[]
    for r in rows:
        if not r['file']:
            continue
        p=old.get(r['id'])
        if not p or p['run']!=run['run'] or p['clip_sha256']!=hashlib.sha256((speech.OUT/r['file']).read_bytes()).hexdigest():
            return False
        keep.append(p)
    transcribe.save(folder/'hypotheses.jsonl',keep)
    transcribe.save(folder/'run.json',[dict(run,count=len(keep),reused=True)])
    print('Reused hash-matched GPU predictions:',len(keep))
    return True


def process(work,model,device,check_language=False):
    os.chdir(work)
    raw=work/'raw'
    for k in ('VAD','SEG','EMB'):
        setattr(speech,k,str(HERE/getattr(speech,k)))
    speech.RAW=segment.RAW=raw
    indic.MODEL=MODELS/'indic'
    shutil.copyfile(HERE/'listen.html','listen.html')
    out=Path('outputs')
    if not any(raw.glob('*.wav')):
        raise SystemExit(f'No decodable audio. See {work}/outputs/input-map.jsonl')
    curate.audit(raw,out)
    for job in speech.jobs():
        speech.infer(job)
    segment.main(join_short=True)
    rows=verify.check()
    # Honor prior evaluation reservations even if the same audio is renamed.
    sample=HERE/'outputs/review/sample.jsonl'
    if sample.is_file():
        transcribe.save(out/'review/sample.jsonl',transcribe.read(sample))
    folder=out/'asr'/model/'all'
    if any(r['file'] for r in rows):
        if model!='large-v3' or not reuse_predictions(rows,folder):
            transcribe.run(models(model),'all',device)
    else:
        transcribe.save(folder/'hypotheses.jsonl',[])
        transcribe.save(folder/'run.json',[dict(model=model,count=0,run='no-speech')])
    validate.validate(folder)
    if model=='large-v3':
        indic.run(folder,True)
        from recheck import improve
        folder=improve(folder)
        if check_language:
            from lid_check import gate
            gate(folder)
    else:
        transcribe.save(folder/'indic.jsonl',[])
    package(folder,out/'dataset'/'silver')
    if model=='large-v3':
        from indic_primary import run as generate_indic
        from build_explorer import collect, render
        generate_indic(folder)
        explorer=work/'explorer'
        collect(out,folder,out/'dataset'/'silver',explorer)
        render(explorer)
        print('Indic training candidates:',explorer/'training/metadata.jsonl')
        print('All clips:',explorer/'all-clips/metadata.jsonl')
        print('Review:',explorer/'dashboard.html')
        print('Whisper comparison subset:',work/'outputs/dataset/silver.zip')
    else:
        print('Smoke test review:',work/folder/'final.html')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('input',type=Path)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--check-language',action='store_true')
    parser.add_argument('--smoke',action='store_true',help='Tiny integration test, never exports training labels')
    args=parser.parse_args()
    src=args.input.resolve(strict=True)
    runs=HERE/'outputs/runs'
    if runs.is_relative_to(src):
        parser.error('Select an audio folder that does not contain the output directory')
    runs.mkdir(parents=True,exist_ok=True)
    model='tiny' if args.smoke else 'large-v3'
    with tempfile.TemporaryDirectory(dir=runs) as tmp:
        root=Path(tmp)
        mapping=stage(src,root)
        key=hashlib.sha256(json.dumps(mapping,sort_keys=True).encode()).hexdigest()[:16]
        work=runs/(key+'-'+model+'-'+args.device+('-lid' if args.check_language else ''))
        work.mkdir(exist_ok=True)
        if not (work/'raw').exists():
            (root/'raw').rename(work/'raw')
        transcribe.save(work/'outputs/input-map.jsonl',mapping)
    print('Run:',work,flush=True)
    process(work,model,args.device,args.check_language)


if __name__=='__main__':
    main()
