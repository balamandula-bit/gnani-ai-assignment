"""Local or GPU transcription with content-addressed checkpoints."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import time

import soundfile as sf

ROOT = Path("outputs/speech")


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w",encoding="utf8") as file:
        for row in rows:
            print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=file)
    temp.replace(path)


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def select(rows, scope):
    eligible = [r for r in rows if r["file"] and r["status"] in ("review","asr_candidate")]
    if scope=="all":
        return eligible
    if scope=="candidates":
        return [r for r in eligible if r["status"]=="asr_candidate"]
    groups = defaultdict(list)
    for r in eligible:
        groups[r["source"],r["channel"]].append(r)
    selected = []
    for group in groups.values():
        anchor = min(group,key=lambda r:(r["status"]!="asr_candidate",abs(r["duration"]-6),r["id"]))
        selected.append(anchor)
        if len(group)>1:
            near = [r for r in group if r!=anchor and r["speaker_id"] and
                    r["speaker_id"]==anchor["speaker_id"] and abs(r["start"]-anchor["start"])<=30*16000]
            if near:
                selected.append(min(near,key=lambda r:abs(r["duration"]-1.5)))
    return selected


def decode(model,x):
    parts,info = model.transcribe(x,task="transcribe",temperature=0,beam_size=3,
                                  condition_on_previous_text=False,word_timestamps=True,
                                  vad_filter=False,max_new_tokens=160)
    parts = list(parts)
    return dict(language=info.language,probability=float(info.language_probability),
                top_languages=[[code,float(p)] for code,p in (info.all_language_probs or [])[:3]],
                text="".join(p.text for p in parts).strip(),
                spans=[dict(start=p.start,end=p.end,logprob=p.avg_logprob,no_speech=p.no_speech_prob,
                            compression=p.compression_ratio) for p in parts],
                words=[dict(start=w.start,end=w.end,text=w.word,probability=w.probability)
                       for p in parts for w in p.words or []])


def run(model_path,scope,device):
    import faster_whisper
    import ctranslate2
    start = time.monotonic()
    rows = select(read(ROOT/"segments.jsonl"),scope)
    if not rows:
        raise ValueError("No eligible inputs")
    h = hashlib.sha256(Path(__file__).read_bytes())
    for file in sorted(model_path.iterdir()):
        if file.is_file() and file.suffix in (".json",".bin",".txt"):
            with file.open("rb") as f:
                h.update(hashlib.file_digest(f,"sha256").digest())
    config = dict(model=model_path.name,device=device,precision="int8" if device=="cpu" else "float16",
                  fingerprint=h.hexdigest(),faster_whisper=faster_whisper.__version__,ctranslate2=ctranslate2.__version__)
    tag = hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:16]
    out = Path("outputs/asr")/model_path.name/scope
    cache = out.parent/"cache"/tag
    model = None
    results = []
    for i,r in enumerate(rows,1):
        path = ROOT/r["file"]
        if path.resolve().parent != (ROOT/"clips").resolve() or path.name!=r["id"]+".wav":
            raise ValueError("Unexpected clip path")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        target = cache/(digest+".json")
        if not target.exists():
            if model is None:
                model = faster_whisper.WhisperModel(str(model_path.resolve()),device=device,
                    compute_type=config["precision"],cpu_threads=4,local_files_only=True)
            x,sr = sf.read(path,dtype="float32")
            if sr!=16000 or x.ndim!=1 or len(x)!=r["end"]-r["start"]:
                raise ValueError(path)
            save(target,[decode(model,x)])
        results.append(dict(id=r["id"],clip_sha256=digest,run=tag,**read(target)[0]))
        if i%10==0:
            print(i,len(rows),round(time.monotonic()-start,1),flush=True)
    save(out/"hypotheses.jsonl",results)
    stats = dict(**config,run=tag,count=len(rows),sources=len({r["source"] for r in rows}),
                 audio_seconds=sum(r["duration"] for r in rows),elapsed_seconds=time.monotonic()-start)
    save(out/"run.json",[stats])
    print(stats)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,default=Path("models/tiny"))
    p.add_argument("--scope",choices=["pilot","candidates","all"],default="pilot")
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=p.parse_args()
    run(args.model,args.scope,args.device)
