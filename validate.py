"""Conservative screening. No model score can approve a training label."""
import argparse
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from transcribe import ROOT, read, save


def normalize(text):
    return " ".join("".join(c if unicodedata.category(c)[0] in "LMN" else " "
                            for c in unicodedata.normalize("NFC",text).casefold()).split())


def distance(a,b):
    a,b = normalize(a),normalize(b)
    prev = list(range(len(b)+1))
    for i,x in enumerate(a,1):
        curr = [i]
        for j,y in enumerate(b,1):
            curr.append(min(prev[j]+1,curr[-1]+1,prev[j-1]+(x!=y)))
        prev = curr
    return prev[-1]/max(len(a),len(b),1)


def repeated(text):
    words = normalize(text).split()
    for size in range(1,5):
        for i in range(len(words)-3*size+1):
            if words[i:i+3*size]==words[i:i+size]*3:
                return True
    return False


def context(r, nearby):
    if not r["speaker_id"]:
        return []
    return [p["language"] for q,p in nearby if q["id"]!=r["id"] and
            q["source"]==r["source"] and q["channel"]==r["channel"] and
            q["speaker_id"]==r["speaker_id"] and abs(q["start"]-r["start"])<=480000
            and q["duration"]>=3 and q["status"]=="asr_candidate"
            and p["probability"]>=.85 and p["text"]]


def screen(r,p,neighbors=(),second=None,baseline_only=False):
    flags = list(r["reasons"])
    if r["status"]!="asr_candidate":
        flags.append("segmentation_review")
    duration = r["duration"]
    lang = p["language"]
    top = p["top_languages"]
    margin = p["probability"]-(top[1][1] if len(top)>1 else 0)
    if p["probability"]<.70 or margin<.20:
        flags.append("uncertain_language")
        lang="und"
    if duration<2:
        flags.append("short_context")
        lang="und"
    if any(n!=p["language"] for n in neighbors):
        flags.append("context_conflict")
        lang="und"
    text = normalize(p["text"])
    spans,words = p["spans"],p["words"]
    if not text:
        flags.append("empty_text")
    if repeated(text):
        flags.append("repetition")
    if any(t["compression"]>2.4 for t in spans):
        flags.append("high_compression")
    if any(t["logprob"]< -1 for t in spans):
        flags.append("low_logprob")
    if any(t["no_speech"]>.6 for t in spans):
        flags.append("speech_conflict" if any(t["no_speech"]>.6 and t["logprob"]< -1
                                              for t in spans) else "check_speech")
    if len(text)/duration>25:
        flags.append("high_character_rate")
    if not words or not spans:
        flags.append("missing_alignment")
    else:
        if min(w["probability"] for w in words)<.25:
            flags.append("weak_word")
        if any(w["start"]<0 or w["end"]<=w["start"] or w["end"]>duration+.05
               for w in words) or any(x["end"]>y["start"]+.05 for x,y in zip(words,words[1:])):
            flags.append("timing_anomaly")
        if max(words[0]["start"],duration-words[-1]["end"])>max(.65,.20*duration):
            flags.append("uncovered_edge")
        if any(y["start"]-x["end"]>1.5 for x,y in zip(words,words[1:])):
            flags.append("internal_gap")
    disagreement = None
    if second is not None:
        if second["clip_sha256"]!=p["clip_sha256"] or second["run"]==p["run"]:
            raise ValueError("Comparison requires distinct runs on identical audio")
        disagreement = distance(p["text"],second["text"])
        if not baseline_only and disagreement>.20:
            flags.append("text_disagreement")
        if not baseline_only and second["language"]!=p["language"]:
            flags.append("language_disagreement")
            lang="und"
    if not text:
        lang="und"
    priority = "retranscribe" if {"empty_text","repetition","speech_conflict"}.intersection(flags) else (
        "review" if flags else "audit")
    return dict(**r,prediction=p,language=lang,neighbor_languages=list(neighbors),
                language_margin=margin,comparison_distance=disagreement,flags=flags,
                decision=priority,approved=False)


def validate(folder,comparison=None):
    sources = {r["id"]:r for r in read(ROOT/"segments.jsonl")}
    predictions = read(folder/"hypotheses.jsonl")
    run = read(folder/"run.json")[0]
    if len(predictions)!=run["count"] or len({p["id"] for p in predictions})!=len(predictions):
        raise ValueError("Incomplete run or duplicate IDs")
    other = {p["id"]:p for p in read(comparison/"hypotheses.jsonl")} if comparison else {}
    nearby = defaultdict(list)
    if comparison and set(other)!={p["id"] for p in predictions}:
        raise ValueError("Comparison requires matching clip IDs")
    for p in predictions:
        r=sources[p["id"]]
        if not r["file"] or r["status"]=="withheld" or p["run"]!=run["run"]:
            raise ValueError("Invalid manifest join")
        path=ROOT/r["file"]
        if path.resolve().parent!=(ROOT/"clips").resolve() or hashlib.sha256(path.read_bytes()).hexdigest()!=p["clip_sha256"]:
            raise ValueError("Audio mismatch")
        nearby[r["speaker_id"]].append((r,p))
    rows=[]
    for p in predictions:
        r=sources[p["id"]]
        rows.append(screen(r,p,context(r,nearby[r["speaker_id"]]),other.get(r["id"]),baseline_only=True))
    summary=dict(total=len(rows),approved=0,decisions=Counter(r["decision"] for r in rows),
                 languages=Counter(r["language"] for r in rows),flags=Counter(f for r in rows for f in r["flags"]),
                 compared=sum(r["comparison_distance"] is not None for r in rows))
    save(folder/"screened.jsonl",rows)
    save(folder/"summary.json",[summary])
    # Reuse the local player without embedding full word-level metadata.
    display = [dict(id=r["id"],source=r["source"],speaker_id=r["speaker_id"],channel=r["channel"],
                    active_clusters=r["active_clusters"],start=r["start"],duration=r["duration"],
                    sample_rate=r["sample_rate"],file="../../../speech/"+r["file"],
                    status=r["decision"],reasons=r["flags"],language=r["language"],
                    hypothesis=r["prediction"]["text"],guess=r["prediction"]["language"],
                    score=r["prediction"]["probability"]) for r in rows]
    if comparison:
        baseline=read(comparison/"run.json")[0]
        for item,row in zip(display,rows):
            ref=other[row["id"]]
            item.update(model=run["model"],baseline=baseline["model"],other_text=ref["text"],
                        other_language=ref["language"],distance=row["comparison_distance"])
    payload=json.dumps(display,ensure_ascii=False).replace("<",r"\u003c")
    template=Path("listen.html").read_text(encoding="utf8")
    (folder/"review.html").write_text(template.replace("/*MANIFEST*/[]",payload),encoding="utf8")
    print(summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path,nargs="?",default=Path("outputs/asr/tiny/pilot"))
    parser.add_argument("--compare",type=Path)
    args=parser.parse_args()
    validate(args.folder,args.compare)
