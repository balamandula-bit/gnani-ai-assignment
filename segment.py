"""Turn-aware segmentation and private mono export. Times are half-open samples."""
import hashlib
import json
import argparse
import time
from pathlib import Path
from collections import Counter
from itertools import groupby

import numpy as np
import soundfile as sf

from curate import save
from speech import jobs, waveform, RAW, RATE, OUT

MAX = 20*RATE


def partition(a, b, turns):
    relevant = [(max(a,l), min(b,h), s) for l,h,s in turns if l < b and h > a and h > l]
    points = sorted({a,b} | {v for l,h,_ in relevant for v in (l,h)})
    parts = []
    for l,h in zip(points,points[1:]):
        ids = tuple(sorted({s for x,y,s in relevant if x < h and y > l}))
        if parts and parts[-1][2] == ids:
            parts[-1][1] = h
        else:
            parts.append([l,h,ids])
    # Extend across small model boundary mismatches only when unambiguous.
    for i, (l,h,ids) in enumerate(parts):
        if not ids and h-l <= RATE*.3:
            neighbors = {parts[j][2] for j in (i-1,i+1) if 0 <= j < len(parts)}
            if len(neighbors)==1 and len(next(iter(neighbors)))==1:
                parts[i][2] = next(iter(neighbors))
    for ids, group in groupby(parts, key=lambda p:p[2]):
        chunk = list(group)
        yield chunk[0][0],chunk[-1][1],ids


def split_long(x, a, b):
    forced = b-a > MAX
    while b-a > MAX:
        # Prefer a low-energy 20 ms frame in the last four seconds.
        lo = a+16*RATE
        energy = np.mean(x[lo:a+MAX].reshape(-1,320)**2,axis=1)
        cut = lo+int(energy.argmin())*320+160
        yield a,cut,True
        a = cut
    yield a,b,forced


def candidates(x, data):
    spans = data["speech"]
    for i,(a,b) in enumerate(spans):
        if not 0 <= a < b <= len(x) or (i and a < spans[i-1][1]):
            raise ValueError("Invalid voice interval")
        for l,h,ids in partition(a,b,data["turns"]):
            for start,end,forced in split_long(x,l,h):
                reasons = []
                if not ids:
                    reasons.append("unknown_speaker")
                if len(ids)>1:
                    reasons.append("overlap")
                if forced:
                    reasons.append("forced_cut")
                if end-start < .25*RATE:
                    reasons.append("fragment")
                elif end-start < 2*RATE:
                    reasons.append("short")
                if start==0 or end==len(x):
                    reasons.append("source_edge")
                yield start,end,ids,reasons


def join_pairs(data,other=None):
    """Join two short VAD spans only when a single continuous speaker turn bridges them."""
    spans=data['speech']
    joined={}
    result=[]
    i=0
    while i<len(spans):
        a,b=spans[i]
        if i+1<len(spans) and b-a<2*RATE:
            c,d=spans[i+1]
            if (d-c<2*RATE and min(b-a,d-c)>=RATE*.5 and b-a+d-c>=2*RATE
                    and 0<c-b<=.6*RATE and a>0 and d<data['frames']):
                turns=[(l,h,k) for l,h,k in data['turns'] if l<d and h>a]
                bridge=any(l<=a+.1*RATE and h>=d-.1*RATE for l,h,k in turns)
                clear=not other or not any(l<d and h>a for l,h in other['speech'])
                if bridge and clear and len({k for _,_,k in turns})==1:
                    result.append([a,d])
                    joined[(a,d)]=[b,c]
                    i+=2
                    continue
        result.append([a,b])
        i+=1
    return dict(data,speech=result),joined


def export(r, data, other, folder, join_short=False):
    ch = data["channel"]
    x = waveform(r,ch)
    assert len(x)==data["frames"]
    prefix = r["sha256"][:16]+f"_c{ch}"
    cluster_count = len({t[2] for t in data["turns"]})
    joined={}
    if join_short:
        data,joined=join_pairs(data,other)
    for a,b,ids,reasons in candidates(x,data):
        gap=joined.get((a,b))
        if gap:
            reasons.append('joined_short')
        if cluster_count > 8:
            reasons.append("check_clustering")
        # Resampling can leave tiny residuals that vanish in 16-bit PCM.
        if np.max(np.abs(x[a:b])) < 1/32768:
            reasons.append("silence")
        if other and any(l < b and h > a for l,h in other["speech"]):
            reasons.append("simultaneous_channels")
        key = f"{prefix}_{a}_{b}"
        status = "review" if reasons or r["channels"]>1 else "asr_candidate"
        if r["channels"]>1:
            reasons.append("verify_channel")
        if {"fragment","overlap","silence"}.intersection(reasons):
            status = "withheld"
        file = None
        if status != "withheld":
            path = folder/(key+".wav")
            tmp = path.with_suffix(".tmp")
            sf.write(tmp,x[a:b],RATE,format="WAV",subtype="PCM_16")
            tmp.replace(path)
            file = path.relative_to(OUT).as_posix()
        yield dict(id=key,source=r["source"],sha256=r["sha256"],channel=ch,
                   start=a,end=b,sample_rate=RATE,duration=(b-a)/RATE,
                   source_start=round(a*r["rate"]/RATE),source_end=min(r["frames"],round(b*r["rate"]/RATE)),
                   source_rate=r["rate"],speaker_id=f"{prefix}_s{ids[0]}" if len(ids)==1 else None,
                   active_clusters=list(ids),file=file,status=status,reasons=reasons,joined_gap=gap)


def main(wait=0,join_short=False):
    tasks = jobs()
    fingerprint = hashlib.sha256(Path(__file__).read_bytes()+bytes([join_short])).hexdigest()[:12]
    folder = OUT/"clips"
    folder.mkdir(parents=True,exist_ok=True)
    rows, audit = [], []
    for digest, group in groupby(tasks,key=lambda t:t[0]["sha256"]):
        streams = {}
        for r,ch,version in group:
            path = OUT/"cache"/f"{digest}-{ch}-{version}.json"
            deadline = time.monotonic()+wait
            while not path.exists() and time.monotonic()<deadline:
                time.sleep(2)
            if not path.exists():
                raise SystemExit(f"Missing inference for {r['source']} channel {ch}. Run speech.py first.")
            streams[ch] = json.loads(path.read_text())
        with (RAW/r["source"]).open("rb") as src:
            if hashlib.file_digest(src,"sha256").hexdigest()!=digest:
                raise ValueError("Source changed: "+r["source"])
        for ch,data in streams.items():
            checkpoint = OUT/"parts"/f"{digest}-{ch}-{version}-{fingerprint}.jsonl"
            items = None
            if checkpoint.exists():
                items = [json.loads(line) for line in checkpoint.read_text().splitlines()]
                if any(t["source"] != r["source"] or (t["file"] and not (OUT/t["file"]).exists()) for t in items):
                    items = None
            if items is None:
                items = list(export(r,data,streams.get(1-ch),folder,join_short))
                save(checkpoint,items)
            print(r["source"],ch,len(items),flush=True)
            samples = sum(b-a for a,b in data["speech"])
            pauses=sum(t['joined_gap'][1]-t['joined_gap'][0] for t in items if t.get('joined_gap'))
            assert sum(t["end"]-t["start"] for t in items)==samples+pauses
            rows.extend(items)
            audit.append(dict(source=r["source"],channel=ch,version=version,
                              speech_seconds=samples/RATE,segments=len(items),
                              clusters=len({t[2] for t in data["turns"]}),
                              flag=None if items else "review_no_speech"))
    summary = dict(recordings=len(set(a["source"] for a in audit)),streams=len(audit),
                   no_speech=sum(not a["segments"] for a in audit),
                   segments=len(rows),status=Counter(t["status"] for t in rows),
                   reasons=Counter(reason for t in rows for reason in t["reasons"]),
                   seconds={status:round(sum(t["duration"] for t in rows if t["status"]==status),3)
                            for status in ("asr_candidate","review","withheld")})
    save(OUT/"segments.jsonl",rows)
    save(OUT/"channels.jsonl",audit)
    save(OUT/"summary.json",[summary])
    print(summary)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait",type=int,default=0,help="Seconds to wait per pending channel")
    main(parser.parse_args().wait)
