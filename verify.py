"""Audit every clip against its source manifest and build a local listening index."""
import json
from collections import defaultdict
from pathlib import Path

import soundfile as sf

from speech import OUT, RATE, jobs


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def check():
    rows = load(OUT/"segments.jsonl")
    streams = load(OUT/"channels.jsonl")
    expected = {(r["sha256"],ch):(r,v) for r,ch,v in jobs()}
    if len(streams)!=len(expected):
        raise ValueError("Incomplete channel inventory")
    by_stream = defaultdict(list)
    seen = set()
    for row in rows:
        a,b = row["start"],row["end"]
        key = row["sha256"],row["channel"]
        r,version = expected[key]
        if row["id"] in seen or not 0 <= row["source_start"] < row["source_end"] <= r["frames"]:
            raise ValueError(row["id"])
        seen.add(row["id"])
        if not 0 < b-a <= 20*RATE or row["sample_rate"]!=RATE:
            raise ValueError("Invalid duration")
        if row["status"]=="asr_candidate" and (not row["speaker_id"] or row["reasons"]):
            raise ValueError("Unresolved candidate")
        if row["status"]=="withheld":
            if row["file"] is not None:
                raise ValueError("Unexpected withheld file")
        else:
            if len(row["active_clusters"])>1:
                raise ValueError("Overlapping speaker export")
            path = OUT/row["file"]
            with sf.SoundFile(path) as audio:
                if (audio.samplerate,audio.channels,audio.subtype,audio.frames)!=(RATE,1,"PCM_16",b-a):
                    raise ValueError(path)
                samples = audio.read(dtype="int16")
                if len(samples)!=b-a or not samples.any():
                    raise ValueError(f"Empty audio in {path}")
        if row.get('joined_gap'):
            left,right=row['joined_gap']
            if not a<left<right<b or right-left>.6*RATE:
                raise ValueError('Invalid join')
            by_stream[key].extend([(a,left),(right,b)])
        else:
            by_stream[key].append((a,b))
    for (digest,ch),(r,version) in expected.items():
        cache = load(OUT/"cache"/f"{digest}-{ch}-{version}.json")[0]
        intervals = iter(by_stream[digest,ch])
        for a,b in cache["speech"]:
            while a < b:
                left,right = next(intervals)
                if a!=left or right>b:
                    raise ValueError("Speech coverage mismatch in "+r["source"])
                a = right
        if next(intervals,None) is not None:
            raise ValueError("Unexpected extra interval")
    print("Verified",len(rows),"intervals across",len(expected),"streams")
    return rows


if __name__=="__main__":
    rows = check()
    template = Path("listen.html").read_text(encoding="utf8")
    payload = json.dumps(rows, separators=(",",":")).replace("<",r"\u003c")
    (OUT/"listen.html").write_text(template.replace("/*MANIFEST*/[]",payload),encoding="utf8")
