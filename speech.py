"""Local inference. Run from project root after curate.py."""
import argparse
import json
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import sherpa_onnx as s
import soundfile as sf
import soxr

from curate import save

RATE = 16000
OUT = Path("outputs/speech")
RAW = Path("data/raw")
SEG = "models/sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx"
EMB = "models/speaker.onnx"
VAD = "models/silero_vad.onnx"


def waveform(r, ch):
    x, rate = sf.read(RAW/r["source"], dtype="float32", always_2d=True)
    return soxr.resample(np.ascontiguousarray(x[:, ch]), rate, RATE)


def speech(x):
    cfg = s.VadModelConfig()
    v = cfg.silero_vad
    v.model = VAD
    v.min_silence_duration = .38
    v.min_speech_duration = .12
    v.max_speech_duration = 30
    vad = s.VoiceActivityDetector(cfg, buffer_size_in_seconds=90)
    spans = []
    for i in range(0, len(x), 512):
        block = x[i:i+512]
        if i+512 >= len(x):
            block = np.pad(block, (0, 512-len(block)%512))
        vad.accept_waveform(block)
        if i+512 >= len(x):
            vad.flush()
        while not vad.empty():
            item = vad.front
            end = min(len(x), item.start+len(item.samples))
            if end > item.start:
                spans.append([item.start, end])
            vad.pop()
    return spans


@lru_cache
def diarizer():
    model = s.OfflineSpeakerSegmentationPyannoteModelConfig(model=SEG, window_shift_ratio=.4)
    cfg = s.OfflineSpeakerDiarizationConfig(
        segmentation=s.OfflineSpeakerSegmentationModelConfig(pyannote=model),
        embedding=s.SpeakerEmbeddingExtractorConfig(model=EMB),
        clustering=s.FastClusteringConfig(threshold=.53),
        min_duration_on=.18, min_duration_off=.25)
    return s.OfflineSpeakerDiarization(cfg)


def infer(job):
    r, ch, version = job
    target = OUT/"cache"/(r["sha256"]+f"-{ch}-{version}.json")
    if target.exists():
        return
    start = time.perf_counter()
    path = RAW/r["source"]
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != r["sha256"]:
            raise ValueError("Inventory stale: "+str(path))
    x = waveform(r, ch)
    spans = speech(x)
    turns = []
    if spans and len(x) >= 2*RATE:
        result = diarizer().process(x)
        turns = [[round(t.start*RATE), min(len(x), round(t.end*RATE)), t.speaker]
                 for t in result.sort_by_start_time()]
    save(target, [dict(source=r["source"], sha256=r["sha256"], channel=ch,
                       frames=len(x), speech=spans, turns=turns, version=version)])
    print(path.name, ch, len(spans), len(turns), round(time.perf_counter()-start,2), flush=True)


def jobs():
    digest = hashlib.sha256(Path(__file__).read_bytes()+s.__version__.encode())
    for name in (SEG, EMB, VAD):
        digest.update(Path(name).read_bytes())
    version = digest.hexdigest()[:12]
    rows = [json.loads(line) for line in Path("outputs/inventory.jsonl").read_text().splitlines()]
    return [(r,ch,version) for r in sorted(rows,key=lambda r:r.get("seconds",0))
            if "error" not in r and "duplicate_of" not in r
            for ch in range(1 if r["identical_stereo"] else r["channels"])]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(infer,jobs()[:args.limit]))
