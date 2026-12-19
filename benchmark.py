from transcribe import *
from faster_whisper import WhisperModel
rows=select(read(ROOT/'segments.jsonl'),'pilot')[::12]
start=time.monotonic()
model=WhisperModel('models/tiny',device='cpu',compute_type='int8',cpu_threads=4,local_files_only=True)
loaded=time.monotonic()
for r in rows:
    x,_=sf.read(ROOT/r['file'],dtype='float32')
    decode(model,x)
stats=dict(model='tiny',clips=len(rows),audio=sum(r['duration'] for r in rows),load=loaded-start,decode=time.monotonic()-loaded)
print(stats)
save(Path('outputs/asr/benchmark.json'),[stats])
