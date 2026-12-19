"""Build a private pilot archive locally. This script never transfers it."""
import json
from zipfile import ZipFile
from transcribe import ROOT, read, select

rows=select(read(ROOT/"segments.jsonl"),"pilot")
with ZipFile("outputs/asr/pilot-input.zip","w") as z:
    z.write("transcribe.py")
    z.writestr("outputs/speech/segments.jsonl","".join(json.dumps(r)+"\n" for r in rows))
    for row in rows:
        path=ROOT/row["file"]
        if path.resolve().parent!=(ROOT/"clips").resolve() or path.name!=row["id"]+".wav":
            raise ValueError(path)
        z.write(path)

# Keep a local reference for the optional Colab integrity check.
import hashlib
expected = {r["id"]:hashlib.sha256((ROOT/r["file"]).read_bytes()).hexdigest() for r in rows}
(ROOT.parent/"asr"/"expected-hashes.json").write_text(json.dumps(expected))
