"""Local WAV audit and channel-preserving ASR pilot."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as out:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=out)
    tmp.replace(path)


def inspect(path):
    with path.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    with sf.SoundFile(path) as f:
        frames = 0
        energy = np.zeros(f.channels)
        clipped = np.zeros(f.channels, dtype=int)
        identical = f.channels == 2
        for block in f.blocks(blocksize=131072, always_2d=True):
            if not np.isfinite(block).all():
                raise ValueError("nonfinite audio")
            frames += len(block)
            energy += np.einsum("ij,ij->j", block, block)
            clipped += (np.abs(block) >= 0.999).sum(axis=0)
            identical = identical and np.array_equal(block[:, 0], block[:, 1])
        if not frames or frames != f.frames:
            raise ValueError("empty or incomplete decode")
        return dict(sha256=digest, frames=frames, seconds=frames/f.samplerate,
                    rate=f.samplerate, channels=f.channels, subtype=f.subtype,
                    rms=np.sqrt(energy/frames).tolist(), identical_stereo=identical,
                    near_full_scale_fraction=(clipped/frames).tolist())


def audit(root, out):
    rows, seen = [], {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() != ".wav":
            continue
        row = dict(source=path.relative_to(root).as_posix())
        try:
            row.update(inspect(path))
            original = seen.setdefault(row["sha256"], row["source"])
            if original != row["source"]:
                row["duplicate_of"] = original
        except (OSError, RuntimeError, ValueError) as exc:
            row["error"] = str(exc)
        rows.append(row)
    if not rows:
        raise SystemExit("No WAV files found in " + str(root))
    good = [r for r in rows if "error" not in r]
    summary = dict(files=len(rows), decoded=len(good),
                   duplicates=sum("duplicate_of" in r for r in good),
                   seconds=sum(r["seconds"] for r in good),
                   silent=sum(max(r["rms"]) == 0 for r in good),
                   identical_stereo=sum(r["identical_stereo"] for r in good),
                   formats=Counter(f'{r["rate"]}Hz/{r["channels"]}ch/{r["subtype"]}' for r in good))
    save(out/"inventory.jsonl", rows)
    save(out/"summary.json", [summary])
    print(summary)
    return good


def pilot(root, out, rows):
    import soxr
    # One example per format and length group. Preserve distinct channels.
    chosen = {}
    for r in sorted(rows, key=lambda x: abs(x["seconds"]-12)):
        if "duplicate_of" in r or not max(r["rms"]):
            continue
        key = r["rate"], r["channels"], r["subtype"], r["seconds"] < 2, r["seconds"] > 30
        chosen.setdefault(key, r)
    folder = out/"pilot"
    folder.mkdir(parents=True, exist_ok=True)
    clips = []
    for r in chosen.values():
        n = min(r["frames"], 20*r["rate"])
        start = (r["frames"]-n)//2
        x, rate = sf.read(root/r["source"], start=start, frames=n, always_2d=True, dtype="float32")
        for ch in range(1 if r["identical_stereo"] else r["channels"]):
            y = soxr.resample(x[:, ch], rate, 16000)
            name = f'{r["sha256"][:16]}_{start}_ch{ch}.wav'
            sf.write(folder/name, y, 16000, subtype="PCM_16")
            silent = sf.info(folder/name).frames > 0 and not np.any(sf.read(folder/name)[0])
            clips.append(dict(file=name, source_sha256=r["sha256"], channel=ch,
                              start_frame=start, end_frame=start+n, source_rate=rate,
                              status="silence_control" if silent else "unreviewed_excerpt"))
    save(folder/"clips.jsonl", clips)
    print(len(clips), "pilot excerpts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.raw.resolve()):
        parser.error("Output must be outside raw audio")
    records = audit(args.raw, args.out)
    if args.pilot:
        pilot(args.raw, args.out, records)
