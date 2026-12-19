import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from curate import audit, pilot


class TestPilot(unittest.TestCase):
    def test_mixed_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)/"raw"
            src.mkdir()
            out = Path(tmp)/"out"
            x = np.linspace(-0.5, 0.5, 48000)
            sf.write(src/"a.wav", np.column_stack((x, -x)), 48000)
            (src/"b.wav").write_bytes((src/"a.wav").read_bytes())
            (src/"bad.wav").write_bytes(b"broken")
            sf.write(src/"silent.wav", x*0, 48000)
            rows = audit(src, out)
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[1]["duplicate_of"], "a.wav")
            pilot(src, out, rows)
            files = list((out/"pilot").glob("*.wav"))
            self.assertEqual(len(files), 2)
            for file in files:
                info = sf.info(file)
                self.assertEqual((info.channels, info.frames, info.samplerate), (1,16000,16000))
