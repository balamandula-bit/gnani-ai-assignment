import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from segment import MAX, RATE, candidates, partition, split_long, export
from speech import speech


class TestTurns(unittest.TestCase):
    def test_resampling_residual_is_withheld(self):
        source = dict(source="example.wav",sha256="a"*64,channels=1,rate=RATE,frames=RATE)
        data = dict(channel=0,frames=RATE,turns=[[0,RATE,0]],speech=[[0,RATE]])
        with patch("segment.waveform",return_value=np.full(RATE,1e-10)):
            row, = export(source,data,None,Path("."))
        self.assertEqual(row["status"],"withheld")
        self.assertIn("silence",row["reasons"])
        self.assertIsNone(row["file"])

    def test_overlap_isolated(self):
        turns = [(0, 18000, 0), (14000, 24000, 1)]
        self.assertEqual(list(partition(500, 22000, turns)),
                         [(500,14000,(0,)),(14000,18000,(0,1)),(18000,22000,(1,))])

    def test_gap_between_different_speakers_stays_unknown(self):
        self.assertEqual(list(partition(0, 5000, [(0,2000,2),(2200,5000,1)]))[1],
                         (2000,2200,()))

    def test_short_gap_same_speaker(self):
        self.assertEqual(list(partition(0, 5000, [(0,2000,2),(2200,5000,2)])),
                         [(0,5000,(2,))])

    def test_long_turn_cut_in_quiet_region(self):
        x = np.ones(44*RATE, dtype=np.float32)
        x[18*RATE:19*RATE] = 0
        parts = list(split_long(x,0,len(x)))
        self.assertTrue(18*RATE <= parts[0][1] < 19*RATE)
        self.assertTrue(all(0 < b-a <= MAX and forced for a,b,forced in parts))
        self.assertEqual(sum(b-a for a,b,_ in parts),len(x))

    def test_short_unassigned_preserved(self):
        x = np.zeros(8000)
        items = list(candidates(x,dict(speech=[[0,len(x)]],turns=[])))
        self.assertEqual(len(items),1)
        self.assertIn('short',items[0][-1])
        self.assertIn('unknown_speaker',items[0][-1])

    def test_non_speech(self):
        from speech import VAD
        if not Path(VAD).exists():
            self.skipTest("Run setup-models.ps1 for model integration test")
        self.assertEqual(speech(np.zeros(2*RATE+77,dtype=np.float32)),[])

    def test_invalid_intervals(self):
        with self.assertRaises(ValueError):
            list(candidates(np.zeros(10000),dict(speech=[[0,5000],[4500,7000]],turns=[])))
