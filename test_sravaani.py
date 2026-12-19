import unittest
from sravaani_pilot import outcome,QUOTA

class PilotTest(unittest.TestCase):
    def test_exact_cutoff(self):
        self.assertEqual(outcome('abcde','xycze','abcdx')[0],'Indic')
        self.assertEqual(outcome('abcde','xycze','xycze')[0],'Whisper')
        self.assertEqual(outcome('abcde','xycze','abcxx')[0],'neither')

    def test_no_tie_break(self):
        self.assertEqual(outcome('abcde','xycde','xbcde')[0],'both')

    def test_missing(self):
        self.assertEqual(outcome('नमस्ते','हिन्दी','...'),('missing',None,None))

    def test_unicode(self):
        self.assertEqual(outcome('नमस्ते।','हिन्दी','नमस्ते')[1],0)

    def test_balance(self):
        self.assertEqual(list(map(sum,zip(*QUOTA.values()))),[15,15])
