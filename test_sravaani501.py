import unittest
from unittest.mock import patch
import sravaani501 as s

class AdditionalTests(unittest.TestCase):
    def test_cutoff(self):
        self.assertEqual(s.compare('abcd','abcd!'),(0,True))
        self.assertEqual(s.compare('abcd','abce'),(.25,True))
        self.assertFalse(s.compare('abc','abx')[1])
        self.assertEqual(s.compare('...',''),(None,False))

    def test_wrong_script(self):
        self.assertFalse(s.script_ok('ગુજરાતી','hi'))
        self.assertTrue(s.script_ok('ಕನ್ನಡ','kn'))
        self.assertFalse(s.script_ok('123','kn'))

    @patch.object(s.audit,'sound_check',return_value=True)
    @patch.object(s.audit,'rescreen',return_value=({'decision':'audit','flags':[]},False))
    def test_audio_gate(self,*args):
        r=dict(text='भारत',language='hi',clip_sha256='abc')
        e=dict(clip_sha256='abc',other_speaker=False,turn_coverage=.99,edge_gap=0,speech_coverage=.99)
        self.assertFalse(s.quality(r,{},e,0,r['text'],None))
        self.assertIn('acoustic_support',s.quality(r,{},dict(e,other_speaker=True),0,r['text'],None))
        self.assertIn('tdt_script',s.quality(r,{},e,0,'ಕನ್ನಡ',None))
