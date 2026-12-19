import unittest
import numpy as np
from indic import features,ctc
from evaluate import edits
from validate import screen
import test_asr


class Pipeline(unittest.TestCase):
    def setUp(self):
        case=test_asr.TestScreen()
        case.setUp()
        self.r,self.p=case.r,case.p

    def test_baseline_cannot_override(self):
        other=dict(self.p,run='different',text='unrelated',language='en')
        result=screen(self.r,self.p,second=other,baseline_only=True)
        self.assertEqual(result['language'],'hi')
        self.assertEqual(result['decision'],'audit')
        self.assertGreater(result['comparison_distance'],.2)

    def test_silence_score(self):
        self.p['spans'][0]['no_speech']=.95
        self.assertEqual(screen(self.r,self.p)['decision'],'review')
        self.p['spans'][0]['logprob']=-1.5
        self.assertEqual(screen(self.r,self.p)['decision'],'retranscribe')

    def test_ctc_blank(self):
        lang=dict(ids=list(range(257)),tokens=['▁a']*256+['|'])
        self.assertEqual(ctc(np.eye(257)[[1,1,256,1,256]],lang),'a a')

    def test_mel(self):
        x=np.random.default_rng(42).normal(size=16000).astype('float32')
        y=features(x,np.ones((257,80)))
        self.assertEqual(y.shape,(1,80,101))
        self.assertTrue(np.isfinite(y).all())

    def test_reference_distance(self):
        self.assertEqual(edits('a b c'.split(),'a c'.split()),1)
        self.assertEqual(edits('abc','acb'),2)
