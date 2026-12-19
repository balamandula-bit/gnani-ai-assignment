import unittest
from recover957 import language,confident,nearby
class TestRecovery(unittest.TestCase):
    def test_language(self):
        v=dict(top=[('kn',.80),('te',.19)],original_hint='kn',channel_hint='kn')
        self.assertEqual(language(v,[],{}),'direct')
        self.assertEqual(language(dict(v,original_hint='te'),[],{}),'language_conflict')
        self.assertEqual(language(dict(v,channel_hint='te'),[],{}),'channel_conflict')
        maybe=dict(v,top=[('kn',.65),('te',.35)])
        self.assertEqual(language(maybe,[],{}),'uncertain')
        self.assertEqual(language(maybe,['x','y'],dict(x=v,y=v)),'context_candidate')

    def test_nearby(self):
        ref=dict(source_sha256='abc',speaker_id='s',duration=3,channel=1,hint='kn',
                 source_start=10,source_end=13,source_rate=1)
        rows={'a':dict(ref,id='a'),'b':dict(ref,id='b',source_start=13,source_end=16),
              'c':dict(ref,id='c',channel=2,source_start=13,source_end=16),
              'd':dict(ref,id='d',source_start=100,source_end=103)}
        preds={k:dict(top=[('kn',.9),('te',.08)],channel_hint=None) for k in rows}
        self.assertEqual(dict(nearby(rows,preds))['a'],['b'])
