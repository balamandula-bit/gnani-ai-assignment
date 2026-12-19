import unittest
from evidence import coverage,turn_evidence
from segment import join_pairs
from recheck import resolve,indic


class RecheckTests(unittest.TestCase):
    def setUp(self):
        self.r=dict(id='clip',decision='review',flags=['verify_channel','segmentation_review'],
                    status='review',reasons=['verify_channel'],language='hi',active_clusters=[0],
                    speaker_id='a',start=0,end=32000,
                    prediction=dict(text='spoken words',probability=.95,clip_sha256='abc',
                                    spans=[dict(logprob=-.3,no_speech=.15)]))
        self.e=dict(id='clip',clip_sha256='abc',other_speaker=False,turn_coverage=.98,edge_gap=.06,
                    speech_coverage=.96,opposite_speech=0,isolation_db=24,second_match=.68,best_other=.3)
        self.ref=dict(id='clip',clip_sha256='abc',text='spoken words',revision=indic.REV,language='hi')

    def test_preserves_prior_evidence(self):
        result=resolve(self.r,self.e,self.ref)
        self.assertEqual(result['decision'],'audit')
        self.assertEqual(result['prior_flags'],self.r['flags'])
        self.assertEqual(self.r['decision'],'review')

    def test_rejects_each_bad_signal(self):
        for key,value in dict(other_speaker=True,turn_coverage=.8,edge_gap=.25,speech_coverage=.4,
                              opposite_speech=.001,isolation_db=12,second_match=.3,best_other=.65).items():
            with self.subTest(key=key):
                self.assertEqual(resolve(self.r,dict(self.e,**{key:value}),self.ref)['decision'],'review')
        self.assertEqual(resolve(self.r,self.e,dict(self.ref,text='different'))['decision'],'review')
        for flag in ('overlap','simultaneous_channels','weak_word','context_conflict','short','timing_anomaly'):
            r=dict(self.r,flags=self.r['flags']+[flag])
            self.assertEqual(resolve(r,self.e,self.ref)['decision'],'review')

    def test_silence_conflict_requires_stronger_support(self):
        r=dict(self.r,flags=self.r['flags']+['check_speech'])
        self.assertEqual(resolve(r,dict(self.e,speech_coverage=.85),self.ref)['decision'],'review')
        self.r['prediction']['spans'][0]['no_speech']=.95
        self.assertEqual(resolve(r,self.e,self.ref)['decision'],'review')

    def test_stale_evidence(self):
        with self.assertRaises(ValueError):
            resolve(self.r,dict(self.e,clip_sha256='xyz'),self.ref)

    def test_turn_union(self):
        self.assertEqual(coverage(0,100,[(0,60),(20,80)]),.8)
        self.assertTrue(turn_evidence(self.r,[(0,32000,0),(30000,31000,1)])['other_speaker'])

    def test_join_respects_boundaries(self):
        data=dict(speech=[[1000,20000],[27000,46000]],frames=50000,turns=[[900,46200,0]])
        self.assertEqual(join_pairs(data)[1],{(1000,46000):[20000,27000]})
        self.assertFalse(join_pairs(data,dict(speech=[[21000,23500]]))[1])
        self.assertFalse(join_pairs(dict(data,turns=data['turns']+[[21500,22000,1]]))[1])
        self.assertFalse(join_pairs(dict(data,turns=[[1000,20000,0],[27000,46000,0]]))[1])
