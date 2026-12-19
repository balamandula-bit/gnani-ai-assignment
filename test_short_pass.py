import unittest
from short_pass import options,aligned,passes


class ShortPassTests(unittest.TestCase):
    def setUp(self):
        self.a=dict(id='r_c0_100_19300',file='a.wav',speaker_id='s',active_clusters=[1],
                    start=100,end=19300,duration=1.2,reasons=['short'],source_end=19300)
        self.b=dict(self.a,id='r_c0_23300_42500',start=23300,end=42500,source_end=42500)
        self.track=dict(turns=[[0,43000,1]])
        self.pair=[self.a,self.b]

    def test_safe_join(self):
        r,=options(self.pair,self.track,None,set())
        self.assertEqual(r['gaps'],[[19300,23300]])
        self.assertEqual(r['parents'],[self.a['id'],self.b['id']])
        self.assertEqual(r['short_count'],2)
        self.assertEqual(r['source_end'],42500)

    def test_guards(self):
        self.assertFalse(list(options(self.pair,self.track,None,{self.a['id']})))
        self.assertFalse(list(options(self.pair,self.track,dict(speech=[[19800,21800]]),set())))
        for overrides in [dict(speaker_id='different'),dict(reasons=['short','forced_cut']),
                          dict(start=32000),dict(file=None)]:
            self.assertFalse(list(options([self.a,dict(self.b,**overrides)],self.track,None,set())))
        self.track['turns'].append([19999,20500,3])
        self.assertFalse(list(options(self.pair,self.track,None,set())))

    def test_parent_alignment(self):
        r,=options(self.pair,self.track,None,set())
        old={x['id']:x for x in self.pair}
        p=dict(words=[dict(start=.1,end=1.02,text='a')])
        self.assertFalse(aligned(r,p,old))
        self.assertFalse(aligned(r,dict(words=[dict(start=.1,end=2.5,text='one')]),old))
        p['words'].append(dict(start=1.6,end=2.4,text='b'))
        self.assertTrue(aligned(r,p,old))

    def test_missing_stereo_evidence(self):
        e=dict(other_speaker=False,turn_coverage=1.,edge_gap=0.,speech_coverage=.95,second_match=.8,best_other=.3)
        self.assertFalse(passes(e,['verify_channel']))
        self.assertTrue(passes(e,[]))
