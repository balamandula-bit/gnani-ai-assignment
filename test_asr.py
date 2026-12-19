import unittest

from transcribe import select
from validate import context, distance, normalize, repeated, screen


class TestScreen(unittest.TestCase):
    def setUp(self):
        self.r=dict(id="1",source="a",channel=0,speaker_id="s",start=0,duration=4.,
                    reasons=[],status="asr_candidate",file="clips/1.wav")
        self.p=dict(language="hi",probability=.96,top_languages=[["hi",.96],["en",.03]],
                    text="नमस्ते दुनिया",clip_sha256="hash",run="one",
                    words=[dict(start=0,end=4,probability=.9)],
                    spans=[dict(compression=1,logprob=-.2,no_speech=.01)])

    def test_never_auto_approve(self):
        out=screen(self.r,self.p)
        self.assertEqual(out["decision"],"audit")
        self.assertFalse(out["approved"])

    def test_uncertain_and_short(self):
        for r,p in [(dict(self.r,duration=1),self.p),(self.r,dict(self.p,probability=.32))]:
            self.assertEqual(screen(r,p)["language"],"und")

    def test_context_boundaries(self):
        near=dict(self.r,id="2")
        self.assertEqual(context(self.r,[(near,self.p)]),["hi"])
        for key,val in [("source","b"),("speaker_id","x"),("channel",1),("start",500000)]:
            self.assertFalse(context(self.r,[(dict(near,**{key:val}),self.p)]))
        self.assertEqual(screen(self.r,self.p,["en"])["language"],"und")

    def test_failed_decoding(self):
        out=screen(self.r,dict(self.p,text="",words=[],spans=[]))
        self.assertEqual(out["decision"],"retranscribe")
        self.assertEqual(out["language"],"und")

    def test_disagreement(self):
        other=dict(self.p,run="two",language="en",text="hello there")
        flags=screen(self.r,self.p,second=other)["flags"]
        self.assertIn("language_disagreement",flags)
        self.assertIn("text_disagreement",flags)
        for bad in [self.p,dict(other,clip_sha256="different")]:
            with self.assertRaises(ValueError):
                screen(self.r,self.p,second=bad)

    def test_timing(self):
        out=screen(self.r,dict(self.p,words=[dict(start=1,end=1,probability=.05)]))
        self.assertTrue({"uncovered_edge","timing_anomaly","weak_word"}.issubset(out["flags"]))

    def test_normalization(self):
        self.assertEqual(normalize("नमस्ते!"),"नमस्ते")
        self.assertTrue(repeated("hello friend "*3))
        self.assertEqual(distance("हाँ!","हाँ"),0)
        self.assertAlmostEqual(distance("cat","bat"),1/3)

    def test_withheld(self):
        rows=[self.r,dict(self.r,id="2",status="withheld")]
        for scope in ["all","candidates","pilot"]:
            self.assertEqual(select(rows,scope),[self.r])
