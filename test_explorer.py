"""Coverage for the separate Indic labels and the all-clips dashboard."""
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from build_explorer import peaks,render,verification
from export_dataset import decide
from indic_primary import route


def clip(i,lang='hi',guess='hi',score=.97,speaker='A',channel=0,offset=0):
    return dict(id=i,sha256='source',channel=channel,start=offset*16000,speaker_id=speaker,
                language=lang,prediction=dict(probability=score,language=guess))


class RoutingTests(unittest.TestCase):
    def test_verification_threshold(self):
        self.assertEqual(verification('abcde','abcdf'),(.2,'model_verified'))
        self.assertEqual(verification('abcd','abce'),(.25,'disagreement'))
        self.assertEqual(verification('  ','!!!'),(None,'no_pair'))
        self.assertEqual(verification('नमस्ते',''),(None,'no_pair'))
    def test_screened_precedes_context(self):
        rows=[clip('a'),clip('b'),clip('c','ta'),clip('d','en')]
        result=route(rows,{'hi','ta'})
        self.assertEqual(result['c'],('ta','screened'))
        self.assertEqual(result['d'],(None,'unsupported'))

    def test_tentative_is_not_language_approval(self):
        q=clip('c','und',score=.44)
        self.assertEqual(route([clip('a'),clip('b'),q],{'hi'})['c'],('hi','speaker_context'))
        self.assertEqual(q['language'],'und')

    def test_anchors_must_be_local(self):
        q=clip('c','und',score=.43)
        anchors=[clip('a',channel=1),clip('b',offset=91),dict(clip('d'),sha256='different')]
        self.assertEqual(route(anchors+[q],{'hi'})['c'],(None,'unresolved'))

    def test_conflict_does_not_force_a_vocabulary(self):
        q=clip('c','und',guess='ta')
        self.assertEqual(route([clip('a'),clip('b'),q],{'hi','ta'})['c'],(None,'conflict'))

    def test_no_cascade(self):
        guessed=[clip(i,'und') for i in range(10)]
        q=clip('q','und',score=.1)
        self.assertEqual(route(guessed+[q],{'hi'})['q'],(None,'unresolved'))

    def test_corrupt_primary(self):
        r=dict(flags=[],decision='audit',language='hi',speaker_id='a',status='asr_candidate',
               prediction=dict(probability=.95,text='एक दो तीन',spans=[dict(logprob=-.2)]))
        self.assertEqual(decide(r,dict(text='एक दो तीन�'),'large-v3')[0],'review')

    def test_waveform_measured_from_pcm(self):
        f=io.BytesIO()
        x=np.zeros(16000);x[8000]=-1
        sf.write(f,x,16000,format='WAV',subtype='PCM_16')
        envelope=peaks(f.getvalue(),dict(start=0,end=16000,duration=1,id='test'))
        self.assertEqual(len(envelope),120)
        self.assertEqual(envelope[60],100)
        self.assertEqual(sum(envelope),100)

    def test_script_escaping(self):
        with tempfile.TemporaryDirectory() as t:
            out=Path(t)
            (out/'summary.json').write_text('{"playable":1,"with_text":1,"with_whisper_text":1,"training":1,"withheld":0,"training_warnings":0}')
            (out/'display.jsonl').write_text('{"text":"</script><script>alert(1)</script>"}')
            render(out)
            self.assertNotIn('</script><script>alert', (out/'dashboard.html').read_text(encoding='utf8'))
