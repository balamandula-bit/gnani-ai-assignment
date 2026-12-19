from pathlib import Path
import io
import tempfile
import unittest
import zipfile

import numpy as np
import soundfile as sf
from export_dataset import decide
from pipeline import stage


class TestExport(unittest.TestCase):
    def setUp(self):
        self.r=dict(flags=[],decision='audit',language='hi',speaker_id='s0',status='asr_candidate',
                    prediction=dict(probability=.94,text='नमस्ते दुनिया',spans=[dict(logprob=-.3)]))
        self.other=dict(text='नमस्ते दुनिया')

    def test_agreement(self):
        self.assertEqual(decide(self.r,self.other,'large-v3')[0],'silver')
        self.assertEqual(decide(self.r,self.other,'tiny')[0],'review')

    def test_missing_validator(self):
        self.assertEqual(decide(self.r,None,'large-v3')[0],'review')

    def test_conflict(self):
        self.assertEqual(decide(self.r,dict(text='other'),'large-v3')[0],'review')

    def test_upstream_veto(self):
        self.r['decision']='retranscribe'
        self.assertEqual(decide(self.r,self.other,'large-v3')[0],'retranscribe')

    def test_archive_names_never_become_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            buf=io.BytesIO()
            sf.write(buf,np.zeros((8000,2)),8000,format='FLAC')
            src=root/'test.zip'
            with zipfile.ZipFile(src,'w') as z:
                z.writestr('../outside.flac',buf.getvalue())
                z.writestr('broken.wav',b'broken')
                z.writestr('file.txt',b'ignore')
            data=stage(src,root)
            self.assertEqual(sf.info(root/'raw'/data[0]['source']).channels,2)
            self.assertIn('error',data[1])
            self.assertIn('skipped',data[2])
