import unittest
from lid_check import flags, context_map

class LanguageTest(unittest.TestCase):
    def setUp(self):
        self.r=dict(id='t',language='te',hint='te',text='ఇది ఒక చిన్న వాక్యం',source_sha256='s',channel=0,
                    duration=3,language_score=.97)
    def test_conflict(self):
        self.assertIn('independent_language_conflict',flags(self.r,[('kn',.98),('te',.01)],None))
    def test_script(self):
        self.assertIn('check_script_or_mixed_speech',flags(dict(self.r,text='ಕನ್ನಡ ಭಾಷೆ'),[('te',.99),('kn',.01)],None))
    def test_context(self):
        others=[dict(self.r,id=str(i),language='kn') for i in range(5)]
        self.assertEqual(context_map(others+[self.r])['t'],'kn')
        self.assertNotIn('t',context_map(others+[dict(self.r,channel=1)]))
        self.assertIn('channel_language_outlier',flags(self.r,[('te',.99),('kn',.005)],'kn'))
    def test_repetition(self):
        self.assertIn('repeated_indic_text',flags(dict(self.r,text='ఇది ఇది ఇది ఇది'),[('te',.99),('kn',.005)],'te'))
    def test_low_score(self):
        self.assertIn('independent_language_uncertain',flags(self.r,[('te',.59),('kn',.34)],'te'))
    def test_pass(self):
        self.assertEqual(flags(self.r,[('te',.96),('kn',.02)],'te'),[])
