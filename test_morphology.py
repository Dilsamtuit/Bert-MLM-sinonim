from unittest import TestCase
from morphology import Dictionary,restore
from gloss8 import GlossEngine
from gloss_policy import GlossPolicy

class MorphologyTests(TestCase):
    def test_chain(self):
        d=Dictionary(['kitob','kitob uyi','uy'])
        t=list(d.scan('kitoblarimizdan'))[0]
        self.assertEqual(t.lemma,'kitob')
        self.assertEqual(t.affixes,(('lar','imiz','dan'),))
        self.assertEqual(restore('kitob',t.affixes[0]),t.surface)
        self.assertFalse(d.lookup(['kitobdanlar']))
    def test_exact_and_punctuation(self):
        d=Dictionary(['uy','uylar','katta uy'])
        self.assertEqual(d.lookup(['uylar'])[2],'exact')
        self.assertEqual(len(list(d.scan('katta uyda'))),1)
        self.assertEqual(len(list(d.scan('katta, uyda'))),2)
    def test_case(self):
        e=GlossEngine.__new__(GlossEngine)
        e.policy=GlossPolicy(None)
        e.syn={};e.light=True;e.dictionary=Dictionary(['kitob']);e.idx={'kitob':0};e.model=None
        r=e.translate('KITOBLARIMIZDAN, QWERTY!')
        self.assertEqual(r['gloss_text'],'KITOB qwerty')
        self.assertEqual(r['tokens'][1]['letters'],list('qwerty'))
        self.assertEqual(r['aligned_text'],'KITOB, qwerty!')
