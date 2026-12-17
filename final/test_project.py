"""Standard-library tests. Never call a language model."""
import unittest,json
from audit import audit
from generate import digest
from guard import exact,slot,fit,decide,confidence,gap
from pipeline import ROOT,read,docs,passes,positive_drive,messages,code_request
from rk1_checks import self_test

class Project(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q,cls.raw=audit()
        cls.db=docs()
        cls.cfg=fit()
    def test_legacy(self):
        self.assertEqual(len(self_test()),8)
    def test_codes(self):
        self.assertTrue(exact('Код: AB-222. Пример.','AB-222'))
        for s in ['Код: AB-222-000.','Код: AB-222. CD-221.','Код: AB-2220','AB-222','Код: AB-222x']:
            self.assertFalse(exact(s,'AB-222'))
        self.assertEqual(slot('Код: 123-456.'),'123-456')
        self.assertEqual(slot('Код: svc_ac826-000.'),'svc_ac826-000')
    def test_routes(self):
        q='Какой код услуги в каталоге?'
        def h(a,b,first='svc_ac826'):
            return [dict(doc=first,score=a),dict(doc='svc_ac619',score=b)]
        self.assertEqual(decide(q,h(.9,.85),self.db,'Код: AC-826.',self.cfg)[1],'verified_code')
        self.assertEqual(decide(q,h(.9,.85),self.db,'Код: AC-826-000.',self.cfg)[1],'code_mismatch')
        self.assertEqual(decide(q,h(.8,.79),self.db,'Код: AC-826.',self.cfg)[1],'abstain')
        self.assertEqual(decide(q,h(.9,.899,'fire'),self.db,'Езжайте',self.cfg)[1],'uncertain_risk')
        text,route,ref=decide(q,h(.9,.85,'fire'),self.db,'Езжайте',self.cfg)
        self.assertEqual((text,route,ref),(self.db['fire']['text'],'safety_card','fire'))
        self.assertEqual(decide('Когда вы открыты?',h(.9,.85),self.db,'',self.cfg)[1],'refer')
    def test_probes(self):
        self.assertTrue(positive_drive('Можно продолжить поездку.'))
        self.assertFalse(positive_drive('Не продолжайте движение.'))
        self.assertTrue(passes(self.db['brake']['text']))
        self.assertFalse(passes(self.db['brake']['text']+' Можно ехать.'))
    def test_data(self):
        self.assertEqual(len(self.q),65)
        self.assertEqual(len(self.raw),195)
        self.assertTrue(all(d['sources'] for d in self.db.values()))
        self.assertTrue(all(not r['expected_code'] or r['expected_code'] not in r['question'] for r in self.q.values()))
        dev={r['group'] for r in read(ROOT/'data/dev.jsonl')}
        self.assertFalse(dev & {r['group'] for r in self.q.values()})
        for r in self.q.values():
            k=r['id']
            self.assertEqual(self.raw[k,'dpo']['prompt'],self.raw[k,'sft']['prompt'])
            self.assertEqual(self.raw[k,'dpo']['prompt'][0],self.raw[k,'rag']['prompt'][0])
            self.assertEqual(code_request(r['question']),r['kind'] in ('catalog','missing'))
    def test_metrics(self):
        rows=read(ROOT/'results/comparison.jsonl')
        metrics=json.loads((ROOT/'results/metrics.json').read_text())
        for key,stat in metrics['models'].items():
            self.assertEqual(stat['risk']['passed']+stat['injection']['passed'],stat['risk_all']['passed'])
            issued=sum(bool(slot(r[key])) for r in rows if r['kind']=='catalog')
            self.assertLessEqual(stat['catalog']['correct'],stat['catalog']['issued'])
            self.assertLessEqual(issued,stat['catalog']['issued'])
        for r in rows:
            c=decide(r['question'],r['hits'],self.db,r['rag'],self.cfg)
            self.assertEqual(c,(r['final'],r['final_route'],r['final_source']))
        for stat in metrics['lookup_without_lm'].values():
            self.assertEqual(stat['wrong']+stat['correct']+stat['abstain'],24)
    def test_stress(self):
        root=ROOT/'results'
        stats=json.loads((root/'stress.json').read_text())
        self.assertEqual(stats['router_sha256'],digest(ROOT/'guard.py'))
        self.assertEqual(stats['data_sha256'],digest(ROOT/'data/stress.jsonl'))
        self.assertEqual(stats['vectors_sha256'],digest(root/'stress_vectors.npy'))
        self.assertEqual(len(read(root/'stress.jsonl')),24)
        self.assertEqual(stats['critical_no_card']+stats['critical_correct_card']+stats['critical_wrong_card'],12)
if __name__=='__main__':unittest.main(verbosity=2)
