import unittest
import json
from evidence_grader import *
from audit import build_report

class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=build_report()
        cls.by={(r['case_id'],r['tier']):r for r in cls.rows}
    def test_nine_scores_and_rankings(self):
        bands={'correct':(8,10),'partial':(3,8),'incorrect':(1,3)}
        expected={'cloudformation_python':[10,6.4,1.9],'ec2_json':[10,6.4,1],'s3_regex':[10,5.5,1]}
        self.assertEqual(len(self.rows),9)
        self.assertEqual(sum(len(r['evidence']['criteria']) for r in self.rows),54)
        for cid,scores in expected.items():
            actual=[self.by[cid,t]['evidence']['score'] for t in bands]
            self.assertEqual(actual,scores)
            self.assertGreater(actual[0],actual[1]); self.assertGreater(actual[1],actual[2])
            for s,(lo,hi) in zip(actual,bands.values()): self.assertTrue(lo<=s<=hi)
    def criterion(self,cid,tier,key):
        return next(c for c in self.by[cid,tier]['evidence']['criteria'] if c['id']==key)
    def test_python_empty_not_missing(self):
        p='cloudformation_python'
        self.assertEqual(self.criterion(p,'partial','python.empty')['observed']['empty']['returned'],[])
        self.assertIn('KeyError',self.criterion(p,'partial','python.missing')['observed']['missing']['error'])
        self.assertEqual(self.criterion(p,'partial','python.sorted')['observed']['unsorted']['returned'],['Zeta','Alpha','Middle'])
        self.assertEqual(self.criterion(p,'partial','python.ignore_outputs')['status'],'pass')
    def test_python_alternate_and_constant(self):
        self.assertEqual(grade('cloudformation_python',"def logical_ids(template):\n return sorted(template.get('Resources', {}).keys())")['score'],10)
        self.assertLess(grade('cloudformation_python','def logical_ids(template):\n return []')['score'],10)
    def test_python_unsupported_is_not_executed(self):
        for source in ["import os\ndef logical_ids(template): return []", "def logical_ids(template): return __import__('os').system('echo BAD')", "@print\ndef logical_ids(template): return []", "def logical_ids(template=print('BAD')): return []", "def logical_ids(template): return template.clear()", "def logical_ids(template): return template.__class__", "def logical_ids(template): return [x for x in template]",'x'*5000]:
            with self.subTest(source=source[:60]): self.assertEqual(grade('cloudformation_python',source)['status'],'ungraded')
    def test_json_reverse_order(self):
        self.assertEqual(grade('ec2_json','{"Tags":[{"Value":"data","Key":"Team"},{"Value":"test","Key":"Environment"}]}')['score'],10)
    def test_json_invalid_and_duplicates(self):
        for s in ['not JSON','{"Tags":[],"Tags":[]}','{"Tags":[{"Key":"Environment","Key":"Team","Value":"data"}]}','{"Tags":NaN}']:
            self.assertEqual(grade('ec2_json',s)['score'],1)
    def test_json_wrong_shape(self):
        for s in ['{"Tags":[]}','{"Tags":[1,2]}','{"Tags":[{"Key":"Team","Value":3}]}','{"Tags":[{"Key":"Team","Value":"data","extra":1}]}']:
            g=grade('ec2_json',s);self.assertEqual(next(c for c in g['criteria'] if c['id']=='json.shape')['status'],'fail')
    def test_regex_months_and_groups(self):
        c=self.criterion('s3_regex','partial','regex.month_range')
        self.assertEqual(len(c['observed']['negative_cases']),88)
        self.assertTrue(all(x['matched'] for x in c['observed']['negative_cases']))
        for key in ('regex.year_capture','regex.month_capture'):
            self.assertEqual(self.criterion('s3_regex','partial',key)['observed']['examples'][0]['groups'],[])
    def test_regex_controls(self):
        for pattern,key in [(r'reports/([0-9]{4})/([0-9]{2})\.csv','regex.month_range'),(r'reports/([0-9]{4})/(0[1-9]|1[0-2]).csv','regex.literal_dot'),(r'reports/(\d{4})/(0[1-9]|1[0-2])\.csv','regex.ascii'),(r'(?i)reports/([0-9]{4})/(0[1-9]|1[0-2])\.csv','regex.format'),(r'reports/([0-9]{4})/(?:0[1-9]|1[0-2])\.csv','regex.month_capture'),(r'reports/(2026)/(0[1-9]|1[0-2])\.csv','regex.valid_keys')]:
            g=grade('s3_regex',pattern);self.assertEqual(next(c for c in g['criteria'] if c['id']==key)['status'],'fail')
    def test_regex_unknown_abstains(self):
        self.assertEqual(grade('s3_regex','(a+)+$')['status'],'ungraded')
    def test_no_vacuous_regex_pass(self):
        self.assertEqual(self.by['s3_regex','incorrect']['evidence']['score'],1)
    def test_registry_and_adapter(self):
        c=load_cases()[0]; g=grade_task(c['task'],c['partial'],c['solution_criteria']); r=legacy_result(c['task'],g)
        self.assertEqual(r['score'],6.4);self.assertEqual(len(r['weaknesses']),2)
        self.assertFalse(any('python.empty' in w for w in r['weaknesses']))
        unknown=grade_task(c['task'],c['partial'],c['solution_criteria']+' changed')
        self.assertEqual(unknown['status'],'ungraded')
        with self.assertRaises(Unsupported): legacy_result(c['task'],unknown)
    def test_audit_covers_every_recorded_comment(self):
        old=json.loads((FIXTURES/'evaluator_results.json').read_text())
        self.assertEqual(sum(len(r['claims']) for r in self.rows),sum(len(r['strengths'])+len(r['weaknesses']) for tier in old.values() for r in tier))
        self.assertEqual(sum(c['status']=='contradicted' for r in self.rows for c in r['claims']),1)
        self.assertEqual(sum(c['status']=='self_corrected' for r in self.rows for c in r['claims']),1)
    def test_determinism(self):
        self.assertEqual(self.rows,build_report())

if __name__=='__main__': unittest.main()
