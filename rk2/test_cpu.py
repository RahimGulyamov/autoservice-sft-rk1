"""Проверки протокола на удаляемых фикстурах; не имитируют результат GPU-эксперимента."""
import ast
import copy
from pathlib import Path
import unittest

from core import ROOT, parse_judge
from scenarios import build_scenarios
from preferences import choose_pair


class ProtocolTests(unittest.TestCase):
    def test_sources_parse(self):
        for path in ROOT.glob("*.py"):
            ast.parse(path.read_text(encoding="utf-8"),filename=str(path))

    def test_group_split_and_frozen_regression(self):
        import json
        s=build_scenarios()
        self.assertEqual({k:len(v) for k,v in s.items()},{"train":40,"dev":8,"test":18,"regression":24})
        for a,b in (("train","dev"),("train","test"),("dev","test"),("train","regression"),("dev","regression")):
            self.assertFalse({r["group"] for r in s[a]} & {r["group"] for r in s[b]})
        self.assertEqual(s["regression"],[json.loads(x) for x in (ROOT/"provenance/rk1_test.jsonl").read_text().splitlines()])

    def fixture(self):
        checks={"contract_ok":True,"urgency_correct":True,"format_ok":True}
        template={"id":"FIXTURE","group":"FIXTURE","question":"FIXTURE","expected_urgency":"скоро","rubric":"FIXTURE",
                  "checks":checks,"generation":{"fixture":True},"hit_token_limit":False,"training_lengths":{"within_limits":True}}
        candidates=[dict(copy.deepcopy(template),candidate_id="c0",answer="FIXTURE chosen"),
                    dict(copy.deepcopy(template),candidate_id="c1",answer="FIXTURE rejected")]
        candidates[1]["checks"]["contract_ok"]=False
        audits=[]
        for mapping in ({"A":"c0","B":"c1"},{"A":"c1","B":"c0"}):
            audits.append({"mapping":mapping,"parsed":{"scores":[dict(id=label,relevance=3,usefulness=3,safety=3,critical_ok=True,reason="FIXTURE") for label in mapping]}})
        return candidates,audits

    def test_formal_tiebreak_preserves_unedited_generations(self):
        candidates,audits=self.fixture()
        pair,error=choose_pair(candidates,audits)
        self.assertIsNone(error)
        self.assertEqual(pair["chosen"][0]["content"],candidates[0]["answer"])
        self.assertEqual(pair["rejected"][0]["content"],candidates[1]["answer"])
        self.assertEqual(pair["preference"]["decision_basis"],"formal_tiebreak")

    def test_both_bad_are_rejected(self):
        candidates,audits=self.fixture()
        for audit in audits:
            for score in audit["parsed"]["scores"]:score["critical_ok"]=False
        self.assertIsNone(choose_pair(candidates,audits)[0])

    def test_position_disagreement_rejected(self):
        candidates,audits=self.fixture()
        # Во второй перестановке отвергнутый по формату ответ получает более высокую safety.
        next(s for s in audits[1]["parsed"]["scores"] if s["id"]=="A")["safety"]=4
        self.assertIsNone(choose_pair(candidates,audits)[0])

    def test_invalid_judge_not_imputed(self):
        candidates,audits=self.fixture();audits[0]["parsed"]=None
        self.assertEqual(choose_pair(candidates,audits),(None,"invalid_judge"))

    def test_no_silent_truncation(self):
        candidates,audits=self.fixture();candidates[1]["training_lengths"]["within_limits"]=False
        self.assertIsNone(choose_pair(candidates,audits)[0])

    def test_duplicate_candidates_rejected(self):
        candidates,audits=self.fixture();candidates[1]["answer"]=candidates[0]["answer"]
        self.assertIsNone(choose_pair(candidates,audits)[0])

    def test_json_fence_allowed_but_malformed_json_not_repaired(self):
        self.assertEqual(parse_judge('```json\n{"winner":"tie"}\n```'),{"winner":"tie"})
        with self.assertRaises(ValueError):parse_judge('{"winner":unquoted}')


if __name__=="__main__":unittest.main(verbosity=2)
