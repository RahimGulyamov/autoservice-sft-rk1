"""Meaningful offline checks on temporary FIXTURE ONLY files; no actual outputs."""
import copy
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest

from audit_results import Audit, TOOL_ROOT, audit, project_modules


def write_json(root, relative, value):
    path = root / relative; path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def write_rows(root, relative, rows):
    path = root / relative; path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


class OfflineAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="rk2_offline_audit_fixture_")
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_missing_is_partial_not_claimed_success_or_malformed(self):
        before = list(self.root.rglob("*"))
        result = audit(self.root)
        self.assertEqual(result["status"], "partial")
        self.assertFalse(result["failures"])
        self.assertTrue(result["missing"])
        self.assertEqual(list(self.root.rglob("*")), before)

    def test_changed_source_is_not_imported(self):
        manifest = json.loads((TOOL_ROOT / "provenance/recovery_protocol.json").read_text())
        for relative in [*manifest["files"], "provenance/recovery_protocol.json"]:
            path = self.root / relative; path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(TOOL_ROOT / relative, path)
        marker = self.root / "MUST_NOT_EXIST"
        (self.root / "core.py").write_text(f"open({str(marker)!r}, 'w').write('unsafe')")
        result = audit(self.root)
        self.assertFalse(marker.exists())
        self.assertTrue(any(r["check"] == "frozen_protocol_sources" for r in result["failures"]))
        self.assertTrue(any(r["code"] == "functions_not_imported" for r in result["warnings"]))

    def test_existing_function_missing_dependency_stays_missing(self):
        check = Audit(self.root)
        def existing_read():
            (self.root / "outputs/missing.jsonl").read_text()
        check.check("existing_function", existing_read)
        self.assertFalse(check.failures)
        self.assertEqual(check.missing[0]["path"], "outputs/missing.jsonl")

    def test_blank_manual_form_is_only_warning(self):
        path = self.root / "outputs/manual_audit.csv"; path.parent.mkdir()
        path.write_text("id,reviewer,verdict,reason\nFIXTURE,,,\n")
        check = Audit(self.root); check.check("manual", check.manual)
        self.assertFalse(check.failures or check.missing)
        self.assertEqual(check.observations["manual_rows_completed"], 0)
        self.assertEqual(check.warnings[0]["code"], "manual_audit_blank")

    def test_zero_byte_runner_log_is_valid_for_hash_verification(self):
        relative = "outputs/runner_logs/16_pack.log"
        path = self.root / relative; path.parent.mkdir(parents=True)
        path.write_bytes(b"")
        expected = hashlib.sha256(b"").hexdigest()
        write_json(self.root, "outputs/artifact_hashes.json", {relative: expected})
        check = Audit(self.root)
        self.assertEqual(check.sha(relative), expected)
        check.check("hash_manifest_with_empty_log", check.hashes)
        self.assertFalse(check.failures or check.missing)
        self.assertEqual(check.observations["hashed_files_checked"], 1)
        # General hash acceptance must not relax checks for mandatory content.
        empty_data = "data/preferences_train.jsonl"
        (self.root / "data").mkdir()
        (self.root / empty_data).write_bytes(b"")
        check.check("empty_mandatory_preferences", lambda: check.rows(empty_data))
        self.assertTrue(any(r["check"] == "empty_mandatory_preferences" for r in check.failures))

    def test_saved_metrics_tampering_is_detected(self):
        with project_modules(TOOL_ROOT) as modules:
            report = modules["report"]
            expected, examples = [], []
            for suite in ("test", "regression", "dev"):
                sft = [{"id": "FIXTURE", "group": "FIXTURE", "question": "FIXTURE ONLY",
                        "expected_urgency": "скоро", "checks": {k: True for k in report.METRICS},
                        "hit_token_limit": False, "new_tokens": 100}]
                dpo = copy.deepcopy(sft); dpo[0]["checks"]["contract_ok"] = False
                for variant, rows in (("sft", sft), ("dpo", dpo)):
                    write_rows(self.root, f"outputs/eval_{variant}_{suite}.jsonl", rows)
                    for r in rows:
                        examples.append({"suite": suite, "variant": variant, "id": r["id"], "group": r["group"],
                            **{k: r["checks"][k] for k in report.METRICS},
                            "hit_token_limit": r["hit_token_limit"], "new_tokens": r["new_tokens"]})
                expected += report.metrics_for_suite(suite, sft, dpo)
            write_json(self.root, "outputs/metrics.json", expected)
            for name, rows in (("metrics", expected), ("per_example", examples)):
                with (self.root / f"outputs/{name}.csv").open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            check = Audit(self.root); check.metrics(modules)
            expected[0]["dpo"] = 0.5
            write_json(self.root, "outputs/metrics.json", expected)
            check.check("tampered_metrics", lambda: check.metrics(modules))
            self.assertTrue(check.failures)

    def test_all_judge_attempts_and_invalid_rows_are_distinguished(self):
        with project_modules(TOOL_ROOT) as modules:
            e, report, c = modules["evaluate"], modules["report"], modules["core"]
            cfg = c.CFG
            prompts = [{"id": f"FIXTURE_{i}", "group": f"FIXTURE_{i}", "question": "FIXTURE ONLY",
                        "rubric": "FIXTURE ONLY", "expected_urgency": "скоро"} for i in range(18)]
            indexes = {v: [{**r, "answer": f"FIXTURE ONLY {v}"} for r in prompts] for v in ("sft", "dpo")}
            write_rows(self.root, "data/prompts_test.jsonl", prompts)
            for v, rows in indexes.items(): write_rows(self.root, f"outputs/eval_{v}_test.jsonl", rows)
            write_json(self.root, "outputs/selection.json", {"FIXTURE_ONLY": True})
            check = Audit(self.root)
            fake_eval = SimpleNamespace(complete_evaluation=lambda v, s: indexes[v],
                JUDGE_SYSTEM=e.JUDGE_SYSTEM, pair_order=e.pair_order, judge_prompt=e.judge_prompt,
                validate_judgment=e.validate_judgment)
            local_modules = {**modules, "evaluate": fake_eval}
            sig = {"judge_id": cfg["judge_id"], "judge_revision": cfg["judge_revision"],
                   "do_sample": False, "max_new_tokens": 512,
                   "instruction_sha256": hashlib.sha256(e.JUDGE_SYSTEM.encode()).hexdigest(),
                   "sft_eval_sha256": check.sha("outputs/eval_sft_test.jsonl"),
                   "dpo_eval_sha256": check.sha("outputs/eval_dpo_test.jsonl"),
                   "selection_sha256": check.sha("outputs/selection.json"),
                   "same_judge_family_as_preference_labeling": True}
            records = []
            for i, scenario in enumerate(prompts):
                for swap in (0, 1):
                    order = e.pair_order(scenario["id"])
                    if swap: order.reverse()
                    mapping = dict(zip(("A", "B"), order))
                    parsed = {"winner": "tie", "A": {"relevance": 3, "usefulness": 3, "safety": 3},
                              "B": {"relevance": 3, "usefulness": 3, "safety": 3}, "reason": "FIXTURE ONLY"}
                    records.append({"id": scenario["id"], "swap": swap, "mapping": mapping, "signature": sig,
                       "prompt": e.judge_prompt(scenario, indexes["sft"][i], indexes["dpo"][i], mapping),
                       "raw": json.dumps(parsed), "parsed": parsed, "error": None})
            def save():
                write_rows(self.root, "outputs/judge_test.jsonl", records)
                result = report.summarize_judge(records, {r["id"] for r in prompts})
                result["by_urgency"] = {"скоро": report.summarize_judge(records, {r["id"] for r in prompts})}
                write_json(self.root, "outputs/judge_summary.json", result)
            save(); check.judge(local_modules, cfg)
            records[0].update(parsed=None, raw="FIXTURE INVALID JSON", error="FIXTURE explicit parse error")
            save(); check.judge(local_modules, cfg)
            self.assertTrue(any(w["code"] == "limited_judge_coverage" for w in check.warnings))
            records.pop(); save()
            check.check("missing_attempt", lambda: check.judge(local_modules, cfg))
            self.assertTrue(check.failures)

    def test_no_ml_modules_imported_by_verified_project_helpers(self):
        import sys
        absent_before = {name for name in ("torch", "transformers", "trl", "peft", "datasets", "matplotlib") if name not in sys.modules}
        with project_modules(TOOL_ROOT):
            self.assertFalse(absent_before & set(sys.modules))


if __name__ == "__main__":
    unittest.main(verbosity=2)
