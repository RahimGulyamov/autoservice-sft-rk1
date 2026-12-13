"""Read-only offline audit of an EXTRACTED RK2 project, not a GPU-run certificate.

python3 -B recovery/audit_results.py --root /path/to/autoservice_rk2
JSON is printed to stdout only. Exit: 0 no missing/failures, 1 failures, 2 missing.
No downloads, ML execution, source writes or automatic repairs are performed.
Run against a stable extracted snapshot, not a directory being written by Colab.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import struct
import sys

TOOL_ROOT = Path(__file__).resolve().parent.parent
MODULES = ("core", "rk1_common", "rk1_checks", "scenarios", "evaluate", "preferences", "report")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_json(text):
    def invalid(value):
        raise ValueError(f"Non-finite JSON constant: {value}")
    return json.loads(text, object_pairs_hook=unique_object, parse_constant=invalid)


class MissingArtifact(Exception):
    pass


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Audit:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.failures, self.missing, self.warnings, self.checks = [], [], [], []
        self.observations = {}

    def note(self, target, **record):
        if record not in target:
            target.append(record)

    def path(self, relative):
        path = self.root / relative
        require(path.resolve().is_relative_to(self.root), f"Path escapes project: {relative}")
        require(not path.is_symlink(), f"Symlink not accepted as an artifact: {relative}")
        return path

    def need(self, relative):
        path = self.path(relative)
        if not path.is_file():
            self.note(self.missing, path=relative, reason="required file absent")
            raise MissingArtifact(relative)
        if path.stat().st_size == 0:
            raise ValueError(f"Required file is empty: {relative}")
        return path

    def sha(self, relative):
        # pack_results hashes every ordinary file, including a not-yet-flushed
        # runner log. Empty files have a valid SHA-256; semantic non-emptiness
        # belongs to need()/obj()/rows(), not this general integrity operation.
        path = self.path(relative)
        if not path.is_file():
            self.note(self.missing, path=relative, reason="file listed for hash verification is absent")
            raise MissingArtifact(relative)
        before = path.stat()
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        after = path.stat()
        require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                f"Artifact changed during audit: {relative}")
        return digest.hexdigest()

    def obj(self, relative):
        return parse_json(self.need(relative).read_text(encoding="utf-8"))

    def rows(self, relative):
        records = []
        for number, line in enumerate(self.need(relative).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = parse_json(line)
            require(isinstance(row, dict), f"Expected JSON object: {relative}:{number}")
            records.append(row)
        require(records, f"No JSONL records: {relative}")
        return records

    def check(self, name, function):
        try:
            function()
        except MissingArtifact as exc:
            self.checks.append({"check": name, "status": "missing", "detail": str(exc)})
        except FileNotFoundError as exc:
            filename = Path(exc.filename).resolve() if exc.filename else None
            relative = (str(filename.relative_to(self.root)) if filename and filename.is_relative_to(self.root)
                        else str(filename or exc))
            self.note(self.missing, path=relative, reason="dependency required by an existing offline function is absent")
            self.checks.append({"check": name, "status": "missing", "detail": relative})
        except Exception as exc:
            self.failures.append({"check": name, "detail": f"{type(exc).__name__}: {exc}"})
            self.checks.append({"check": name, "status": "failed"})
        else:
            self.checks.append({"check": name, "status": "passed"})

    def warn(self, code, detail):
        self.note(self.warnings, code=code, detail=detail)

    def required(self, cfg):
        paths = ["REPORT_RK2.md", "README.md", "config.json", "outputs/config_used.json",
                 "provenance/rk1_source.json", "provenance/rk1_test.jsonl",
                 "outputs/input_manifest.json", "outputs/environment.json", "outputs/pip-freeze.txt",
                 "data/manifest.json", "outputs/candidates.jsonl", "outputs/preference_judge.jsonl",
                 "outputs/preference_decisions.json", "outputs/preference_audit.json",
                 "outputs/selection.json", "outputs/judge_test.jsonl", "outputs/judge_summary.json",
                 "outputs/metrics.json", "outputs/metrics.csv", "outputs/per_example.csv",
                 "outputs/comparison_test.png", "outputs/comparison_regression.png",
                 "outputs/dpo_training_curves.png"]
        paths += [f"data/prompts_{s}.jsonl" for s in ("train", "dev", "test", "regression")]
        paths += [f"data/preferences_{s}.jsonl" for s in ("train", "dev")]
        variants = ["sft", *(str(t["id"]) for t in cfg["trials"]), "dpo"]
        paths += [f"outputs/eval_{v}_dev.jsonl" for v in variants]
        paths += [f"outputs/eval_{v}_{s}.jsonl" for s in ("test", "regression") for v in ("sft", "dpo")]
        paths += [f"inputs/sft_adapter/{name}" for name in ("adapter_model.safetensors", "adapter_config.json")]
        for trial in cfg["trials"]:
            base = f"outputs/trials/{trial['id']}"
            paths += [f"{base}/{name}" for name in ("summary.json", "sanity.json", "logs.jsonl",
                       "tokenization_audit.json", "adapter/adapter_model.safetensors", "adapter/adapter_config.json")]
        absent, invalid = [], []
        for path in paths:
            try:
                self.need(path)
            except MissingArtifact:
                absent.append(path)
            except ValueError as exc:
                invalid.append(str(exc))
        self.observations["required_files"] = len(paths)
        if invalid:
            raise ValueError("; ".join(invalid))
        if absent:
            raise MissingArtifact(f"{len(absent)} required files absent; see missing list")

    def protocol(self):
        # Trust the auditor's accompanying protocol manifest, not arbitrary code in --root.
        anchor = parse_json((TOOL_ROOT / "provenance/recovery_protocol.json").read_text(encoding="utf-8"))
        target = self.obj("provenance/recovery_protocol.json")
        require(target["files"] == anchor["files"], "Protocol manifest differs from the auditor's reference")
        require(len(anchor["files"]) == 11, "Expected 11 frozen experiment files")
        for relative, item in anchor["files"].items():
            require(item["original_sha256"] == item["recovery_sha256"], f"Protocol was changed: {relative}")
            require(self.sha(relative) == item["original_sha256"], f"Frozen source hash mismatch: {relative}")

    def provenance(self, cfg):
        require(self.obj("outputs/config_used.json") == cfg, "config_used does not match config.json")
        src = self.obj("provenance/rk1_source.json")
        require(self.obj("outputs/input_manifest.json") == src, "SFT input manifest differs from provenance")
        for filename, expected in src["adapter_files"].items():
            require(self.sha(f"inputs/sft_adapter/{filename}") == expected, f"Wrong source SFT: {filename}")
        env = self.obj("outputs/environment.json")
        require(env.get("gpu") and env.get("torch") and env.get("cuda") and env.get("packages"),
                "Missing recorded GPU/environment fields")

    def splits(self, modules):
        expected = modules["scenarios"].build_scenarios()
        manifest = self.obj("data/manifest.json")
        self.observations["split_rows"] = {s: len(v) for s, v in expected.items()}
        for split, scenarios in expected.items():
            relative = f"data/prompts_{split}.jsonl"
            actual = self.rows(relative)
            require(actual == scenarios, f"Frozen prompts changed: {split}")
            meta = manifest["splits"][split]
            require(meta["rows"] == len(actual), f"Manifest row count: {split}")
            require(meta["groups"] == len({r["group"] for r in actual}), f"Manifest group count: {split}")
            require(meta["sha256"] == self.sha(relative), f"Manifest SHA mismatch: {split}")

    def preferences(self, modules, cfg):
        c, p = modules["core"], modules["preferences"]
        prompts = {r["id"]: (s, r) for s in ("train", "dev") for r in self.rows(f"data/prompts_{s}.jsonl")}
        candidates = self.rows("outputs/candidates.jsonl")
        grouped = defaultdict(list)
        unique = set()
        for row in candidates:
            cid = row["candidate_id"]
            require(cid not in unique, f"Duplicate candidate: {cid}"); unique.add(cid)
            split, prompt = prompts[row["id"]]
            require(row["split"] == split, f"Candidate split changed: {cid}")
            require(all(row[k] == v for k, v in prompt.items()), f"Candidate prompt changed: {cid}")
            i = row["candidate_index"]
            require(type(i) is int and 0 <= i < cfg["candidate_max"], f"Candidate index: {cid}")
            require(cid == f"{row['id']}:c{i}", f"Candidate id/index mismatch: {cid}")
            require(row["checks"] == c.assess(row["answer"], prompt), f"Candidate checks mismatch: {cid}")
            g = row["generation"]
            expected_seed = None if i == 0 else cfg["seed"] + int(hashlib.sha256(f"{row['id']}:{i}".encode()).hexdigest()[:7], 16)
            require(g["seed"] == expected_seed and g["do_sample"] == (i != 0), f"Generation seed: {cid}")
            require(g["model_id"] == cfg["model_id"] and g["base_revision"] == cfg["model_revision"], f"Generator revision: {cid}")
            require(g["max_new_tokens"] == cfg["max_new_tokens"], f"Generation limit: {cid}")
            grouped[row["id"]].append(row)
        require(set(grouped) == set(prompts), "Candidate coverage does not match all train/dev prompts")
        for qid, group in grouped.items():
            require(set(range(cfg["candidate_count"])) <= {r["candidate_index"] for r in group}, f"Initial candidates missing: {qid}")
        audits = self.rows("outputs/preference_judge.jsonl")
        rebuilt = {s: [] for s in ("train", "dev")}
        decisions, reasons = [], Counter()
        for qid, group in grouped.items():
            signature = hashlib.sha256(json.dumps([(r["candidate_id"], r["answer"]) for r in group], ensure_ascii=False).encode()).hexdigest()
            current = [r for r in audits if r["id"] == qid and r.get("signature") == signature]
            require(len(current) == 2 and {r["swap"] for r in current} == {0, 1}, f"Preference judge attempts incomplete: {qid}")
            for row in current:
                if row.get("parsed") is not None:
                    require(c.parse_judge(row["raw"]) == row["parsed"], f"Preference raw/parsed mismatch: {qid}")
                    p.validate_scores(row["parsed"], row["mapping"])
            pair, reason = p.choose_pair(group, sorted(current, key=lambda r: r["swap"]))
            if pair:
                rebuilt[group[0]["split"]].append(pair)
            else:
                reasons[reason] += 1
            decisions.append({"id": qid, "signature": signature, "retained": bool(pair), "reason": reason})
        require(self.obj("outputs/preference_decisions.json") == decisions, "Preference decisions differ from raw candidates/judgments")
        audit = self.obj("outputs/preference_audit.json")
        for split in ("train", "dev"):
            require(self.rows(f"data/preferences_{split}.jsonl") == rebuilt[split], f"Stored preferences differ from raw ranking: {split}")
            require(audit[f"retained_{split}"] == len(rebuilt[split]) >= cfg[f"min_{split}_pairs"], f"Retained count/minimum: {split}")
            require(audit[f"attempted_{split}"] == sum(v[0] == split for v in prompts.values()), f"Attempted count: {split}")
        require(audit["rejection_reasons"] == dict(reasons), "Preference rejection counts differ")
        require(audit.get("ready") is True and audit.get("all_candidates_from_saved_RK1_SFT") is True, "Preference audit not ready")
        self.observations["preference_pairs"] = {s: len(v) for s, v in rebuilt.items()}
        self.warn("not_expert_labels", "Offline consistency does not establish automotive correctness of preference labels.")

    def trial(self, trial):
        base = f"outputs/trials/{trial['id']}"
        summary = self.obj(f"{base}/summary.json")
        require(summary.get("trial_id") == trial["id"] and not summary.get("signature", {}).get("smoke"), "Wrong trial/smoke summary")
        require(summary.get("steps") == trial["steps"], f"Trial did not reach configured steps: {trial['id']}")
        for flag in ("reference_is_sft", "reference_unchanged", "base_unchanged", "policy_changed"):
            require(summary.get(flag) is True, f"Missing successful check {flag}: {trial['id']}")
        for prefix in ("reference", "base"):
            require(summary[f"{prefix}_before_sha256"] == summary[f"{prefix}_after_sha256"], f"Frozen {prefix} changed")
        require(summary["policy_before_sha256"] != summary["policy_after_sha256"], "Policy digest unchanged")
        sanity = self.obj(f"{base}/sanity.json")
        require(abs(sanity["initial_loss"] - math.log(2)) <= 0.0011, "Initial DPO loss not log(2)")
        for flag in ("finite_nonzero_policy_gradient", "reference_and_base_have_no_gradients"):
            require(sanity.get(flag) is True, f"Missing sanity flag: {flag}")
        require(sanity.get("prompt_mask_and_eos_check") == "passed", "Mask/EOS sanity not passed")
        logs = self.rows(f"{base}/logs.jsonl")
        for key in ("loss", "rewards/chosen", "rewards/rejected", "rewards/margins", "rewards/accuracies"):
            values = [r[key] for r in logs if key in r]
            require(values and all(type(x) in (float, int) and math.isfinite(x) for x in values), f"Missing/nonfinite curve {key}: {trial['id']}")
        require(any(r.get("step") == trial["steps"] for r in logs), "No log at final configured step")
        # Header/offset check needs no torch or safetensors dependency.
        path = self.need(f"{base}/adapter/adapter_model.safetensors")
        with path.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            require(0 < length < path.stat().st_size - 8, "Invalid safetensors header size")
            header = parse_json(stream.read(length))
        tensors = [v for k, v in header.items() if k != "__metadata__"]
        require(tensors and max(v["data_offsets"][1] for v in tensors) == path.stat().st_size - 8 - length, "Safetensors data offsets do not match file size")
        require(sum(math.prod(v["shape"]) for v in tensors) == summary["trainable_parameters"], "Adapter parameter count differs from summary")

    def evaluations(self, modules, cfg):
        e = modules["evaluate"]
        self.need("outputs/selection.json")
        e.verify_selection()
        for variant in ["sft", *(t["id"] for t in cfg["trials"]), "dpo"]:
            e.complete_evaluation(variant, "dev")
        for suite in ("test", "regression"):
            for variant in ("sft", "dpo"):
                e.complete_evaluation(variant, suite)

    def judge(self, modules, cfg):
        e, c, report = modules["evaluate"], modules["core"], modules["report"]
        expected = self.rows("data/prompts_test.jsonl")
        sft = {r["id"]: r for r in e.complete_evaluation("sft", "test")}
        dpo = {r["id"]: r for r in e.complete_evaluation("dpo", "test")}
        records = self.rows("outputs/judge_test.jsonl")
        require(len(records) == 2 * len(expected), f"Expected {2 * len(expected)} final judge attempts, got {len(records)}")
        index = {r["id"]: r for r in expected}
        keys = {(r["id"], r["swap"]) for r in records}
        require(len(keys) == len(records) and keys == {(rid, swap) for rid in index for swap in (0, 1)}, "Judge id/swap coverage mismatch")
        signature = {"judge_id": cfg["judge_id"], "judge_revision": cfg["judge_revision"],
                     "do_sample": False, "max_new_tokens": 512,
                     "instruction_sha256": hashlib.sha256(e.JUDGE_SYSTEM.encode()).hexdigest(),
                     "sft_eval_sha256": self.sha("outputs/eval_sft_test.jsonl"),
                     "dpo_eval_sha256": self.sha("outputs/eval_dpo_test.jsonl"),
                     "selection_sha256": self.sha("outputs/selection.json"),
                     "same_judge_family_as_preference_labeling": True}
        for row in records:
            order = e.pair_order(row["id"])
            if row["swap"]: order.reverse()
            mapping = dict(zip(("A", "B"), order))
            require(row["mapping"] == mapping and row.get("signature") == signature, "Judge provenance/mapping differs")
            require(row["prompt"] == e.judge_prompt(index[row["id"]], sft[row["id"]], dpo[row["id"]], mapping), "Judge prompt differs from actual answers")
            if row.get("parsed") is not None:
                e.validate_judgment(row["parsed"])
                require(c.parse_judge(row["raw"]) == row["parsed"], "Judge raw/parsed differ")
            else:
                require(bool(row.get("error")), "Invalid judge row lacks an explicit error")
        result = report.summarize_judge(records, set(index))
        strata = defaultdict(set)
        for row in expected: strata[row["expected_urgency"]].add(row["id"])
        result["by_urgency"] = {category: report.summarize_judge([r for r in records if r["id"] in ids], ids)
                                for category, ids in sorted(strata.items())}
        require(self.obj("outputs/judge_summary.json") == result, "Judge summary differs from raw judgments")
        self.observations["judge"] = {k: result[k] for k in ("total_rows", "valid_rows", "stable_pairs", "order_disagreements", "invalid_pairs")}
        if result["invalid_pairs"] or result["order_disagreements"]:
            self.warn("limited_judge_coverage", "All attempts exist, but invalid/position-unstable pairs limit claims; report coverage and denominators.")

    def metrics(self, modules):
        report = modules["report"]
        expected, per_example = [], []
        for suite in ("test", "regression", "dev"):
            pair = [self.rows(f"outputs/eval_{v}_{suite}.jsonl") for v in ("sft", "dpo")]
            expected += report.metrics_for_suite(suite, *pair)
            for variant, records in zip(("sft", "dpo"), pair):
                for row in records:
                    per_example.append({"suite": suite, "variant": variant, "id": row["id"], "group": row["group"],
                        **{k: row["checks"][k] for k in report.METRICS},
                        "hit_token_limit": row.get("hit_token_limit"), "new_tokens": row.get("new_tokens")})
        require(self.obj("outputs/metrics.json") == expected, "Metrics JSON differs from paired raw outputs/bootstrap")
        for relative, recomputed in (("outputs/metrics.csv", expected), ("outputs/per_example.csv", per_example)):
            with self.need(relative).open(encoding="utf-8", newline="") as stream:
                saved = list(csv.DictReader(stream))
            require(saved == [{k: str(v) for k, v in r.items()} for r in recomputed], f"CSV differs from recomputed data: {relative}")

    def manual(self):
        path = self.path("outputs/manual_audit.csv")
        if not path.exists():
            self.warn("manual_audit_absent", "No manual review form; do not claim completed expert/human review.")
            return
        with path.open(encoding="utf-8", newline="") as stream:
            records = list(csv.DictReader(stream))
        completed = sum(bool(r.get("reviewer", "").strip() and r.get("verdict", "").strip() and r.get("reason", "").strip()) for r in records)
        self.observations["manual_rows_completed"] = completed
        if not completed:
            self.warn("manual_audit_blank", "The form exists but has no completed reviewer/verdict/reason; this is not an audit failure or evidence of expertise.")
        else:
            self.warn("manual_review_unverified", f"{completed} filled rows found; reviewer identity/competence and correctness are not established by this tool.")

    def hashes(self, snapshot_manifest=None):
        if snapshot_manifest:
            manifest = parse_json(Path(snapshot_manifest).read_text(encoding="utf-8"))
            require(manifest.get("format") == "autoservice_backup_manifest_v1", "Unknown snapshot manifest")
            expected = {p: r["sha256"] for p, r in manifest["files"].items()}
        else:
            expected = self.obj("outputs/artifact_hashes.json")
        require(isinstance(expected, dict) and expected, "Empty artifact hash manifest")
        if not snapshot_manifest:
            relevant = [str(p.relative_to(self.root)) for base in (self.root / "data", self.root / "outputs")
                        if base.exists() for p in base.rglob("*") if p.is_file() and
                        p.suffix in (".json", ".jsonl", ".csv", ".safetensors", ".png") and
                        p.name != "artifact_hashes.json" and "checkpoints" not in p.parts]
            require(set(relevant) <= set(expected), "Final hash manifest omits existing data/results: " +
                    ", ".join(sorted(set(relevant) - set(expected))))
        for relative, sha in expected.items():
            require(self.sha(relative) == sha, f"Artifact file SHA mismatch: {relative}")
        self.observations["hashed_files_checked"] = len(expected)

    def result(self):
        status = "failed" if self.failures else "partial" if self.missing else "complete_offline_checks_with_warnings" if self.warnings else "complete_offline_checks"
        return {"root": str(self.root), "status": status, "ok": not self.failures and not self.missing,
                "missing": self.missing, "failures": self.failures, "warnings": self.warnings,
                "checks": self.checks, "observations": self.observations,
                "limits": ["No GPU execution or automotive expertise is certified.",
                           "Report prose, chart rendering and public-link access still require review.",
                           "A snapshot may be intact while experimentally incomplete."]}


@contextmanager
def project_modules(root):
    """Import only the source-hash-verified stdlib modules; suppress bytecode writes."""
    previous = {name: sys.modules.get(name) for name in MODULES}
    old_path, old_bytecode = list(sys.path), sys.dont_write_bytecode
    old_out = os.environ.get("AUTOSERVICE_OUTPUT_DIR")
    try:
        for name in MODULES: sys.modules.pop(name, None)
        sys.path.insert(0, str(root)); sys.dont_write_bytecode = True
        os.environ["AUTOSERVICE_OUTPUT_DIR"] = str(root / "outputs")
        yield {name: importlib.import_module(name) for name in MODULES}
    finally:
        for name in MODULES:
            sys.modules.pop(name, None)
            if previous[name] is not None: sys.modules[name] = previous[name]
        sys.path[:] = old_path; sys.dont_write_bytecode = old_bytecode
        if old_out is None: os.environ.pop("AUTOSERVICE_OUTPUT_DIR", None)
        else: os.environ["AUTOSERVICE_OUTPUT_DIR"] = old_out


def audit(root, snapshot_manifest=None):
    check = Audit(root)
    check.check("frozen_protocol_sources", check.protocol)
    try:
        cfg = check.obj("config.json")
    except MissingArtifact:
        return check.result()
    except Exception as exc:
        check.failures.append({"check": "config", "detail": f"{type(exc).__name__}: {exc}"})
        return check.result()
    check.check("required_files", lambda: check.required(cfg))
    check.check("input_and_environment_provenance", lambda: check.provenance(cfg))
    check.check("artifact_hashes", lambda: check.hashes(snapshot_manifest))
    check.check("manual_review_status", check.manual)
    protocol_ok = any(r == {"check": "frozen_protocol_sources", "status": "passed"} for r in check.checks)
    if protocol_ok:
        try:
            with project_modules(check.root) as modules:
                check.check("frozen_splits", lambda: check.splits(modules))
                check.check("preference_provenance_and_reselection", lambda: check.preferences(modules, cfg))
                for trial in cfg["trials"]:
                    check.check("trial_" + trial["id"], lambda t=trial: check.trial(t))
                check.check("frozen_selection_and_all_evaluations", lambda: check.evaluations(modules, cfg))
                check.check("final_judge_coverage_and_summary", lambda: check.judge(modules, cfg))
                check.check("recomputed_metrics_and_csv", lambda: check.metrics(modules))
        except Exception as exc:
            check.failures.append({"check": "safe_module_import", "detail": f"{type(exc).__name__}: {exc}"})
    else:
        check.warn("functions_not_imported", "Frozen sources are missing/changed; no project code was imported. Restore the exact source bundle before deeper checks.")
    return check.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=TOOL_ROOT)
    parser.add_argument("--snapshot-manifest", type=Path,
                        help="Optional extracted backup manifest instead of final outputs/artifact_hashes.json")
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    result = audit(args.root, args.snapshot_manifest)
    print(json.dumps(result, ensure_ascii=False, indent=None if args.compact else 2, allow_nan=False))
    return 1 if result["failures"] else 2 if result["missing"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
