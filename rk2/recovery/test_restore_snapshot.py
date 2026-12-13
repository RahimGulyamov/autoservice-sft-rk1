"""Offline integrity/failure checks; no model, GPU or Drive access."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import warnings
import zipfile

from restore_snapshot import MANIFEST_NAME, verify_or_restore

spec = importlib.util.spec_from_file_location("checkpoint_backup", Path(__file__).resolve().parents[1] / "checkpoint_backup.py")
backup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backup)


class RestoreChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.project = self.root / "source"
        (self.project / "data").mkdir(parents=True)
        (self.project / "data/пример.jsonl").write_text('{"answer":"проверка"}\n', encoding="utf-8")
        (self.project / "adapter_model.safetensors").write_bytes(bytes(range(256)) * 1100)
        self.archive = self.root / "stage.zip"
        self.info = backup.create_snapshot(self.project, self.archive, "fixture_only")
        self.sidecar = self.root / "stage.zip.json"
        self.sidecar.write_text(json.dumps(self.info), encoding="utf-8")
        self.target = self.root / "restored"
        self.addCleanup(self.temp.cleanup)

    def rewrite(self, transform):
        with zipfile.ZipFile(self.archive) as source:
            entries = [(item, source.read(item)) for item in source.infolist()]
        entries = transform(entries)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(self.archive, "w", zipfile.ZIP_DEFLATED) as dest:
                for item, content in entries:
                    dest.writestr(item, content)
        return hashlib.sha256(self.archive.read_bytes()).hexdigest()

    def test_round_trip_preserves_exact_files(self):
        result = verify_or_restore(self.archive, metadata_path=self.sidecar, target=self.target)
        self.assertTrue(result["verified"])
        self.assertEqual(result["stage"], "fixture_only")
        self.assertEqual(result["files"], 2)
        for source in self.project.rglob("*"):
            if source.is_file():
                self.assertEqual(source.read_bytes(), (self.target / source.relative_to(self.project)).read_bytes())

    def test_verify_only_and_expected_hash_required(self):
        result = verify_or_restore(self.archive, expected_sha256=self.info["archive_sha256"])
        self.assertIsNone(result["restored_to"])
        self.assertFalse(self.target.exists())
        with self.assertRaises(ValueError):
            verify_or_restore(self.archive)

    def test_wrong_archive_hash_does_not_publish(self):
        with self.assertRaisesRegex(ValueError, "archive SHA-256 mismatch"):
            verify_or_restore(self.archive, expected_sha256="0" * 64, target=self.target)
        self.assertFalse(self.target.exists())

    def test_inner_hash_mismatch_cleans_staging(self):
        def change_manifest(entries):
            changed = []
            for item, content in entries:
                if item.filename == MANIFEST_NAME:
                    manifest = json.loads(content)
                    manifest["files"]["data/пример.jsonl"]["sha256"] = "0" * 64
                    content = json.dumps(manifest).encode()
                changed.append((item, content))
            return changed
        digest = self.rewrite(change_manifest)
        with self.assertRaisesRegex(ValueError, "File SHA-256/size mismatch"):
            verify_or_restore(self.archive, expected_sha256=digest, target=self.target)
        self.assertFalse(self.target.exists())
        self.assertEqual(list(self.root.glob(".rk2-restore-*")), [])

    def test_traversal_rejected_even_with_matching_outer_hash(self):
        def traversal(entries):
            changed = []
            for item, content in entries:
                if item.filename == MANIFEST_NAME:
                    manifest = json.loads(content)
                    manifest["files"]["../outside"] = {"bytes": 1, "sha256": hashlib.sha256(b"x").hexdigest()}
                    content = json.dumps(manifest).encode()
                changed.append((item, content))
            changed.append(("autoservice_rk2/../outside", b"x"))
            return changed
        digest = self.rewrite(traversal)
        with self.assertRaisesRegex(ValueError, "Invalid archive path"):
            verify_or_restore(self.archive, expected_sha256=digest, target=self.target)
        self.assertFalse((self.root / "outside").exists())

    def test_duplicate_and_unlisted_zip_members_rejected(self):
        digest = self.rewrite(lambda entries: entries + [entries[0]])
        with self.assertRaisesRegex(ValueError, "Duplicate ZIP"):
            verify_or_restore(self.archive, expected_sha256=digest, target=self.target)
        self.assertFalse(self.target.exists())

    def test_existing_target_preserved(self):
        self.target.mkdir()
        marker = self.target / "keep.txt"
        marker.write_text("keep")
        with self.assertRaises(FileExistsError):
            verify_or_restore(self.archive, metadata_path=self.sidecar, target=self.target)
        self.assertEqual(marker.read_text(), "keep")

    def test_metadata_conflict_and_wrong_size_rejected(self):
        with self.assertRaisesRegex(ValueError, "disagrees"):
            verify_or_restore(self.archive, metadata_path=self.sidecar, expected_sha256="0" * 64)
        self.info["archive_bytes"] += 1
        self.sidecar.write_text(json.dumps(self.info))
        with self.assertRaisesRegex(ValueError, "size disagrees"):
            verify_or_restore(self.archive, metadata_path=self.sidecar, target=self.target)
        self.assertFalse(self.target.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
