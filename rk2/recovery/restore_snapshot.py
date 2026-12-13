"""Verify a checkpoint ZIP and optionally restore it into a NEW directory.

This offline utility does not mount Drive, execute archived code, train a model,
or certify that an experiment is complete. The expected archive hash must come
from the sidecar .zip.json or a separately recorded SHA-256 value.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
import zipfile

ARCHIVE_ROOT = "autoservice_rk2"
MANIFEST_NAME = "_checkpoint_backup_manifest.json"


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate JSON key: {key}")
        value[key] = item
    return value


def _json(data):
    return json.loads(data, object_pairs_hook=_unique_object)


def _sha(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise ValueError("Expected a 64-character SHA-256 value")
    return value.lower()


def _safe_relative(value):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ValueError(f"Invalid archive path: {value!r}")
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts) or PurePosixPath(value).is_absolute():
        raise ValueError(f"Invalid archive path: {value!r}")
    return parts


def _fingerprint(stream):
    record = os.fstat(stream.fileno())
    return (record.st_dev, record.st_ino, record.st_size, record.st_mtime_ns)


def verify_or_restore(archive_path, *, metadata_path=None, expected_sha256=None, target=None):
    archive_path = Path(archive_path)
    metadata = None
    if metadata_path is not None:
        metadata = _json(Path(metadata_path).read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or metadata.get("format") != "autoservice_project_snapshot_v1":
            raise ValueError("Unsupported checkpoint metadata format")
        recorded = _sha(metadata["archive_sha256"])
        if expected_sha256 is not None and _sha(expected_sha256) != recorded:
            raise ValueError("Explicit hash disagrees with checkpoint metadata")
        expected_sha256 = recorded
    if expected_sha256 is None:
        raise ValueError("Supply the .zip.json metadata or a separately recorded SHA-256")
    expected_sha256 = _sha(expected_sha256)
    target = Path(target).absolute() if target is not None else None
    if target is not None and (target.exists() or target.is_symlink()):
        raise FileExistsError(f"Restore target already exists; it will not be overwritten: {target}")
    staging = None
    try:
        with archive_path.open("rb") as source:
            fingerprint = _fingerprint(source)
            digest = hashlib.sha256()
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
            actual_sha256 = digest.hexdigest()
            if actual_sha256 != expected_sha256:
                raise ValueError("Checkpoint archive SHA-256 mismatch")
            if metadata is not None and metadata.get("archive_bytes") != fingerprint[2]:
                raise ValueError("Checkpoint archive size disagrees with metadata")
            source.seek(0)
            with zipfile.ZipFile(source) as archive:
                names = [entry.filename for entry in archive.infolist()]
                if len(names) != len(set(names)):
                    raise ValueError("Duplicate ZIP member names")
                manifest = _json(archive.read(MANIFEST_NAME))
                if not isinstance(manifest, dict) or manifest.get("format") != "autoservice_backup_manifest_v1" or manifest.get("archive_root") != ARCHIVE_ROOT:
                    raise ValueError("Unsupported checkpoint manifest")
                files = manifest.get("files")
                if not isinstance(files, dict) or not files:
                    raise ValueError("Empty or invalid checkpoint file manifest")
                expected_names = {MANIFEST_NAME}
                for relative, record in files.items():
                    _safe_relative(relative)
                    if not isinstance(record, dict) or type(record.get("bytes")) is not int or record["bytes"] < 0:
                        raise ValueError(f"Invalid file size: {relative}")
                    _sha(record.get("sha256"))
                    expected_names.add(f"{ARCHIVE_ROOT}/{relative}")
                if set(names) != expected_names:
                    raise ValueError("ZIP members disagree with the manifest")
                for entry in archive.infolist():
                    file_type = stat.S_IFMT(entry.external_attr >> 16)
                    if entry.is_dir() or file_type not in (0, stat.S_IFREG):
                        raise ValueError(f"Unexpected non-regular ZIP member: {entry.filename}")
                if target is not None:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    staging = Path(tempfile.mkdtemp(prefix=".rk2-restore-", dir=target.parent))
                total_bytes = 0
                for relative, record in sorted(files.items()):
                    member = archive.getinfo(f"{ARCHIVE_ROOT}/{relative}")
                    if member.file_size != record["bytes"]:
                        raise ValueError(f"Manifest size mismatch: {relative}")
                    destination = staging.joinpath(*_safe_relative(relative)) if staging else None
                    if destination is not None:
                        destination.parent.mkdir(parents=True, exist_ok=True)
                    sink = destination.open("xb") if destination is not None else None
                    file_digest, size = hashlib.sha256(), 0
                    try:
                        with archive.open(member) as stream:
                            for block in iter(lambda: stream.read(1024 * 1024), b""):
                                file_digest.update(block)
                                size += len(block)
                                if sink is not None:
                                    sink.write(block)
                    finally:
                        if sink is not None:
                            sink.close()
                    if size != record["bytes"] or file_digest.hexdigest() != _sha(record["sha256"]):
                        raise ValueError(f"File SHA-256/size mismatch: {relative}")
                    total_bytes += size
            if _fingerprint(source) != fingerprint:
                raise RuntimeError("Checkpoint changed during verification")
        if target is not None:
            if target.exists() or target.is_symlink():
                raise FileExistsError(f"Restore target appeared during verification: {target}")
            staging.rename(target)
            staging = None
        return {
            "verified": True,
            "archive_sha256": actual_sha256,
            "stage": manifest.get("stage"),
            "created_at_utc": manifest.get("created_at_utc"),
            "files": len(files),
            "uncompressed_bytes": total_bytes,
            "restored_to": str(target) if target is not None else None,
            "experiment_complete": "not_assessed; run pack_results.py against actual artifacts",
        }
    finally:
        if staging is not None:
            shutil.rmtree(staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--metadata", type=Path, help="Defaults to ARCHIVE.zip.json if present")
    parser.add_argument("--expected-sha256", help="Separately recorded archive hash")
    parser.add_argument("--target", type=Path, help="New project directory; omit to verify without extraction")
    args = parser.parse_args()
    metadata = args.metadata
    sidecar = args.archive.with_suffix(args.archive.suffix + ".json")
    if metadata is None and sidecar.is_file():
        metadata = sidecar
    try:
        result = verify_or_restore(args.archive, metadata_path=metadata,
                                   expected_sha256=args.expected_sha256, target=args.target)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile) as error:
        parser.exit(1, f"restore error: {type(error).__name__}: {error}\n")


if __name__ == "__main__":
    main()
