"""Local, atomic project snapshots and a bounded stdout fallback for file transfer.

No Drive mount, credentials, network access or ML libraries are used.
The archive contains code, data and all available outputs, including saved LoRA
adapters. It is a project snapshot, not a promise of an optimizer-resume checkpoint.

Create at a stage boundary, while no other stage writes results:
    python checkpoint_backup.py --output /content/autoservice_rk2_backup.zip --stage after_preferences
Inspect the existing archive without creating/replacing it:
    python checkpoint_backup.py --output /content/autoservice_rk2_backup.zip --info
Print exactly one zero-based chunk (two lines: JSON header, then base64):
    python checkpoint_backup.py --output /content/autoservice_rk2_backup.zip --emit-chunk 0

Each raw chunk is 64 KiB by default, never more than 512 KiB. A receiver must
verify every chunk hash and the final archive hash from --info; a missing or
truncated browser output is an error, not a recovered artifact.
"""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile

DEFAULT_CHUNK_BYTES = 64 * 1024
MAX_CHUNK_BYTES = 512 * 1024
ARCHIVE_ROOT = "autoservice_rk2"
MANIFEST_NAME = "_checkpoint_backup_manifest.json"
EXCLUDED_DIRECTORIES = {"inputs", "tmp", "recovery", "__pycache__", ".git", ".ipynb_checkpoints"}


def _chunk_bytes(value):
    value = int(value)
    if not 1 <= value <= MAX_CHUNK_BYTES:
        raise ValueError(f"chunk size must be between 1 and {MAX_CHUNK_BYTES} raw bytes")
    return value


def _fingerprint(stat):
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def _snapshot_entries(root, excluded_files):
    """Never follow project symlinks into unrequested external directories."""
    entries = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in EXCLUDED_DIRECTORIES for part in relative.parts):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        if path.resolve() in excluded_files:
            continue
        # Stale temporaries from an interrupted instance of this script are not
        # evidence or source data. Normal result files are not suffix-filtered.
        if path.name.startswith(".autoservice-backup-") and path.name.endswith(".tmp"):
            continue
        entries.append((path, relative.as_posix()))
    return entries


def _add_file(archive, path, relative):
    before = _fingerprint(path.stat())
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as source, archive.open(f"{ARCHIVE_ROOT}/{relative}", "w", force_zip64=True) as destination:
        if _fingerprint(os.fstat(source.fileno())) != before:
            raise RuntimeError(f"Source changed before reading: {relative}")
        while True:
            chunk = source.read(1024 * 1024)
            if not chunk:
                break
            destination.write(chunk)
            digest.update(chunk)
            size += len(chunk)
        if _fingerprint(os.fstat(source.fileno())) != before:
            raise RuntimeError(f"Source changed during reading: {relative}; retry after the running stage stops")
    if size != before[2] or _fingerprint(path.stat()) != before:
        raise RuntimeError(f"Source changed during snapshot: {relative}")
    return {"bytes": size, "sha256": digest.hexdigest()}, before


def _open_archive_info(path, chunk_bytes):
    """Hash and read metadata from one open file, resisting atomic replacement."""
    chunk_bytes = _chunk_bytes(chunk_bytes)
    source = Path(path).open("rb")
    try:
        before = _fingerprint(os.fstat(source.fileno()))
        digest = hashlib.sha256()
        size = 0
        while True:
            data = source.read(1024 * 1024)
            if not data:
                break
            digest.update(data)
            size += len(data)
        if _fingerprint(os.fstat(source.fileno())) != before or size != before[2]:
            raise RuntimeError("Archive changed while hashing; retry against a stable snapshot")
        if size == 0:
            raise ValueError("Archive is empty")
        source.seek(0)
        if source.read(4) != b"PK\x03\x04":
            raise ValueError("Expected an existing ZIP archive")
        info = {
            "format": "autoservice_project_snapshot_v1",
            "archive_name": Path(path).name,
            "archive_bytes": size,
            "archive_sha256": digest.hexdigest(),
            "chunk_bytes": chunk_bytes,
            "chunks": (size + chunk_bytes - 1) // chunk_bytes,
            "index_base": 0,
        }
        return source, before, info
    except BaseException:
        source.close()
        raise


def archive_info(path, chunk_bytes=DEFAULT_CHUNK_BYTES):
    source, _, info = _open_archive_info(path, chunk_bytes)
    source.close()
    return info


def read_chunk(path, index, chunk_bytes=DEFAULT_CHUNK_BYTES):
    """Return one chunk only; this function never prints binary/base64 content."""
    if type(index) is not int or index < 0:
        raise ValueError("chunk index must be a nonnegative zero-based integer")
    source, fingerprint, info = _open_archive_info(path, chunk_bytes)
    try:
        if index >= info["chunks"]:
            raise IndexError(f"chunk index {index} is outside 0..{info['chunks'] - 1}")
        offset = index * info["chunk_bytes"]
        source.seek(offset)
        data = source.read(min(info["chunk_bytes"], info["archive_bytes"] - offset))
        if _fingerprint(os.fstat(source.fileno())) != fingerprint:
            raise RuntimeError("Archive changed while reading a chunk")
        header = {**info, "format": "autoservice_checkpoint_chunk_v1",
                  "index": index, "offset": offset, "raw_bytes": len(data),
                  "chunk_sha256": hashlib.sha256(data).hexdigest()}
        return header, base64.b64encode(data).decode("ascii")
    finally:
        source.close()


def create_snapshot(root, output, stage="manual", chunk_bytes=DEFAULT_CHUNK_BYTES):
    """Publish a verified new ZIP with os.replace, preserving the old ZIP on failure.

    Sources are only read. No core.ensure_inputs(), training signatures, config
    freeze files or result files are rewritten. The manifest exists inside ZIP.
    """
    chunk_bytes = _chunk_bytes(chunk_bytes)
    root, output = Path(root).resolve(), Path(output).absolute()
    if not root.is_dir():
        raise NotADirectoryError(root)
    if output.is_symlink():
        raise ValueError("Output must not be a symbolic link")
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=".autoservice-backup-", suffix=".tmp", dir=output.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    excluded_files = {output.resolve(), temporary.resolve()}
    try:
        entries = _snapshot_entries(root, excluded_files)
        if not entries:
            raise ValueError("No source/data/output files found for the snapshot")
        manifests, fingerprints = {}, {}
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
            for path, relative in entries:
                record, fingerprint = _add_file(archive, path, relative)
                manifests[relative] = record
                fingerprints[relative] = fingerprint
            manifest = {
                "format": "autoservice_backup_manifest_v1",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "stage": str(stage),
                "snapshot_kind": "available_project_artifacts_not_optimizer_resume_guarantee",
                "archive_root": ARCHIVE_ROOT,
                "excluded_directories": sorted(EXCLUDED_DIRECTORIES),
                "symlinks_included": False,
                "files": manifests,
            }
            archive.writestr(MANIFEST_NAME, json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False))
        # Require a stable set of source files and stable file identities until
        # the entire archive has finished, rather than accepting a mixed stage.
        after = _snapshot_entries(root, excluded_files)
        if [r for _, r in entries] != [r for _, r in after]:
            raise RuntimeError("Project file set changed during snapshot; retry after the stage stops")
        for path, relative in after:
            if _fingerprint(path.stat()) != fingerprints[relative]:
                raise RuntimeError(f"Source changed before publishing: {relative}")
        with zipfile.ZipFile(temporary, "r") as archive:
            damaged = archive.testzip()
            if damaged is not None:
                raise RuntimeError(f"ZIP CRC check failed for {damaged}")
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, output)
        return archive_info(output, chunk_bytes)
    finally:
        if temporary.exists():
            temporary.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, help="Default: ROOT.parent/autoservice_rk2_backup.zip")
    parser.add_argument("--stage", default="manual", help="Descriptive stage stored inside the manifest")
    parser.add_argument("--chunk-bytes", type=int, default=DEFAULT_CHUNK_BYTES)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--info", action="store_true", help="Print JSON metadata for an existing archive")
    mode.add_argument("--emit-chunk", type=int, metavar="INDEX", help="Print only this zero-based chunk and its JSON header")
    args = parser.parse_args()
    try:
        chunk_bytes = _chunk_bytes(args.chunk_bytes)
        output = args.output or args.root.resolve().parent / "autoservice_rk2_backup.zip"
        if args.info:
            print(json.dumps(archive_info(output, chunk_bytes), ensure_ascii=False, allow_nan=False))
        elif args.emit_chunk is not None:
            header, encoded = read_chunk(output, args.emit_chunk, chunk_bytes)
            # Exactly two stdout lines. No status/progress text can corrupt the
            # one-part transfer protocol or leak unrelated archive contents.
            sys.stdout.write(json.dumps(header, ensure_ascii=False, allow_nan=False) + "\n" + encoded + "\n")
        else:
            print(json.dumps(create_snapshot(args.root, output, args.stage, chunk_bytes), ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, IndexError, RuntimeError, zipfile.BadZipFile) as error:
        parser.exit(1, f"backup error: {type(error).__name__}: {error}\n")


if __name__ == "__main__":
    main()
