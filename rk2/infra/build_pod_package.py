"""Create a portable, code-only pod package. No cluster calls or model execution."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import os
import zipfile

HERE = Path(__file__).resolve().parent
DEFAULT_SOURCE = HERE / "source_bundle.zip"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-bundle", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=HERE / "autoservice_rk2_pod_package.zip")
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("rk2_pod_runner", HERE / "run_pod.py")
    runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
    frozen, cfg = runner.inspect_bundle(args.source_bundle)
    assets = {name: (HERE / name).read_bytes() for name in ("run_pod.py", "run_pod.sh", "README.md")}
    assets["source_bundle.zip"] = args.source_bundle.read_bytes()
    manifest = {"format": "autoservice_rk2_pod_package_v1", "source_bundle_sha256": runner.SOURCE_SHA256,
                "frozen_experiment_files": frozen,
                "files": {name: {"bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}
                          for name, body in assets.items()}}
    assets["package_manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=2).encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".rk2-pod-package-", suffix=".tmp", dir=args.output.parent)
    os.close(fd)
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, body in sorted(assets.items()):
                archive.writestr("autoservice_rk2_pod/" + name, body)
        os.replace(temporary, args.output)
    finally:
        if Path(temporary).exists(): Path(temporary).unlink()
    print(json.dumps({"package": str(args.output.resolve()), "bytes": args.output.stat().st_size,
                      "sha256": runner.sha(args.output), "source_bundle_sha256": runner.SOURCE_SHA256,
                      "frozen_files": len(frozen), "model_weights_included": False}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
