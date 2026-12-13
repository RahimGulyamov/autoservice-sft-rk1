"""Generic Linux/PVC launcher. No Kubernetes, Drive, browser or resource creation.

This runner executes the unchanged RK2 experiment only when explicitly launched.
Its --plan mode performs no deployment, installation, GPU call or project write.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import zipfile

SOURCE_SHA256 = "e0d4b110e6909f635448c07b69fcc38bd1a18c9ff8abc9c1b15f3ea34dc5e376"
SCRIPT_DIR = Path(__file__).resolve().parent


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def inspect_bundle(bundle, expected_sha=SOURCE_SHA256):
    bundle = Path(bundle)
    if sha(bundle) != expected_sha:
        raise ValueError("Original source-bundle SHA mismatch; the experiment is not silently replaced")
    with zipfile.ZipFile(bundle) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate source archive paths")
        for entry in archive.infolist():
            parts = entry.filename.split("/")
            if (len(parts) < 2 or parts[0] != "autoservice_rk2" or "\\" in entry.filename
                    or ":" in entry.filename or any(p in ("", ".", "..") for p in parts)
                    or PurePosixPath(entry.filename).is_absolute()):
                raise ValueError("Unsafe source archive path")
            if entry.is_dir() or stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG):
                raise ValueError("Only regular source files are accepted")
        protocol = json.loads(archive.read("autoservice_rk2/provenance/recovery_protocol.json"))
        frozen = {name: item["original_sha256"] for name, item in protocol["files"].items()}
        if len(frozen) != 11:
            raise ValueError("Expected eleven frozen experiment files")
        for relative, digest in frozen.items():
            if hashlib.sha256(archive.read("autoservice_rk2/" + relative)).hexdigest() != digest:
                raise ValueError("Frozen source changed inside bundle: " + relative)
        cfg = json.loads(archive.read("autoservice_rk2/config.json"))
    return frozen, cfg


def deploy_bundle(bundle, project, expected_sha=SOURCE_SHA256):
    """Deploy into a new directory or verify an existing one without overwriting it."""
    frozen, cfg = inspect_bundle(bundle, expected_sha)
    project = Path(project)
    if project.is_symlink():
        raise ValueError("Persistent project may not be a symlink")
    if project.exists():
        marker = project / ".source_bundle_sha256"
        if not marker.is_file() or marker.read_text().strip() != expected_sha:
            raise ValueError("Existing project has another source marker; choose a separate work directory")
        for relative, digest in frozen.items():
            path = project / relative
            if path.is_symlink() or not path.is_file() or sha(path) != digest:
                raise ValueError("Existing frozen source mismatch: " + relative)
        return cfg
    project.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".rk2-deploy-", dir=project.parent))
    try:
        with zipfile.ZipFile(bundle) as archive:
            for entry in archive.infolist():
                destination = staging.joinpath(*entry.filename.split("/")[1:])
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as source, destination.open("xb") as target:
                    shutil.copyfileobj(source, target)
        (staging / ".source_bundle_sha256").write_text(expected_sha)
        if project.exists() or project.is_symlink():
            raise FileExistsError("Project appeared while deploying")
        staging.rename(project)
        staging = None
    finally:
        if staging is not None:
            shutil.rmtree(staging)
    return cfg


def planned_commands(python, cfg, install=False, constraints=None, expected_torch=None):
    commands = [
        ("00_gpu", [python, "-c", GPU_CHECK]),
    ]
    if install:
        commands.append(("01_install", [python, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "--no-input", "-c", str(constraints), "-r", "requirements-colab.txt"]))
    commands += [
        ("01_dependencies", [python, "-c", DEPENDENCY_CHECK, expected_torch or "PRESERVE_PREFLIGHT_TORCH"]),
        ("01_task_versions", [python, "-c", TASK_VERSIONS]),
        ("02_cpu_tests", [python, "test_cpu.py"]),
        ("03_prepare", [python, "prepare.py"]),
        ("04_candidates", [python, "preferences.py", "collect"]),
        ("05_rank", [python, "preferences.py", "rank"]),
        ("06_extra_candidates_if_needed", [python, "preferences.py", "collect", "--extra"]),
        ("07_extra_rank_if_needed", [python, "preferences.py", "rank"]),
        ("08_smoke", [python, "train_dpo.py", "--smoke"]),
        ("09_sft_dev", [python, "evaluate.py", "--variant", "sft", "--suite", "dev"]),
    ]
    for trial in cfg["trials"]:
        tid = trial["id"]
        commands += [("10_train_" + tid, [python, "train_dpo.py", "--trial", tid]),
                     ("11_dev_" + tid, [python, "evaluate.py", "--variant", tid, "--suite", "dev"])]
    commands.append(("12_selection", [python, "evaluate.py", "--select"]))
    for suite in ("test", "regression"):
        for variant in ("sft", "dpo"):
            commands.append((f"13_{variant}_{suite}", [python, "evaluate.py", "--variant", variant, "--suite", suite]))
    commands += [("14_final_judge", [python, "evaluate.py", "--judge"]),
                 ("15_report", [python, "report.py"]),
                 ("16_pack", [python, "pack_results.py"])]
    return commands


GPU_CHECK = """import json,sys,platform,torch,importlib.metadata
print(json.dumps({'python':platform.python_version(),'is_venv':sys.prefix!=sys.base_prefix,
 'torch':str(torch.__version__),'torch_distribution':importlib.metadata.version('torch'),'cuda':torch.version.cuda,
 'cuda_available':torch.cuda.is_available(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},ensure_ascii=False),flush=True)
assert torch.cuda.is_available(), 'NVIDIA CUDA GPU and compatible PyTorch must be supplied by the runtime image'
"""
DEPENDENCY_CHECK = """import importlib.metadata,json,sys
expected={'transformers':'4.51.3','trl':'0.17.0','peft':'0.15.2','accelerate':'1.6.0','bitsandbytes':'0.48.2','datasets':'3.5.0'}
actual={name:importlib.metadata.version(name) for name in expected}
print(json.dumps(actual),flush=True)
assert actual==expected, 'Pinned experiment dependencies differ; prepare the environment with --install-deps'
import torch,transformers,trl,peft,accelerate,bitsandbytes,datasets,matplotlib,safetensors
assert str(torch.__version__)==sys.argv[1], 'Image PyTorch changed; do not replace it to fix dependency conflicts'
print('Pinned dependencies imported successfully',flush=True)
"""
TASK_VERSIONS = """import importlib.metadata
names=('torch','transformers','trl','peft','accelerate','bitsandbytes','datasets','tokenizers',
 'safetensors','matplotlib','huggingface-hub','pyarrow','numpy','pandas','fsspec','rich')
print('# Task-scoped public package versions only; not an image inventory; direct_url metadata excluded.')
for name in names:
 print(name+'=='+importlib.metadata.version(name))
"""


class Runner:
    def __init__(self, work, python):
        self.work = Path(work).resolve()
        self.project = self.work / "autoservice_rk2"
        self.backups = self.work / "stage_backups"
        self.python = python
        self.child = None
        self.stop_signal = None
        self.current_stage = None
        self.environment = dict(os.environ)
        self.environment.update(PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false",
                                HF_HUB_DISABLE_TELEMETRY="1",
                                AUTOSERVICE_OUTPUT_DIR=str(self.project / "outputs"))

    def interrupted(self, signum, frame):
        self.stop_signal = signum
        if self.child is not None and self.child.poll() is None:
            self.child.terminate()

    def state(self, status, **extra):
        atomic_json(self.work / "runner_state.json", {"status": status, "stage": self.current_stage,
                    "utc": datetime.now(timezone.utc).isoformat(), "project": str(self.project), **extra})

    def checkpoint(self, stage):
        self.backups.mkdir(parents=True, exist_ok=True)
        archive = self.backups / (stage + ".zip")
        command = [self.python, str(self.project / "checkpoint_backup.py"), "--root", str(self.project),
                   "--output", str(archive), "--stage", stage]
        raw = subprocess.check_output(command, cwd=self.project, env=self.environment, text=True)
        info = json.loads(raw)
        if sha(archive) != info["archive_sha256"]:
            raise RuntimeError("Persistent stage-backup SHA mismatch")
        atomic_json(archive.with_suffix(".zip.json"), info)
        print(f"CHECKPOINT VERIFIED: {archive} SHA256={info['archive_sha256']}", flush=True)
        return info

    def run(self, stage, command):
        if self.stop_signal is not None:
            raise InterruptedError("Stop requested; no next stage will be launched")
        self.current_stage = stage
        self.state("running")
        log = self.project / "outputs/runner_logs" / (stage + ".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        capture = [] if stage in {"00_gpu", "01_task_versions"} else None
        print("RUN:", " ".join(command), flush=True)
        with log.open("a", encoding="utf-8") as stream:
            stream.write("\nCOMMAND: " + " ".join(command) + "\n"); stream.flush()
            self.child = subprocess.Popen(command, cwd=self.project, env=self.environment,
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          text=True, bufsize=1)
            try:
                for line in self.child.stdout:
                    # Do not preserve credentials embedded in dependency URLs.
                    line = re.sub(r"(https?://)[^/\s@]+@", r"\1[redacted]@", line)
                    print(line, end="", flush=True); stream.write(line); stream.flush()
                    if capture is not None:
                        capture.append(line)
                status = self.child.wait()
            finally:
                self.child = None
            os.fsync(stream.fileno())
        if stage == "01_task_versions" and status == 0:
            temporary = self.project / "outputs/pip-freeze.txt.tmp"
            temporary.write_text("".join(capture), encoding="utf-8")
            os.replace(temporary, temporary.with_suffix(""))
        # Completed and failed-stage files are snapshotted only after log closure.
        info = self.checkpoint(stage)
        if status != 0 or self.stop_signal is not None:
            self.state("stopped" if self.stop_signal else "failed", exit_code=status, checkpoint=info)
            raise RuntimeError(f"Stage {stage} stopped with code {status}; files/logs remain on the mounted work directory")
        self.state("stage_completed", checkpoint=info)
        return "".join(capture or [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True, help="Directory on an ALREADY mounted persistent volume")
    parser.add_argument("--source-bundle", type=Path, default=SCRIPT_DIR / "source_bundle.zip")
    parser.add_argument("--python", default=os.environ.get("PYTHON", sys.executable))
    installation = parser.add_mutually_exclusive_group()
    installation.add_argument("--install-deps", action="store_true", help="Install fixed requirements only in a selected venv; preserve image PyTorch")
    installation.add_argument("--skip-install", action="store_true", help="Use an already prepared environment, without pip installation (also the default)")
    parser.add_argument("--expected-torch", help="Agreed image Torch version, e.g. 2.9.1; local CUDA suffix may be omitted")
    parser.add_argument("--plan", action="store_true", help="Print the plan without running or creating anything")
    args = parser.parse_args()
    frozen, cfg = inspect_bundle(args.source_bundle)
    constraints = args.work_dir.resolve() / "pod_constraints.txt"
    commands = planned_commands(args.python, cfg, args.install_deps, constraints)
    if args.plan:
        print(json.dumps({"mode": "plan_only_no_execution", "work_dir": str(args.work_dir.resolve()),
                          "source_bundle_sha256": SOURCE_SHA256, "frozen_files": len(frozen),
                          "commands": [{"stage": s, "argv": c} for s, c in commands]}, ensure_ascii=False, indent=2))
        return 0
    runner = Runner(args.work_dir, args.python)
    runner.work.mkdir(parents=True, exist_ok=True)
    deploy_bundle(args.source_bundle, runner.project)
    print("PERSISTENT PROJECT:", runner.project, flush=True)
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, runner.interrupted)
    runner.current_stage = "00_initial"
    runner.checkpoint("00_initial")
    try:
        gpu_stdout = runner.run("00_gpu", [args.python, "-c", GPU_CHECK])
        preflight = next(json.loads(line) for line in gpu_stdout.splitlines() if line.startswith("{") and "torch_distribution" in line)
        if args.expected_torch:
            actual = preflight["torch"]
            matching = actual == args.expected_torch if "+" in args.expected_torch else actual.split("+")[0] == args.expected_torch
            if not matching:
                raise RuntimeError("Runtime Torch does not match the agreed image version")
        if args.install_deps and not preflight["is_venv"]:
            raise RuntimeError("Refusing to modify base-image packages. Select a venv created with --system-site-packages via PYTHON or --python.")
        # The installed Torch distribution must satisfy this exact constraint;
        # pip is not allowed to choose a newer Torch to resolve other packages.
        constraints.write_text("torch==" + preflight["torch_distribution"] + "\n", encoding="utf-8")
        atomic_json(runner.work / "pod_preflight.json", {"scope": "task_only_no_image_inventory_or_credentials", **preflight})
        commands = planned_commands(args.python, cfg, args.install_deps, constraints, preflight["torch"])
        for stage, command in commands[1:]:
            if stage.endswith("_if_needed"):
                audit_path = runner.project / "outputs/preference_audit.json"
                if json.loads(audit_path.read_text())["ready"]:
                    continue
                stage = stage.removesuffix("_if_needed")
            if stage == "08_smoke":
                audit = json.loads((runner.project / "outputs/preference_audit.json").read_text())
                if not audit.get("ready"):
                    raise RuntimeError("Preference minimum not reached; no DPO trial launched")
            runner.run(stage, command)
        final = runner.project.parent / "autoservice_rk2_results.zip"
        with zipfile.ZipFile(final) as archive:
            if archive.testzip() is not None:
                raise RuntimeError("Final artifact ZIP CRC failed")
        info = {"format": "autoservice_final_artifact_zip_v1", "archive_sha256": sha(final),
                "archive_bytes": final.stat().st_size, "path": str(final)}
        atomic_json(final.with_suffix(".zip.json"), info)
        runner.state("completed", final_archive=info)
        print("FINAL ARTIFACT ZIP VERIFIED:", json.dumps(info, ensure_ascii=False), flush=True)
        return 0
    except Exception as error:
        runner.state("stopped" if runner.stop_signal else "failed", error=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
