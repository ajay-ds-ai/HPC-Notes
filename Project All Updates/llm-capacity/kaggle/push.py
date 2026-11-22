#!/usr/bin/env python3
"""Upload the code as a private Kaggle dataset and launch one matrix slice as a GPU batch kernel.

    python kaggle/push.py --only E0_repro E1_calib_prefill                # official run
    python kaggle/push.py --matrix configs/smoke.json --only S0_smoke     # harness smoke test
    python kaggle/push.py --status                                        # is it still running?

Then fetch results with kaggle/fetch.py. Uses the Kaggle CLI's configured credentials.
Accelerator NvidiaTeslaT4 = "GPU T4 x2", the same machine as the smoke test.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]           # llm-capacity/
LEGACY = ROOT.parent / "Project Exp 1"                 # smoke-test data used by tests and legacy analysis
DATASET_SLUG = "llm-capacity-code"
KERNEL_SLUG = "llm-capacity-runner"
EXCLUDE = {"__pycache__", ".pytest_cache", "runs", "report"}


def run(cmd: list[str], check=True) -> str:
    print("$", " ".join(cmd))
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = (p.stdout + p.stderr).strip()
    print(out)
    if check and p.returncode:
        sys.exit(f"failed: {' '.join(cmd)}")
    return out


def username() -> str:
    """From the CLI's own config, so it works with kaggle.json or an access token."""
    out = subprocess.run(["kaggle", "config", "view"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.strip().startswith("- username:"):
            return line.split(":", 1)[1].strip()
    sys.exit("could not read the Kaggle username from `kaggle config view`")


def stage_code(tmp: Path) -> Path:
    """A tarball holding llm-capacity/ and the legacy smoke-test folder side by side."""
    stage = tmp / "stage"
    shutil.copytree(ROOT, stage / ROOT.name, ignore=lambda d, names: [n for n in names if n in EXCLUDE])
    shutil.copytree(LEGACY, stage / LEGACY.name, ignore=lambda d, names: [n for n in names if n.endswith(".ipynb")])
    ds = tmp / "dataset"
    ds.mkdir()
    with tarfile.open(ds / "llm-capacity-stage.tar.gz", "w:gz") as t:
        t.add(stage, arcname="stage")
    return ds


def dataset_updated_at(user: str) -> datetime | None:
    out = subprocess.run(["kaggle", "datasets", "list", "--mine", "-s", DATASET_SLUG, "--csv"],
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.startswith(f"{user}/{DATASET_SLUG},"):
            stamp = line.split(",")[3]
            return datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc)
    return None


def wait_for_dataset(user: str, previous: datetime | None, timeout_s: int = 600):
    """A kernel pushed while the dataset is still processing silently drops it (or mounts the old
    version), so block until Kaggle lists a version other than the one that existed before upload.
    (Kaggle stamps a version with its upload-start time, so comparing against our own clock fails.)"""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        ts = dataset_updated_at(user)
        if ts and ts != previous:
            files = subprocess.run(["kaggle", "datasets", "files", f"{user}/{DATASET_SLUG}", "--page-size", "1000"],
                                   capture_output=True, text=True).stdout
            if "capbench" in files or "llm-capacity" in files:
                print(f"dataset ready (version of {ts:%H:%M:%S} UTC)")
                return
        time.sleep(10)
    sys.exit("dataset did not become ready in time; re-run with --skip-dataset once it is")


def push_dataset(user: str, msg: str):
    previous = dataset_updated_at(user)
    with tempfile.TemporaryDirectory() as td:
        ds = stage_code(Path(td))
        meta = {"title": "llm-capacity-code", "id": f"{user}/{DATASET_SLUG}", "licenses": [{"name": "CC0-1.0"}]}
        (ds / "dataset-metadata.json").write_text(json.dumps(meta))
        exists = DATASET_SLUG in run(["kaggle", "datasets", "list", "--mine", "-s", DATASET_SLUG], check=False)
        if exists:
            run(["kaggle", "datasets", "version", "-p", str(ds), "-m", msg])
        else:
            run(["kaggle", "datasets", "create", "-p", str(ds)])  # private unless --public is given
    wait_for_dataset(user, previous)


def push_kernel(user: str, only: list[str], matrix: str, vllm: str, accelerator: str, timeout_s: int | None):
    with tempfile.TemporaryDirectory() as td:
        kd = Path(td)
        src = (ROOT / "kaggle" / "kernel_entry.py").read_text()
        src = src.replace("__ONLY__", " ".join(only)).replace("__MATRIX__", matrix).replace("__VLLM__", vllm)
        (kd / "run.py").write_text(src)
        meta = {
            "id": f"{user}/{KERNEL_SLUG}", "title": KERNEL_SLUG, "code_file": "run.py",
            "language": "python", "kernel_type": "script", "is_private": "true",
            "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true",
            "dataset_sources": [f"{user}/{DATASET_SLUG}"], "competition_sources": [],
            "kernel_sources": [], "model_sources": [],
        }
        (kd / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        cmd = ["kaggle", "kernels", "push", "-p", str(kd)]
        if accelerator != "default":  # "default": let Kaggle pick its default GPU (shorter queue)
            cmd += ["--accelerator", accelerator]
        if timeout_s:
            cmd += ["-t", str(timeout_s)]
        run(cmd)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--matrix", default="configs/experiments.json")
    ap.add_argument("--vllm", default="0.33.0")
    ap.add_argument("--accelerator", default="NvidiaTeslaT4",
                    help="NvidiaTeslaT4 = GPU T4 x2 (official runs); 'default' = Kaggle's default GPU (smoke tests)")
    ap.add_argument("--timeout-s", type=int, help="hard stop for the kernel run")
    ap.add_argument("--skip-dataset", action="store_true", help="code unchanged since last push")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    user = username()
    if a.status:
        run(["kaggle", "kernels", "status", f"{user}/{KERNEL_SLUG}"], check=False)
        return
    if not a.only:
        sys.exit("--only is required (which experiments to run)")
    if not a.skip_dataset:
        push_dataset(user, f"code for {' '.join(a.only)}")
    push_kernel(user, a.only, a.matrix, a.vllm, a.accelerator, a.timeout_s)
    print(f"\nLaunched. Watch: kaggle kernels status {user}/{KERNEL_SLUG}")


if __name__ == "__main__":
    main()
