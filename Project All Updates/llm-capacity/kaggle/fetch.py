#!/usr/bin/env python3
"""Download the runner kernel's output and merge it into results/ (never overwriting finished runs).

    python kaggle/fetch.py            # then: python scripts/analyze_runs.py
"""
from __future__ import annotations

import csv
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from push import KERNEL_SLUG, ROOT, username  # noqa: E402

RESULTS = ROOT / "results"


def merge_runlog(src: Path, dst: Path):
    rows = list(csv.DictReader(open(src))) if src.exists() else []
    have = {tuple(r.values()) for r in csv.DictReader(open(dst))} if dst.exists() else set()
    new = [r for r in rows if tuple(r.values()) not in have]
    if not new:
        return 0
    write_header = not dst.exists()
    with open(dst, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(new[0]))
        if write_header:
            w.writeheader()
        w.writerows(new)
    return len(new)


def main():
    user = username()
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        p = subprocess.run(["kaggle", "kernels", "output", f"{user}/{KERNEL_SLUG}", "-p", str(out), "-o"],
                           capture_output=True, text=True)
        print((p.stdout + p.stderr).strip()[-2000:])
        src = out / "results"
        if not src.exists():
            sys.exit("no results/ in kernel output (did the run start? see session.log)")
        added = 0
        for rep in sorted(src.glob("runs/*/*/rep*")):
            dst = RESULTS / rep.relative_to(src)
            if (dst / "levels.csv").exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(rep, dst, dirs_exist_ok=True)
            added += 1
        # Everything else the session wrote (microbenchmarks, profiles, quality checks): copy what is not here yet.
        extra = 0
        for f in sorted(src.rglob("*")):
            rel = f.relative_to(src)
            if not f.is_file() or rel.parts[0] == "runs" or rel.name == "RUNLOG.csv":
                continue
            dst = RESULTS / rel
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)
                extra += 1
        print(f"copied {extra} other result files")
        for f in src.glob("*.txt"):
            shutil.copy2(f, RESULTS / f.name)
        for f in src.glob("nvidia_smi_*.csv"):
            shutil.copy2(f, RESULTS / f.name)
        n = merge_runlog(src / "RUNLOG.csv", RESULTS / "RUNLOG.csv")
        logs = RESULTS / "kaggle_logs"
        logs.mkdir(exist_ok=True)
        if (out / "session.log").exists():
            stamp = sorted(src.glob("nvidia_smi_*.csv"))[-1].stem.split("_", 2)[-1] if list(src.glob("nvidia_smi_*.csv")) else "latest"
            shutil.copy2(out / "session.log", logs / f"session_{stamp}.log")
        print(f"merged {added} new runs, {n} new RUNLOG rows into {RESULTS}")


if __name__ == "__main__":
    main()
