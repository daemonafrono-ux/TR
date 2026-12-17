"""Publish completed 010 tests to the live comparison and the local results archive."""

import argparse
import csv
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys

from batch010_extended_report import summarize
from run_data_v2_comparison import ROOT


def merge_runs(path, rows):
    """Keep historical A/C records intact and append each new method/seed once."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        old = list(csv.DictReader(stream))
    known = {(r["method"], int(r["seed"])): r["run_dir"] for r in old}
    if len(old) != len(known):
        raise ValueError("Duplicate method/seed in the original 010 archive")
    extra = []
    for r in rows:
        key = (r["method"], r["seed"])
        if key in known:
            if Path(known[key]).resolve() != Path(r["run_dir"]).resolve():
                raise ValueError(f"Conflicting 010 run paths for {key}")
            continue
        known[key] = r["run_dir"]
        extra.append(r)
    if extra:
        keys = list(dict.fromkeys(k for row in old + extra for k in row))
        tmp = path.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
            writer.writeheader()
            writer.writerows(old + extra)
        tmp.replace(path)
    return len(known)


def publish(src, folder):
    tmp = folder / ("." + src.name + ".tmp")
    if src.suffix == ".csv":
        tmp.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))
    else:
        shutil.copyfile(src, tmp)
    tmp.replace(folder / src.name)


def refresh(parent, archive, excel_python):
    output = parent / "A_comparison"
    output.mkdir(exist_ok=True)
    # One lock for both GPUs covers table rendering and atomic archive updates.
    with (output / ".publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        s = summarize(parent)
        target = archive / "A_comparison"
        target.mkdir(parents=True, exist_ok=True)
        for file in ("per_seed.csv", "comparison.md", "summary.json"):
            publish(output / file, target)
        if (archive / "all_runs.csv").is_file():
            print("Unique 010 tests including C:", merge_runs(archive / "all_runs.csv", s["runs"]))
        print(f"010 A and LSTM: {s['completed_runs']}/{s['expected_runs']} complete, "
              f"{s['pending_runs']} pending, {s['failed_runs']} failed")
        if (parent / "010_results.xlsx").is_file():
            subprocess.run([excel_python, "-B", str(ROOT / "batch010_extended_excel.py"), str(parent)],
                           check=True, timeout=120)
            publish(output / "010_results.xlsx", target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--excel-python", default=os.environ.get("TR_EXCEL_PYTHON", sys.executable))
    args = parser.parse_args()
    refresh(args.parent.absolute(), ROOT / "results" / args.parent.name, args.excel_python)
