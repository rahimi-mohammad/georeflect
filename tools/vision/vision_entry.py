from __future__ import annotations

import argparse
import json
import os
import sys


# New - 2026-11-15: same step runner as the Kaggle kernels; {IN} is this run's inputs/, {RAW} the raw-data root
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--raw-root", required=True)
    a = p.parse_args()
    code, out, inputs = (os.path.join(a.run_dir, d) for d in ("code", "out", "inputs"))
    with open(os.path.join(a.run_dir, "job.json")) as f:
        job = json.load(f)
    with open(os.path.join(a.run_dir, "code_revision.txt")) as f:
        rev = f.read().strip()
    steps = [[{**r, "cmd": r["cmd"].replace("{IN}", inputs).replace("{RAW}", a.raw_root)} for r in s] for s in job["steps"]]
    sys.path.insert(0, os.path.join(code, "tools", "kaggle"))
    import kernel_entry
    kernel_entry.main(code, out, {**job, "pip": [], "steps": steps}, rev)
    sys.exit(1 if os.path.exists(os.path.join(out, "FAILED")) else 0)


if __name__ == "__main__":
    main()
