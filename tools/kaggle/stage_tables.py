from __future__ import annotations

import argparse
import os
import shutil

from kjob import ROOT, load_job, slug_for


# New - 2026-11-10
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", nargs="+", required=True, help="job files whose downloaded outputs are staged")
    p.add_argument("--subdirs", nargs="+", required=True, help="result folders to copy, e.g. errors evidence")
    p.add_argument("--dir", required=True, help="staging folder; one subfolder per account")
    a = p.parse_args()
    for job_path in a.jobs:
        account, src = load_job(job_path)["account"], os.path.join(ROOT, "outputs", "kaggle", slug_for(job_path), "out")
        for sub in a.subdirs:
            assert os.path.isdir(os.path.join(src, sub)), f"{src}/{sub} missing; run kjob.py output for {job_path} first"
            dst = os.path.join(a.dir, account, sub)
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(os.path.join(src, sub), dst)
            print(f"staged {account}/{sub}", flush=True)


if __name__ == "__main__":
    main()
