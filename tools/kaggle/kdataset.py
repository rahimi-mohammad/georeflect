from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

from kjob import credentials, kaggle_cli


# New - 2026-11-10
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--account", required=True)
    p.add_argument("--slug", required=True, help="dataset name on Kaggle, private")
    p.add_argument("--dir", required=True, help="folder whose content becomes the dataset; subfolders are kept")
    p.add_argument("--message", required=True)
    a = p.parse_args()
    user, env = credentials(a.account)
    assert 6 <= len(a.slug) <= 50, "Kaggle dataset names are 6 to 50 characters"
    with open(os.path.join(a.dir, "dataset-metadata.json"), "w") as f:
        json.dump({"title": a.slug.replace("-", " "), "id": f"{user}/{a.slug}", "licenses": [{"name": "unknown"}]}, f, indent=1)
    exists = subprocess.run([kaggle_cli(), "datasets", "status", f"{user}/{a.slug}"], env=env,
                            capture_output=True).returncode == 0
    cmd = ["version", "-p", a.dir, "-m", a.message, "-r", "zip"] if exists else ["create", "-p", a.dir, "-r", "zip"]
    sys.exit(subprocess.call([kaggle_cli(), "datasets", *cmd], env=env))


if __name__ == "__main__":
    main()
