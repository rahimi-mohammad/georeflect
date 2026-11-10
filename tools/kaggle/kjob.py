from __future__ import annotations

import argparse
import base64
import glob
import json
import os
import subprocess
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CRED_ENV = "GEOREFLECT_KAGGLE_CRED_DIR"

# New - 2026-11-09
MACHINES = {
    "cpu": {"enable_gpu": False},
    "gpu_t4x2": {"enable_gpu": True, "machine_shape": "NvidiaTeslaT4"},
}
BUNDLE_GLOBS = ["src/georeflect/**/*.py", "scripts/*.py", "configs/prepare/*.json", "configs/tuples/*.json",
                "configs/backbone/*.json", "configs/errors/*.json", "tools/kaggle/kernel_entry.py"]

BOOTSTRAP = '''import base64, json, os, sys, zlib
CODE = "/tmp/georeflect_code"
FILES = json.loads({files!r})
for name, blob in FILES.items():
    path = os.path.join(CODE, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(zlib.decompress(base64.b64decode(blob)))
sys.path.insert(0, os.path.join(CODE, "tools", "kaggle"))
import kernel_entry
kernel_entry.main(CODE, "/kaggle/working/out", json.loads({job!r}), {rev!r})
'''


def credentials(account: str):
    cred_dir = os.environ.get(CRED_ENV)
    assert cred_dir, f"set {CRED_ENV} to the folder holding the Kaggle key files"
    with open(os.path.join(ROOT, "configs", "kaggle", "accounts.json")) as f:
        accounts = json.load(f)
    assert account in accounts, f"unknown account '{account}'; known: {sorted(accounts)}"
    with open(os.path.join(cred_dir, accounts[account])) as f:
        c = json.load(f)
    return c["username"], dict(os.environ, KAGGLE_USERNAME=c["username"], KAGGLE_KEY=c["key"])


def code_revision() -> str:
    return subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout.strip()


def bundle() -> dict:
    files = {}
    for pattern in BUNDLE_GLOBS:
        for path in sorted(glob.glob(os.path.join(ROOT, pattern), recursive=True)):
            with open(path, "rb") as f:
                files[os.path.relpath(path, ROOT)] = base64.b64encode(zlib.compress(f.read(), 9)).decode()
    return files


def slug_for(job_path: str) -> str:
    stem = os.path.splitext(os.path.basename(job_path))[0]
    slug = "georeflect-" + stem.replace("_", "-").replace(".", "-")
    assert len(slug) <= 50, f"Kaggle titles are at most 50 characters: {slug}"
    return slug


def load_job(job_path: str) -> dict:
    with open(job_path) as f:
        job = json.load(f)
    required = {"account", "machine", "internet", "pip", "steps"}
    assert required <= set(job) <= required | {"kernel_sources"}, sorted(job)
    return job


def build(job_path: str) -> str:
    job = load_job(job_path)
    account = job["account"]
    user, _ = credentials(account)
    slug, rev = slug_for(job_path), code_revision()
    if rev.endswith("-dirty"):
        print(f"warning: uncommitted changes are bundled ({rev}); the kernel version keeps the exact code", flush=True)
    out = os.path.join(HERE, "build", slug, account)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "kernel.py"), "w") as f:
        f.write(BOOTSTRAP.format(files=json.dumps(bundle()), job=json.dumps(job), rev=rev))
    meta = {"id": f"{user}/{slug}", "title": slug.replace("-", " "), "code_file": "kernel.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_internet": job["internet"], "dataset_sources": [], "competition_sources": [],
            "kernel_sources": [f"{user}/{k}" for k in job.get("kernel_sources", [])], "model_sources": [],
            **MACHINES[job["machine"]]}
    with open(os.path.join(out, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"built {out} for {user}, code {rev}", flush=True)
    return out


def kaggle_cli() -> str:
    local = os.path.join(os.path.dirname(sys.executable), "kaggle")
    return local if os.path.exists(local) else "kaggle"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["build", "push", "status", "output"])
    p.add_argument("--job", required=True, help="path to a configs/kaggle job file")
    a = p.parse_args()
    account = load_job(a.job)["account"]
    user, env = credentials(account)
    slug = slug_for(a.job)
    if a.cmd in ("build", "push"):
        out = build(a.job)
        if a.cmd == "push":
            sys.exit(subprocess.call([kaggle_cli(), "kernels", "push", "-p", out], env=env))
    elif a.cmd == "status":
        sys.exit(subprocess.call([kaggle_cli(), "kernels", "status", f"{user}/{slug}"], env=env))
    else:
        dst = os.path.join(ROOT, "outputs", "kaggle", slug)
        os.makedirs(dst, exist_ok=True)
        sys.exit(subprocess.call([kaggle_cli(), "kernels", "output", f"{user}/{slug}", "-p", dst, "-o"], env=env))


if __name__ == "__main__":
    main()
