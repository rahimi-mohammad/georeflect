from __future__ import annotations

import argparse
import base64
import glob
import json
import os
import re
import subprocess
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CRED_ENV = "GEOREFLECT_KAGGLE_CRED_DIR"

# New - 2026-11-09
MACHINES = {
    "cpu": {"enable_gpu": False},
    "gpu_t4x2": {"enable_gpu": True, "machine_shape": "NvidiaTeslaT4"},
}
BUNDLE_GLOBS = ["src/georeflect/**/*.py", "scripts/*.py", "tests/*.py", "configs/prepare/*.json", "configs/tuples/*.json",
                "configs/backbone/*.json", "configs/errors/*.json", "configs/evidence/*.json", "configs/corrections/*.json",
                "configs/pointmap/*.json", "configs/analysis/*.json", "configs/diagnoser/*.json", "configs/pair_maps/*.json",
                "configs/diagnoser_maps/*.json", "configs/diagnoser_trees/*.json", "configs/report/*.json",
                # New - 2026-11-21
                "configs/corrector_inputs/*.json", "configs/trained_correctors/*.json", "configs/gates/*.json",
                "configs/pipelines/*.json", "configs/corrector_examples/*.json",
                # New - 2026-11-22
                "configs/kept_match_evidence/*.json",
                # New - 2026-11-25
                "configs/tracks_of/*.json",
                # New - 2026-11-30
                "configs/extract/*.json",
                "tools/kaggle/kernel_entry.py"]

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
    assert required <= set(job) <= required | {"kernel_sources", "dataset_sources"}, sorted(job)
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
            "enable_internet": job["internet"], "competition_sources": [],
            "dataset_sources": [f"{user}/{d}" for d in job.get("dataset_sources", [])],
            "kernel_sources": [f"{user}/{k}" for k in job.get("kernel_sources", [])], "model_sources": [],
            **MACHINES[job["machine"]]}
    with open(os.path.join(out, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"built {out} for {user}, code {rev}", flush=True)
    return out


def kaggle_cli() -> str:
    local = os.path.join(os.path.dirname(sys.executable), "kaggle")
    return local if os.path.exists(local) else "kaggle"


# New - 2026-11-14
def download(requests, url: str, path: str, attempts: int = 5) -> None:
    part = path + ".part"
    for k in range(attempts):
        try:
            with requests.get(url, stream=True, timeout=300) as r, open(part, "wb") as f:
                r.raise_for_status()
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            os.replace(part, path)
            return
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout,
                requests.exceptions.ChunkedEncodingError) as e:
            print(f"warning: {os.path.basename(path)} attempt {k + 1}/{attempts} failed ({type(e).__name__}); retrying",
                  flush=True)
            time.sleep(10 * (k + 1))
    raise RuntimeError(f"could not download {path} after {attempts} attempts; rerun kjob.py output, complete files are kept")


# New - 2026-11-10
def fetch_output(user: str, slug: str, dst: str, pattern: str, env: dict) -> None:
    # the kaggle CLI fetches only the first page of files and cannot filter; this pages through all of them
    os.environ.update(KAGGLE_USERNAME=env["KAGGLE_USERNAME"], KAGGLE_KEY=env["KAGGLE_KEY"])
    import requests
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    api = KaggleApi()
    api.authenticate()
    token, listed, saved, nbytes = None, 0, 0, 0
    while True:
        req = ApiListKernelSessionOutputRequest()
        req.user_name, req.kernel_slug = user, slug
        if token:
            req.page_token = token
        with api.build_kaggle_client() as client:
            resp = client.kernels.kernels_api_client.list_kernel_session_output(req)
        if token is None and resp.log:
            with open(os.path.join(dst, f"{slug}.log"), "w") as f:
                f.write(resp.log)
        for item in resp.files:
            listed += 1
            if not re.search(pattern, item.file_name):
                continue
            path = os.path.join(dst, item.file_name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            # New - 2026-11-14: complete only once renamed from .part; reruns skip complete files
            if not os.path.exists(path):
                download(requests, item.url, path)
            saved, nbytes = saved + 1, nbytes + os.path.getsize(path)
        token = resp.next_page_token
        if not token:
            break
    print(f"{user}/{slug}: {listed} files listed, {saved} matching '{pattern}' saved to {dst} ({nbytes / 1e6:.1f} MB)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["build", "push", "status", "output"])
    p.add_argument("--job", required=True, help="path to a configs/kaggle job file")
    p.add_argument("--pattern", default=".*", help="output: regex on file paths; only matching files are downloaded")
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
        fetch_output(user, slug, dst, a.pattern, env)


if __name__ == "__main__":
    main()
