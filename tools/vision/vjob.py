from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shlex
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools", "kaggle"))
from kjob import BUNDLE_GLOBS, code_revision  # noqa: E402

CLUSTER = os.path.join(ROOT, "configs", "vision", "cluster.json")
CODE_GLOBS = BUNDLE_GLOBS + ["tools/vision/*.py", "tools/vision/*.sh", "tools/vision/requirements.txt"]
JOB_KEYS = {"resources", "setup_env", "inputs", "steps"}
RESOURCE_KEYS = {"gpus", "cpus_per_gpu", "time"}

SBATCH = """#!/bin/bash
#SBATCH --job-name=georeflect_{job}
#SBATCH --qos={qos}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:{gpus}
#SBATCH --cpus-per-task={cpus}
#SBATCH --time={time}
#SBATCH --output={run}/slurm_%j.log
#SBATCH --container-image={image}
#SBATCH --container-mounts={root}:{root}
{save}
set -euo pipefail
export HF_HOME={root}/{hf_home} PIP_CACHE_DIR={root}/{pip_cache} PYTHONNOUSERSITE=1
{prepare_env}
"{env}/bin/python" "{run}/code/tools/vision/vision_entry.py" --run-dir "{run}" --raw-root "{root}/{raw_dir}"
"""

SUBMIT = """set -euo pipefail
run={run}
mkdir -p "$run/inputs"
deps=""
for i in {inputs}; do
  src={runs}/$i
  test -d "$src" || {{ echo "input $i was never pushed"; exit 4; }}
  test ! -e "$src/out/FAILED" || {{ echo "input $i FAILED; fix it first"; exit 5; }}
  ln -sfn "$src/out" "$run/inputs/$i"
  if [ ! -e "$src/out/DONE" ]; then deps="$deps:$(cat "$src/slurm_job_id")"; fi
done
sbatch --parsable ${{deps:+--dependency=afterok$deps}} "$run/job.sbatch" > "$run/slurm_job_id"
echo "submitted $(cat "$run/slurm_job_id") ${{deps:+after$deps}}"
"""


# New - 2026-11-15
def load_cluster() -> dict:
    with open(CLUSTER) as f:
        return json.load(f)


# New - 2026-11-15
def load_job(path: str) -> dict:
    with open(path) as f:
        job = json.load(f)
    assert set(job) == JOB_KEYS, f"{path}: keys {sorted(job)} != {sorted(JOB_KEYS)}"
    assert set(job["resources"]) == RESOURCE_KEYS, f"{path}: resources {sorted(job['resources'])} != {sorted(RESOURCE_KEYS)}"
    assert job["resources"]["gpus"] >= 1, "every VISION job holds at least one GPU; CPU work gets 14 cores per GPU"
    assert re.fullmatch(r"\d+:\d\d:\d\d|\d+-\d\d:\d\d:\d\d", job["resources"]["time"]), job["resources"]["time"]
    return job


def job_name(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


# New - 2026-11-15
def ssh_base(c: dict) -> list:
    return ["ssh", "-o", f"ControlPath={os.path.expanduser(c['control_path'])}", "-o", "BatchMode=yes", c["ssh_host"]]


def ssh(c: dict, script: str, check: bool = True) -> subprocess.CompletedProcess:
    r = subprocess.run(ssh_base(c) + ["bash -s"], input=script, text=True, capture_output=True)
    if check and r.returncode == 255:
        sys.exit(f"no SSH session to {c['ssh_host']}. Connect WARP, then open one in Terminal (Duo once):\n"
                 f"  ssh -fNM -o ControlPath={c['control_path']} -o ControlPersist=12h {c['ssh_host']}")
    if check and r.returncode != 0:
        sys.exit(f"remote command failed ({r.returncode}):\n{r.stdout}{r.stderr}")
    return r


def rsync(c: dict, args: list) -> None:
    e = " ".join(shlex.quote(x) for x in ssh_base(c)[:-1])
    subprocess.run(["rsync", "-a", "-e", e, *args], check=True)


def remote(c: dict, *parts: str) -> str:
    return "/".join([c["root"], *parts])


# New - 2026-11-15
def build(job_path: str) -> str:
    c, job, name = load_cluster(), load_job(job_path), job_name(job_path)
    rev = code_revision()
    if rev.endswith("-dirty"):
        print(f"warning: uncommitted changes are copied ({rev}); the run folder keeps the exact code", flush=True)
    out = os.path.join(HERE, "build", name)
    shutil.rmtree(out, ignore_errors=True)
    for pattern in CODE_GLOBS:
        for path in sorted(glob.glob(os.path.join(ROOT, pattern), recursive=True)):
            dst = os.path.join(out, "code", os.path.relpath(path, ROOT))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(path, dst)
    r, run = job["resources"], remote(c, c["runs_dir"], name)
    env = remote(c, c["env_dir"])
    if job["setup_env"]:
        image, save = c["image"], f"#SBATCH --container-save={remote(c, c['image_file'])}"
        prepare_env = f'bash "{run}/code/tools/vision/setup_env.sh" "{env}" "{run}/code"'
    else:
        image, save = remote(c, c["image_file"]), ""
        prepare_env = (f'test -x "{env}/bin/python" || {{ echo "no environment at {env}; push the setup job first"; exit 2; }}\n'
                       "export HF_HUB_OFFLINE=1")
    with open(os.path.join(out, "job.sbatch"), "w") as f:
        f.write(SBATCH.format(job=name, qos=c["qos"], gpus=r["gpus"], cpus=r["gpus"] * r["cpus_per_gpu"], time=r["time"],
                              run=run, image=image, root=c["root"], save=save, hf_home=c["hf_home"],
                              pip_cache=c["pip_cache"], prepare_env=prepare_env, env=env, raw_dir=c["raw_dir"]))
    with open(os.path.join(out, "job.json"), "w") as f:
        json.dump(job, f, indent=1)
    with open(os.path.join(out, "code_revision.txt"), "w") as f:
        f.write(rev + "\n")
    print(f"built {out}: {r['gpus']} GPU, {r['gpus'] * r['cpus_per_gpu']} CPU, {r['time']}, inputs {job['inputs']}, code {rev}",
          flush=True)
    return out


# New - 2026-11-15: the remote run folder is never overwritten; dependencies wait on inputs still queued or running
def push(job_path: str) -> None:
    c, job, name = load_cluster(), load_job(job_path), job_name(job_path)
    out, run = build(job_path), remote(c, c["runs_dir"], name)
    ssh(c, f'test ! -e {shlex.quote(run)} || {{ echo "{run} exists (pushed before); inspect it and move it aside to resubmit"; '
           f'exit 3; }}; mkdir -p {shlex.quote(run)}')
    rsync(c, [out + "/", f"{c['ssh_host']}:{run}/"])
    script = SUBMIT.format(run=shlex.quote(run), runs=shlex.quote(remote(c, c["runs_dir"])),
                           inputs=" ".join(shlex.quote(i) for i in job["inputs"]))
    print(ssh(c, script).stdout.strip(), flush=True)


# New - 2026-11-15
def status(job_path: str) -> None:
    c, name = load_cluster(), job_name(job_path)
    run = shlex.quote(remote(c, c["runs_dir"], name))
    r = ssh(c, f"""test -e {run}/slurm_job_id || {{ echo "{name}: not pushed"; exit 0; }}
id=$(cat {run}/slurm_job_id)
marker=running_or_queued; test -e {run}/out/DONE && marker=DONE; test -e {run}/out/FAILED && marker=FAILED
echo "{name}: slurm $id, $marker"
sacct -j "$id" -X -n --format=JobID,State,Elapsed,Start,NodeList 2>/dev/null || true""")
    print(r.stdout.strip(), flush=True)


# New - 2026-11-15
def output(job_path: str, pattern: str) -> None:
    c, name = load_cluster(), job_name(job_path)
    run = remote(c, c["runs_dir"], name)
    listing = ssh(c, f"cd {shlex.quote(run)} && find out -type f | sort; ls slurm_*.log 2>/dev/null || true")
    files = [p for p in listing.stdout.split() if p.startswith("slurm_") or re.search(pattern, p)]
    dst = os.path.join(ROOT, "outputs", "vision", name)
    os.makedirs(dst, exist_ok=True)
    lst = os.path.join(dst, ".files_from")
    with open(lst, "w") as f:
        f.write("\n".join(files) + "\n")
    rsync(c, ["--files-from", lst, f"{c['ssh_host']}:{run}/", dst + "/"])
    os.remove(lst)
    print(f"{name}: {len(files)} files matching '{pattern}' copied to {dst}", flush=True)


# New - 2026-11-15: tables made elsewhere (e.g. on Kaggle) become an input other jobs can name
def upload(name: str, src: str) -> None:
    c = load_cluster()
    assert os.path.isdir(src), f"no folder {src}"
    run = remote(c, c["runs_dir"], name)
    ssh(c, f'test ! -e {shlex.quote(run)} || {{ echo "{run} exists; pick another name"; exit 3; }}; mkdir -p {shlex.quote(run)}/out')
    rsync(c, [src.rstrip("/") + "/", f"{c['ssh_host']}:{run}/out/"])
    ssh(c, f"touch {shlex.quote(run)}/out/DONE")
    print(f"uploaded {src} as input '{name}'", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["build", "push", "status", "output", "upload"])
    p.add_argument("--job", help="configs/vision/<job>.json")
    p.add_argument("--pattern", default=r"\.(csv|json|log|txt)$", help="output: regex on paths under out/")
    p.add_argument("--name", help="upload: input name on the cluster")
    p.add_argument("--src", help="upload: local folder")
    a = p.parse_args()
    if a.cmd == "upload":
        assert a.name and a.src, "upload needs --name and --src"
        return upload(a.name, a.src)
    assert a.job, f"{a.cmd} needs --job"
    {"build": build, "push": push, "status": status}.get(a.cmd, lambda j: output(j, a.pattern))(a.job)


if __name__ == "__main__":
    main()
