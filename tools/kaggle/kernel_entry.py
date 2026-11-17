from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time


# New - 2026-11-09
def _sh(cmd: str, log_path: str) -> int:
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    with open(log_path, "a") as f:
        f.write(f"$ {cmd}\n{r.stdout}{r.stderr}\n")
    print(f"$ {cmd} -> exit {r.returncode}", flush=True)
    return r.returncode


def main(code_dir: str, out_dir: str, job: dict, code_rev: str) -> None:
    logs = os.path.join(out_dir, "logs")
    os.makedirs(logs, exist_ok=True)
    t0 = time.time()
    summary = {"code_revision": code_rev, "job": job, "start": time.strftime("%Y-%m-%dT%H:%M:%S"), "runs": []}
    setup_log = os.path.join(logs, "setup.log")
    _sh("nvidia-smi || true", setup_log)
    if job["pip"]:
        assert _sh(f"{sys.executable} -m pip install -q " + " ".join(job["pip"]), setup_log) == 0
    _sh(f"{sys.executable} -m pip freeze", os.path.join(logs, "pip_freeze.txt"))
    env0 = dict(os.environ, PYTHONPATH=os.path.join(code_dir, "src"), GEOREFLECT_CODE_REV=code_rev,
                PYTHONUNBUFFERED="1")
    failed = False
    for si, step in enumerate(job["steps"]):
        procs = []
        for ri, run in enumerate(step):
            env = dict(env0)
            if run["gpu"] is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(run["gpu"])
            # New - 2026-11-15: optional per-run variables, e.g. thread counts when runs share the cores
            env.update(run.get("env", {}))
            args = shlex.split(run["cmd"].replace("{OUT}", out_dir))
            cmd = [sys.executable, os.path.join(code_dir, args[0]), *args[1:]]
            log = open(os.path.join(logs, f"step_{si}_run_{ri}.log"), "w")
            print(f"[step {si}] {' '.join(cmd)} (gpu {run['gpu']})", flush=True)
            procs.append((subprocess.Popen(cmd, env=env, cwd=code_dir, stdout=log, stderr=subprocess.STDOUT), log, ri))
        for proc, log, ri in procs:
            rc = proc.wait()
            log.close()
            summary["runs"].append({"step": si, "run": ri, "exit": rc, "seconds": round(time.time() - t0)})
            with open(log.name) as f:
                print(f"[step {si} run {ri}] exit {rc}\n" + "".join(f.readlines()[-30:]), flush=True)
            failed |= rc != 0
        if failed:
            break
    summary["seconds"] = round(time.time() - t0)
    with open(os.path.join(out_dir, "job_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    open(os.path.join(out_dir, "FAILED" if failed else "DONE"), "w").close()
