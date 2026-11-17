from __future__ import annotations

import argparse
import os
import re
import shlex

from vjob import load_cluster, remote, rsync, ssh

TOOLBOX_FILES = ["download_scannetpp.py", "scene_release.py", "requirements.txt"]


# New - 2026-11-15: the official toolbox runs on a login node; the token stays in a 600 file outside the repo
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--toolbox", required=True, help="local folder with the official download_scannetpp.py")
    p.add_argument("--yml", required=True, help="local download config holding the token, configs/download/*.yml")
    p.add_argument("--raw-subdir", required=True, help="folder under the cluster raw root, e.g. scannetpp")
    a = p.parse_args()
    c = load_cluster()
    for f in TOOLBOX_FILES:
        assert os.path.isfile(os.path.join(a.toolbox, f)), f"no {f} in {a.toolbox}"
    tools, data_root = remote(c, "scannetpp_toolbox"), remote(c, c["raw_dir"], a.raw_subdir)
    with open(a.yml) as f:
        yml = f.read()
    assert re.search(r"^data_root:", yml, re.M), f"{a.yml} has no data_root line"
    yml = re.sub(r"^data_root:.*$", f"data_root: {data_root}", yml, flags=re.M)
    ssh(c, f"mkdir -p {shlex.quote(tools)} {shlex.quote(data_root)}")
    rsync(c, [*(os.path.join(a.toolbox, f) for f in TOOLBOX_FILES), f"{c['ssh_host']}:{tools}/"])
    ssh(c, f"umask 077; cat > {shlex.quote(tools)}/download.yml <<'GEOREFLECT_YML'\n{yml}\nGEOREFLECT_YML\n")
    log = f"{data_root}/download.log"
    r = ssh(c, f"""set -euo pipefail
cd {shlex.quote(tools)}
if pgrep -u "$USER" -f download_scannetpp.py > /dev/null; then echo "a download is already running; log {log}"; exit 0; fi
test -x venv/bin/python || python3 -m venv venv
venv/bin/python -m pip install -q -r requirements.txt
nohup setsid venv/bin/python download_scannetpp.py download.yml > {shlex.quote(log)} 2>&1 < /dev/null &
echo "download started on $(hostname); log {log}; rerun this script to resume after a failure"
""")
    print(r.stdout.strip(), flush=True)


if __name__ == "__main__":
    main()
