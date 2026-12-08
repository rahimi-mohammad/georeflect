from __future__ import annotations

import argparse
import io
import json
import os
import time
import zipfile
from collections import defaultdict

import requests

from georeflect.data.remote_zip import HttpRangeFile, new_session


# New - 2026-12-03
def inspect(session: requests.Session, url: str, timeout: float) -> dict:
    t0 = time.time()
    report: dict = {"url": url}
    try:
        head = session.head(url, timeout=timeout, allow_redirects=True)
    except requests.exceptions.RequestException as e:
        report.update(reachable=False, error=f"{type(e).__name__}: {e}", seconds=round(time.time() - t0, 1))
        return report
    size = int(head.headers.get("Content-Length", 0))
    report.update(reachable=True, status=head.status_code, bytes=size,
                  accept_ranges=head.headers.get("Accept-Ranges"), last_modified=head.headers.get("Last-Modified"))
    if head.status_code != 200 or size == 0 or not url.endswith(".zip"):
        report["seconds"] = round(time.time() - t0, 1)
        return report
    remote = HttpRangeFile(session, url, size, timeout)
    try:
        with zipfile.ZipFile(io.BufferedReader(remote, buffer_size=1 << 16)) as zf:
            infos = zf.infolist()
    except (RuntimeError, zipfile.BadZipFile) as e:
        report.update(listed=False, error=f"{type(e).__name__}: {e}", seconds=round(time.time() - t0, 1))
        return report
    groups: dict[str, dict] = defaultdict(lambda: {"files": 0, "compressed_bytes": 0})
    for info in infos:
        if info.is_dir():
            continue
        g = groups[os.path.dirname(info.filename)]
        g["files"] += 1
        g["compressed_bytes"] += info.compress_size
    report.update(listed=True, members=len(infos), compression_types=sorted({i.compress_type for i in infos}),
                  range_requests=remote.requests_made, by_folder=dict(sorted(groups.items())),
                  seconds=round(time.time() - t0, 1))
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--urls", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--timeout", type=float, default=60.0)
    a = p.parse_args()
    session = new_session()
    reports = []
    for url in a.urls:
        report = inspect(session, url, a.timeout)
        print(json.dumps({k: v for k, v in report.items() if k != "by_folder"}), flush=True)
        reports.append(report)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "reports": reports}, f, indent=1)
    assert any(r["reachable"] for r in reports), "no server reachable from this machine"


if __name__ == "__main__":
    main()
