from __future__ import annotations

import argparse
import json
import re
import time

from georeflect.data.remote_zip import fetch_members, remote_members


# New - 2026-12-04
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--patterns", nargs="+", required=True, help="regular expressions that a member path must fully match")
    p.add_argument("--out-root", required=True)
    p.add_argument("--max-members", type=int, default=2000)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    t0 = time.time()
    names = sorted(n for n in remote_members(a.url) if any(re.fullmatch(pat, n) for pat in a.patterns))
    assert names, f"no member of {a.url} matches {a.patterns}"
    assert len(names) <= a.max_members, f"{len(names)} members match; raise --max-members if that is intended"
    n_bytes = fetch_members(a.url, names, a.out_root, a.workers)
    print(json.dumps({"url": a.url, "members": len(names), "bytes": n_bytes, "seconds": round(time.time() - t0, 1),
                      "first": names[:5]}), flush=True)


if __name__ == "__main__":
    main()
