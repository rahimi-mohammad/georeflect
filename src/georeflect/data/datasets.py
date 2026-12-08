from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import urllib.request
from dataclasses import dataclass, fields
from typing import Any, Dict, List

from georeflect.data.resample import FootprintConfig
from georeflect.registry import Registry

DATASETS: Registry = Registry("dataset")
# New - 2026-11-30: a generic name, no project name in requests
USER_AGENT = "data-prep"


# New - 2026-11-09
@dataclass(frozen=True)
class PrepareConfig:
    dataset: str
    scenes: List[str]
    url_template: str
    archive_subdirs: Dict[str, str]
    image_width: int
    size_multiple: int
    footprint: FootprintConfig
    # New - 2026-11-12
    dataset_params: Dict[str, Any]

    @classmethod
    def from_json(cls, path: str) -> "PrepareConfig":
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"config keys {sorted(d)} != expected {sorted(names)}"
        d["footprint"] = FootprintConfig(**d["footprint"])
        return cls(**d)


def download(url: str, dst: str, retries: int = 3) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(dst + ".part", "wb") as f:
                expected = int(r.headers.get("Content-Length", -1))
                shutil.copyfileobj(r, f, length=1 << 22)
            got = os.path.getsize(dst + ".part")
            assert expected < 0 or got == expected, f"{url}: got {got} bytes, expected {expected}"
            os.replace(dst + ".part", dst)
            return
        except Exception as e:
            print(f"download {url} attempt {attempt}/{retries} failed: {e}", flush=True)
            time.sleep(5 * attempt)
    raise RuntimeError(f"could not download {url}")


# New - 2026-11-30
def download_in_ranges(url: str, dst: str, n_bytes: int, connections: int, part_bytes: int = 1 << 25, retries: int = 6) -> None:
    from concurrent.futures import ThreadPoolExecutor
    part = dst + ".part"
    with open(part, "wb") as f:
        f.truncate(n_bytes)

    def fetch(start: int) -> None:
        end = min(n_bytes, start + part_bytes) - 1
        for attempt in range(1, retries + 1):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    assert r.status == 206, f"the server ignored the byte range (status {r.status})"
                    data = r.read()
                assert len(data) == end - start + 1, f"got {len(data)} bytes of {end - start + 1}"
                with open(part, "r+b") as f:
                    f.seek(start)
                    f.write(data)
                return
            except Exception as e:
                print(f"bytes {start}-{end} attempt {attempt}/{retries} failed: {e}", flush=True)
                time.sleep(10 * attempt)
        raise RuntimeError(f"could not download bytes {start}-{end} of {url}")

    with ThreadPoolExecutor(connections) as pool:
        list(pool.map(fetch, range(0, n_bytes, part_bytes)))
    os.replace(part, dst)


# New - 2026-11-30
def md5_of(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def extract_7z(archive: str, dst_dir: str) -> None:
    import py7zr
    with py7zr.SevenZipFile(archive) as z:
        need = z.archiveinfo().uncompressed
        free = shutil.disk_usage(dst_dir).free
        if free < 1.05 * need:
            raise RuntimeError(f"{archive} needs {need / 1e9:.1f} GB, {free / 1e9:.1f} GB free in {dst_dir}; "
                               "free space or point --raw-root at a larger disk")
        z.extractall(dst_dir)
