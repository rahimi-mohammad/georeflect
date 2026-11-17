from __future__ import annotations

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
    req = urllib.request.Request(url, headers={"User-Agent": "georeflect-data-prep"})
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


def extract_7z(archive: str, dst_dir: str) -> None:
    import py7zr
    with py7zr.SevenZipFile(archive) as z:
        need = z.archiveinfo().uncompressed
        free = shutil.disk_usage(dst_dir).free
        if free < 1.05 * need:
            raise RuntimeError(f"{archive} needs {need / 1e9:.1f} GB, {free / 1e9:.1f} GB free in {dst_dir}; "
                               "free space or point --raw-root at a larger disk")
        z.extractall(dst_dir)
