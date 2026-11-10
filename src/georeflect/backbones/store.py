from __future__ import annotations

import json
import os
from typing import Dict, Tuple

import numpy as np


# New - 2026-11-09
def save_group(path: str, records: Dict[str, Dict[str, np.ndarray]], meta: dict) -> None:
    # one file per (scene, N, shard); a tuple's arrays are stored under "<tuple name>/<key>"
    assert all("/" not in name for name in records), "tuple names must not contain '/'"
    flat = {f"{name}/{key}": arr for name, rec in records.items() for key, arr in rec.items()}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + ".partial.npz"
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **flat)
    os.replace(tmp, path)


def load_group(path: str) -> Tuple[Dict[str, Dict[str, np.ndarray]], dict]:
    records: Dict[str, Dict[str, np.ndarray]] = {}
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        for key in z.files:
            if key != "meta":
                name, field = key.split("/", 1)
                records.setdefault(name, {})[field] = z[key]
    return records, meta
