from __future__ import annotations

import glob
import os
from typing import Dict, List

import pandas as pd

# New - 2026-11-12
TEXT_COLUMNS = {"dataset": str, "scene": str, "tuple_name": str, "frame_names": str}


# New - 2026-11-10
def find_files(roots: List[str], *parts: str) -> List[str]:
    return sorted({p for r in roots for p in glob.glob(os.path.join(r, "**", *parts), recursive=True)})


def scene_paths(roots: List[str], prepared: str) -> Dict[str, str]:
    paths: Dict[str, str] = {}
    for p in find_files(roots, prepared, "scenes", "*.npz"):
        paths.setdefault(os.path.splitext(os.path.basename(p))[0], p)
    assert paths, f"no '{prepared}/scenes/*.npz' under {roots}"
    return paths


def load_manifest(roots: List[str], prepared: str, tuples: str) -> pd.DataFrame:
    files = find_files(roots, prepared, "tuples", f"{tuples}.csv")
    assert files, f"no tuple manifest '{prepared}/tuples/{tuples}.csv' under {roots}"
    # New - 2026-11-12: scene ids such as 3864514494 must stay text
    m = pd.concat([pd.read_csv(f, dtype=TEXT_COLUMNS) for f in files]).drop_duplicates("tuple_name")
    return m.sort_values(["scene", "n_views", "tuple_name"]).reset_index(drop=True)


def config_name(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]
