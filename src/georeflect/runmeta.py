from __future__ import annotations

import datetime
import os
import platform
import subprocess
from typing import Optional

import numpy as np
import torch


# New - 2026-11-09
def code_revision() -> str:
    if os.environ.get("GEOREFLECT_CODE_REV"):
        return os.environ["GEOREFLECT_CODE_REV"]
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty"], cwd=here, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_metadata(config_path: str, config: dict, seed: Optional[int]) -> dict:
    return {
        "config_path": config_path, "config": config, "seed": seed,
        "date": datetime.datetime.now().isoformat(timespec="seconds"), "code_revision": code_revision(),
        "python": platform.python_version(), "numpy": f"{np.__version__}", "torch": f"{torch.__version__}",
        "host": platform.node(),
    }
