from __future__ import annotations

import argparse
import json
import time

import georeflect.data  # noqa: F401
from georeflect.data.datasets import DATASETS, PrepareConfig


# New - 2026-12-05: raw data that several scenes share, fetched once before scripts/prepare_scenes.py with the same --raw-root
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="prepare config")
    p.add_argument("--raw-root", required=True)
    p.add_argument("--scenes", nargs="*", default=None, help="subset of the config's scenes")
    a = p.parse_args()
    cfg = PrepareConfig.from_json(a.config)
    scenes = a.scenes or cfg.scenes
    assert set(scenes) <= set(cfg.scenes), f"unknown scenes {sorted(set(scenes) - set(cfg.scenes))}"
    adapter = DATASETS[cfg.dataset]()
    assert hasattr(adapter, "fetch_shared"), \
        f"dataset '{cfg.dataset}' fetches all its raw data per scene; run scripts/prepare_scenes.py directly"
    print(json.dumps({"fetch_shared": cfg.dataset, "raw_root": a.raw_root, "scenes": scenes,
                      "dataset_params": cfg.dataset_params}, indent=1), flush=True)
    t0 = time.time()
    adapter.fetch_shared(scenes, a.raw_root, cfg)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
