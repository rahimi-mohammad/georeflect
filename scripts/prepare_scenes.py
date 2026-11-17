from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import time

import numpy as np
import pandas as pd

import georeflect.data  # noqa: F401
from georeflect.data.datasets import DATASETS, PrepareConfig
from georeflect.runmeta import run_metadata


# New - 2026-11-09
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--raw-root", required=True)
    p.add_argument("--scenes", nargs="*", default=None, help="subset of the config's scenes")
    p.add_argument("--keep-raw", action="store_true")
    a = p.parse_args()
    cfg = PrepareConfig.from_json(a.config)
    name = os.path.splitext(os.path.basename(a.config))[0]
    out_dir = os.path.join(a.data_root, name)
    scenes = a.scenes or cfg.scenes
    assert set(scenes) <= set(cfg.scenes), f"unknown scenes {sorted(set(scenes) - set(cfg.scenes))}"
    adapter = DATASETS[cfg.dataset]()
    print(json.dumps({"prepare": name, "out_dir": out_dir, "scenes": scenes,
                      **{k: v for k, v in dataclasses.asdict(cfg).items() if k != "scenes"}}, indent=1), flush=True)

    summary_path = os.path.join(out_dir, "scenes_summary.csv")
    rows = {}
    if os.path.exists(summary_path):
        # New - 2026-11-12: scene ids such as 3864514494 must stay text
        rows = {r["scene"]: r for r in pd.read_csv(summary_path, dtype={"scene": str}).to_dict("records")}
    for scene in scenes:
        t0 = time.time()
        # 1. fetch raw data, 2. resample to the backbone resolution, 3. save
        raw = adapter.fetch(scene, a.raw_root, cfg)
        ps = adapter.prepare(raw, scene, cfg)
        ps.save(os.path.join(out_dir, "scenes", f"{scene}.npz"))
        rows[scene] = {"dataset": cfg.dataset, "scene": scene, "n_frames": ps.n_frames,
                       "height": ps.images.shape[1], "width": ps.images.shape[2],
                       "depth_valid_fraction": float(np.mean(ps.gt_depth > 0)),
                       **{k: v for k, v in ps.meta.items() if not isinstance(v, list)},
                       "seconds": round(time.time() - t0, 1)}
        print(pd.DataFrame([rows[scene]]).to_string(index=False), flush=True)
        # New - 2026-11-12
        if adapter.raw_is_temporary and not a.keep_raw:
            shutil.rmtree(raw)
        pd.DataFrame(sorted(rows.values(), key=lambda r: r["scene"])).to_csv(summary_path, index=False)
    with open(os.path.join(out_dir, "prepare_meta.json"), "w") as f:
        json.dump(run_metadata(a.config, dataclasses.asdict(cfg), seed=None), f, indent=1)


if __name__ == "__main__":
    main()
