from __future__ import annotations

import argparse
import json
import os
import zlib
from typing import Dict

import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

from georeflect.data.locate import TEXT_COLUMNS, config_name, find_files, scene_paths
from georeflect.data.scene import PreparedScene
from georeflect.data.tuples import TuplesConfig
from georeflect.runmeta import run_metadata


# New - 2026-12-04: view i's reference depth carried into view j with the reference poses, against j's reference depth and image
def carry(scene: PreparedScene, i: int, j: int) -> Dict[str, float]:
    H, W = scene.gt_depth.shape[1:]
    v, u = np.nonzero(scene.gt_depth[i] > 0)
    z = scene.gt_depth[i][v, u].astype(np.float64)
    Ki, Kj = scene.K[i].astype(np.float64), scene.K[j].astype(np.float64)
    X = np.stack([(u - Ki[0, 2]) / Ki[0, 0] * z, (v - Ki[1, 2]) / Ki[1, 1] * z, z], -1)
    T = scene.gt_T[j].astype(np.float64) @ np.linalg.inv(scene.gt_T[i].astype(np.float64))
    Y = X @ T[:3, :3].T + T[:3, 3]
    uj = Kj[0, 0] * Y[:, 0] / Y[:, 2] + Kj[0, 2]
    vj = Kj[1, 1] * Y[:, 1] / Y[:, 2] + Kj[1, 2]
    inb = (Y[:, 2] > 0) & (uj >= 0) & (uj <= W - 1) & (vj >= 0) & (vj <= H - 1)
    zj = np.zeros(len(Y))
    zj[inb] = scene.gt_depth[j][np.rint(vj[inb]).astype(np.int64), np.rint(uj[inb]).astype(np.int64)]
    both = inb & (zj > 0)
    if both.sum() < 50:
        return {"carried_points": int(both.sum())}
    r = Y[both, 2] / zj[both] - 1
    gray = lambda k: scene.images[k].astype(np.float64).mean(-1)  # noqa: E731
    a = gray(i)[v[both], u[both]]
    b = map_coordinates(gray(j), [vj[both], uj[both]], order=1)
    a, b = a - a.mean(), b - b.mean()
    return {"carried_points": int(both.sum()), "depth_rel_median": float(np.median(np.abs(r))),
            "depth_rel_signed_median": float(np.median(r)), "within_1pct": float(np.mean(np.abs(r) < 0.01)),
            "within_2pct": float(np.mean(np.abs(r) < 0.02)), "within_5pct": float(np.mean(np.abs(r) < 0.05)),
            "ncc_warped": float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tuples", required=True, help="tuple config: names the prepared data and its pair tables")
    p.add_argument("--data-roots", nargs="+", required=True)
    p.add_argument("--out-root", required=True)
    p.add_argument("--pairs-per-scene", type=int, default=10)
    p.add_argument("--min-overlap", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    tcfg = TuplesConfig.from_json(a.tuples)
    scenes = scene_paths(a.data_roots, tcfg.prepared)
    rows = []
    for name in sorted(scenes):
        tables = find_files(a.data_roots, tcfg.prepared, tcfg.overlap.dirname(), f"{name}.csv")
        assert tables, f"no pair table for {name}; build the tuples first"
        pairs = pd.read_csv(tables[0], dtype=TEXT_COLUMNS)
        pairs = pairs[pairs.overlap >= a.min_overlap]
        rng = np.random.default_rng([a.seed, zlib.crc32(name.encode())])
        pick = pairs.iloc[np.sort(rng.choice(len(pairs), size=min(a.pairs_per_scene, len(pairs)), replace=False))]
        scene = PreparedScene.load(scenes[name])
        for r in pick.itertuples():
            rows.append({"dataset": scene.dataset, "scene": name, "view_i": r.view_i, "view_j": r.view_j,
                         "overlap": r.overlap, "baseline_over_median_depth": r.baseline_over_median_depth,
                         **carry(scene, int(r.view_i), int(r.view_j))})
        print(f"{name}: {len(pick)} pairs", flush=True)
    out = os.path.join(a.out_root, tcfg.prepared)
    os.makedirs(out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "reference_agreement_pairs.csv"), index=False)
    cols = ["depth_rel_median", "depth_rel_signed_median", "within_1pct", "within_2pct", "within_5pct", "ncc_warped"]
    by_scene = df.groupby("scene")[cols].median().reset_index()
    by_scene.to_csv(os.path.join(out, "reference_agreement_scenes.csv"), index=False)
    summary = {"prepared": tcfg.prepared, "pairs": len(df), "scenes": len(by_scene),
               **{f"median_of_{c}": float(df[c].median()) for c in cols},
               "worst_scenes_by_depth_rel": by_scene.nlargest(5, "depth_rel_median")[["scene", "depth_rel_median"]].to_dict("records")}
    with open(os.path.join(out, "reference_agreement_summary.json"), "w") as f:
        json.dump({**summary, "meta": run_metadata(a.tuples, vars(a), a.seed)}, f, indent=1)
    print(json.dumps(summary, indent=1), flush=True)
    print(by_scene.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
