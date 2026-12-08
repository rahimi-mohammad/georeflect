from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import map_coordinates

from georeflect.data.usegeo import (CORRECTION_GLOB, DN_ROUNDING, INTRINSICS, OBSERVATION_DIR, OBSERVATION_SUFFIX, ROTATIONS,
                                    TIE_POINTS_FILE, SceneFiles, UseGeoParams, correction_agreement, find_scene_folder,
                                    fit_correction_map, project_photogrammetric)
from georeflect.runmeta import run_metadata


# New - 2026-12-02
def tie_point_table(files: SceneFiles, scene: str, n_images: int, rng: np.random.Generator) -> pd.DataFrame:
    # reprojection of the adjusted tie points into the observing images, per rotation convention
    tp = np.loadtxt(os.path.join(files.folder, TIE_POINTS_FILE), comments="#")
    xyz = dict(zip(tp[:, 0].astype(np.int64), tp[:, 1:4]))
    stems = rng.choice(files.stems, size=min(n_images, len(files.stems)), replace=False)
    rows = []
    for rotation in ROTATIONS.names():
        err, radius = [], []
        for stem in stems:
            obs = np.loadtxt(os.path.join(files.folder, OBSERVATION_DIR, stem + OBSERVATION_SUFFIX), comments="#", ndmin=2)
            keep = np.array([int(i) in xyz for i in obs[:, 0]])
            if not keep.any():
                continue
            X = np.stack([xyz[int(i)] for i in obs[keep, 0]])
            o = files.orientations[stem]
            pred = project_photogrammetric(X, o, rotation)
            err.append(np.linalg.norm(pred - obs[keep, 1:3], axis=1))
            radius.append(np.linalg.norm(obs[keep, 1:3] - o.interior[1:], axis=1))
        e, r = np.concatenate(err), np.concatenate(radius)
        inner = r < np.median(r)
        rows.append({"scene": scene, "rotation": rotation, "images": len(err), "observations": len(e),
                     "median_px": np.median(e), "p90_px": np.percentile(e, 90),
                     "median_px_inner_half": np.median(e[inner]), "median_px_outer_half": np.median(e[~inner])})
    return pd.DataFrame(rows)


def correction_table(files: SceneFiles, scene: str, hw: Tuple[int, int]) -> pd.DataFrame:
    path = sorted(glob.glob(os.path.join(glob.escape(files.folder), CORRECTION_GLOB)))[0]
    dn = np.asarray(Image.open(path))
    rows = []
    for rounding in DN_ROUNDING.names():
        fitted, _ = fit_correction_map(dn, rounding)
        rows.append({"scene": scene, "source": f"fit_{rounding}", "rounding": rounding, "fx": fitted[0], "fy": fitted[1],
                     "cx": fitted[2], "cy": fitted[3], **correction_agreement(dn, fitted, rounding)})
    o = files.orientations[files.stems[0]]
    for name in INTRINSICS.names():
        params = INTRINSICS[name](files.folder, o, hw)
        for rounding in DN_ROUNDING.names():
            rows.append({"scene": scene, "source": name, "rounding": rounding, "fx": params[0], "fy": params[1],
                         "cx": params[2], "cy": params[3], **correction_agreement(dn, params, rounding)})
    return pd.DataFrame(rows)


def neighbour_pairs(files: SceneFiles, max_baseline_m: float, n_pairs: int, rng: np.random.Generator) -> List[Tuple[str, str, float]]:
    # consecutive images of one strip
    c = np.stack([files.orientations[s].centre for s in files.stems])
    step = np.linalg.norm(np.diff(c, axis=0), axis=1)
    cand = [(files.stems[k], files.stems[k + 1], float(step[k])) for k in np.flatnonzero((step > 1.0) & (step <= max_baseline_m))]
    return [cand[k] for k in sorted(rng.choice(len(cand), size=min(n_pairs, len(cand)), replace=False))]


def residual_shift(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    # translation (dx, dy) in pixels that best aligns b to a, by phase correlation over the pixels valid in both
    m = np.isfinite(a) & np.isfinite(b)
    a = np.where(m, a - np.nanmean(a[m]), 0.0)
    b = np.where(m, b - np.nanmean(b[m]), 0.0)
    F = np.fft.fft2(a) * np.conj(np.fft.fft2(b))
    r = np.fft.ifft2(F / np.maximum(np.abs(F), 1e-12)).real
    peak = np.array(np.unravel_index(np.argmax(r), r.shape))
    sub = []
    for axis, n in enumerate(r.shape):
        lo, hi = peak.copy(), peak.copy()
        lo[axis], hi[axis] = (peak[axis] - 1) % n, (peak[axis] + 1) % n
        y0, y1, y2 = r[tuple(lo)], r[tuple(peak)], r[tuple(hi)]
        d = y0 - 2 * y1 + y2
        sub.append(peak[axis] + (0.5 * (y0 - y2) / d if d != 0 else 0.0))
    dy, dx = [s - n if s > n / 2 else s for s, n in zip(sub, r.shape)]
    return float(dx), float(dy)


def warp_pair(files: SceneFiles, a: str, b: str, p: UseGeoParams, hw: Tuple[int, int], gray: Dict[str, np.ndarray],
              stride: int) -> Dict[str, float]:
    # view a's depth carried into view b: depth agreement with b's depth and photometric agreement of b's image
    pa, za, Ta = files.view(a, p, hw)
    pb, zb, Tb = files.view(b, p, hw)
    H, W = hw
    v, u = np.mgrid[0:H:stride, 0:W:stride]
    z = za[v, u].astype(np.float64)
    ok = z > 0
    X = np.stack([(u + 0.5 - pa[2]) / pa[0] * z, (v + 0.5 - pa[3]) / pa[1] * z, z], -1)[ok]
    T = Tb @ np.linalg.inv(Ta)
    Y = X @ T[:3, :3].T + T[:3, 3]
    ub = pb[0] * Y[:, 0] / Y[:, 2] + pb[2] - 0.5
    vb = pb[1] * Y[:, 1] / Y[:, 2] + pb[3] - 0.5
    inb = (Y[:, 2] > 0) & (ub >= 0) & (ub <= W - 1) & (vb >= 0) & (vb <= H - 1)
    zb_at = np.zeros(len(Y))
    zb_at[inb] = zb[np.rint(vb[inb]).astype(np.int64), np.rint(ub[inb]).astype(np.int64)]
    both = inb & (zb_at > 0)
    rel = np.abs(Y[both, 2] / zb_at[both] - 1)
    flat = np.full(v.size, np.nan)
    flat[np.flatnonzero(ok.ravel())[inb]] = map_coordinates(gray[b], [vb[inb], ub[inb]], order=1)
    warped = flat.reshape(v.shape)
    ga = gray[a][v, u]
    m = np.isfinite(warped)
    x, y = ga[m] - ga[m].mean(), warped[m] - warped[m].mean()
    dx, dy = residual_shift(np.where(m, ga, np.nan), warped)
    return {"covisible_share": float(both.mean()), "depth_rel_median": float(np.median(rel)),
            "depth_within_1pct": float(np.mean(rel < 0.01)), "ncc": float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum())),
            "shift_x_px": dx * stride, "shift_y_px": dy * stride}


def cross_view_table(files: SceneFiles, scene: str, hw: Tuple[int, int], pairs: List[Tuple[str, str, float]], rotation: str,
                     stride: int) -> pd.DataFrame:
    gray = {s: np.asarray(Image.fromarray(files.image(s)).convert("L"), dtype=np.float64) for pair in pairs for s in pair[:2]}
    rows = []
    for a, b, baseline in pairs:
        x, y = gray[a] - gray[a].mean(), gray[b] - gray[b].mean()
        unwarped = float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))
        for intrinsics in INTRINSICS.names():
            for depth_kind in ("range", "z"):
                p = UseGeoParams(intrinsics, depth_kind, rotation)
                rows.append({"scene": scene, "a": a, "b": b, "baseline_m": baseline, "intrinsics": intrinsics,
                             "depth_kind": depth_kind, "rotation": rotation, "ncc_unwarped": unwarped,
                             **warp_pair(files, a, b, p, hw, gray, stride)})
        print(f"  {scene} {a} -> {b}: done", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw-root", required=True)
    p.add_argument("--scenes", nargs="+", default=["dataset_1", "dataset_2", "dataset_3"])
    p.add_argument("--out-root", required=True)
    p.add_argument("--tie-images", type=int, default=30)
    p.add_argument("--pairs", type=int, default=20)
    p.add_argument("--max-baseline-m", type=float, default=40.0)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--rotation", default="omega_phi_kappa", choices=ROTATIONS.names())
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    os.makedirs(a.out_root, exist_ok=True)
    tables: Dict[str, List[pd.DataFrame]] = {"tie_points": [], "correction": [], "cross_view_pairs": []}
    for scene in a.scenes:
        rng = np.random.default_rng(a.seed)
        files = SceneFiles(find_scene_folder(a.raw_root, scene))
        hw = files.raw_depth(files.stems[0]).shape
        print(f"{scene}: {len(files.stems)} images, depth maps {hw}, missing {files.missing}", flush=True)
        # 1. pose convention, 2. intrinsics against the correction file, 3. both against the other views
        tables["tie_points"].append(tie_point_table(files, scene, a.tie_images, rng))
        tables["correction"].append(correction_table(files, scene, hw))
        tables["cross_view_pairs"].append(cross_view_table(files, scene, hw, neighbour_pairs(files, a.max_baseline_m, a.pairs, rng),
                                                           a.rotation, a.stride))
    out = {k: pd.concat(v, ignore_index=True) for k, v in tables.items()}
    out["cross_view_summary"] = (out["cross_view_pairs"].groupby(["scene", "intrinsics", "depth_kind"])
                                 [["covisible_share", "depth_rel_median", "depth_within_1pct", "ncc", "ncc_unwarped",
                                   "shift_x_px", "shift_y_px"]].median().reset_index())
    pd.set_option("display.width", 250)
    for name, df in out.items():
        df.to_csv(os.path.join(a.out_root, f"{name}.csv"), index=False)
        if name != "cross_view_pairs":
            print(f"\n{name}\n{df.round(4).to_string(index=False)}", flush=True)
    with open(os.path.join(a.out_root, "check_meta.json"), "w") as f:
        json.dump(run_metadata("", vars(a), seed=a.seed), f, indent=1)


if __name__ == "__main__":
    main()
