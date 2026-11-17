from __future__ import annotations

import dataclasses
import itertools
import json
from dataclasses import dataclass, field, fields
from typing import Callable, Dict, List, Optional, Set, Tuple, Type, TypeVar

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from georeflect.estimates import ESTIMATE_INTRINSICS, InitialEstimate
from georeflect.geometry import backproject, pixel_grid, relative_pose, reproject
from georeflect.registry import Registry
from georeflect.sampling import sample_depth


# New - 2026-11-09
@dataclass(frozen=True)
class EvidenceConfig:
    backbone: str
    intrinsics: str
    tau_vis: float
    min_matches: int
    reproj_inlier_px: float
    ransac_method: str
    ransac_threshold_px: float
    ransac_confidence: float
    min_parallax_deg: float
    vis_depth_rel_tol: float
    reference_depth_rel_tol: float
    seed: int
    # New - 2026-11-12: groups computed after the six fixed ones, in this order, each from group_params[name]
    extra_groups: List[str]
    group_params: dict

    # New - 2026-11-12
    def __post_init__(self):
        unknown = [g for g in self.extra_groups if g not in EVIDENCE_GROUPS]
        assert not unknown, f"unknown evidence groups {unknown}; known: {EVIDENCE_GROUPS.names()}"
        assert len(set(self.extra_groups)) == len(self.extra_groups), f"repeated evidence group in {self.extra_groups}"
        assert set(self.group_params) == set(self.extra_groups), \
            f"group_params keys {sorted(self.group_params)} != extra_groups {sorted(self.extra_groups)}"

    @classmethod
    def from_json(cls, path: str) -> "EvidenceConfig":
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"config keys {sorted(d)} != expected {sorted(names)}"
        return cls(**d)


# robust estimators for the essential matrix; the USAC variants refine the winning model on its inliers
RANSAC_METHODS = {"usac_accurate": cv2.USAC_ACCURATE, "usac_magsac": cv2.USAC_MAGSAC, "ransac": cv2.RANSAC}


@dataclass
class MatchGeometry:
    # relative pose of a pair estimated from its matches alone, never from D or T
    R: np.ndarray
    t: np.ndarray
    inliers: np.ndarray
    sampson_px: np.ndarray
    parallax_deg: float


def _angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


def _dir_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(a @ b / (na * nb), -1.0, 1.0))))


def _normalized(uv: np.ndarray, K: np.ndarray) -> np.ndarray:
    return (np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T)[:, :2]


def _sampson(E: np.ndarray, x_i: np.ndarray, x_j: np.ndarray) -> np.ndarray:
    a, b = np.c_[x_i, np.ones(len(x_i))], np.c_[x_j, np.ones(len(x_j))]
    Ea, Etb = a @ E.T, b @ E
    num = np.sum(b * Ea, 1) ** 2
    den = Ea[:, 0] ** 2 + Ea[:, 1] ** 2 + Etb[:, 0] ** 2 + Etb[:, 1] ** 2
    return np.sqrt(num / np.maximum(den, 1e-30))


def match_geometry(uv_i: np.ndarray, uv_j: np.ndarray, K_i: np.ndarray, K_j: np.ndarray,
                   cfg: EvidenceConfig) -> Optional[MatchGeometry]:
    if len(uv_i) < cfg.min_matches:
        return None
    x_i, x_j = _normalized(uv_i, K_i), _normalized(uv_j, K_j)
    f = float(np.mean([K_i[0, 0], K_i[1, 1], K_j[0, 0], K_j[1, 1]]))
    cv2.setRNGSeed(cfg.seed)
    E, mask = cv2.findEssentialMat(x_i, x_j, np.eye(3), method=RANSAC_METHODS[cfg.ransac_method], prob=cfg.ransac_confidence,
                                   threshold=cfg.ransac_threshold_px / f)
    if E is None or mask is None:
        return None
    best = None
    for Ec in E.reshape(-1, 3, 3):
        n, R, t, m = cv2.recoverPose(Ec, x_i, x_j, np.eye(3), mask=mask.copy())
        if best is None or n > best[0]:
            best = (n, Ec, R, t.ravel(), m.ravel() > 0)
    n, Ec, R, t, inl = best
    if n < cfg.min_matches:
        return None
    ri = np.c_[x_i[inl], np.ones(inl.sum())] @ R.T
    rj = np.c_[x_j[inl], np.ones(inl.sum())]
    cos = np.sum(ri * rj, 1) / (np.linalg.norm(ri, axis=1) * np.linalg.norm(rj, axis=1))
    parallax = float(np.degrees(np.median(np.arccos(np.clip(cos, -1, 1)))))
    return MatchGeometry(R, t, inl, _sampson(Ec, x_i, x_j) * f, parallax)


# New - 2026-11-12
def _reproject_np(uv_a: np.ndarray, d_a: np.ndarray, K_a: np.ndarray, K_b: np.ndarray, T_ab: np.ndarray
                  ) -> Tuple[np.ndarray, np.ndarray]:
    p, z = reproject(*(torch.from_numpy(np.asarray(x, np.float64)) for x in (uv_a, d_a, K_a, K_b, T_ab)))
    return p.numpy(), z.numpy()


# New - 2026-11-12
def _carry(uv_a: np.ndarray, d_a: np.ndarray, D_b: np.ndarray, K_a: np.ndarray, K_b: np.ndarray, T_ab: np.ndarray
           ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # pixels (P, 2) of a at depths (P,) moved into b: pixels and depths in b, inside b's image, D_b there (NaN outside)
    H, W = D_b.shape
    p, z = _reproject_np(uv_a, d_a, K_a, K_b, T_ab)
    inside = (z > 0) & (p[:, 0] >= 0) & (p[:, 0] <= W - 1) & (p[:, 1] >= 0) & (p[:, 1] <= H - 1)
    return p, z, inside, np.where(inside, sample_depth(D_b, np.where(inside[:, None], p, 0.0)), np.nan)


# New - 2026-11-12
def _reproj_and_vis(uv_a, uv_b, D_a, D_b, K_a, K_b, T_ab, tol) -> Tuple[np.ndarray, np.ndarray]:
    d = sample_depth(D_a, uv_a)
    ok = np.isfinite(d)
    p, z, inside, d_b = _carry(uv_a[ok], d[ok], D_b, K_a, K_b, T_ab)
    err = np.linalg.norm(p - uv_b[ok], axis=1)
    occluded = inside & np.isfinite(d_b) & (z > (1 + tol) * np.nan_to_num(d_b, nan=np.inf))
    return err, ~inside | occluded


# New - 2026-11-12
def _triangulate(x_i: np.ndarray, x_j: np.ndarray, R: np.ndarray, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # normalized matches (M, 2) and a pose i -> j: the points in camera i (M, 3) and their depths in camera j (M,)
    P_i = np.hstack([np.eye(3), np.zeros((3, 1))])
    X = cv2.triangulatePoints(P_i, np.hstack([R, t[:, None]]), x_i.T.astype(np.float64), x_j.T.astype(np.float64))
    X = (X[:3] / X[3]).T
    return X, (X @ R.T + t)[:, 2]


# New - 2026-11-12
def _triangulated_depth_log_ratio(uv_i, uv_j, D_i, D_j, K_i, K_j, T_ij) -> Tuple[float, float]:
    # depths implied by the matches and the pose's translation, compared with D in both views
    X, z_j = _triangulate(_normalized(uv_i, K_i), _normalized(uv_j, K_j), T_ij[:3, :3], T_ij[:3, 3])
    z_i = X[:, 2]
    out = []
    for z, uv, D in ((z_i, uv_i, D_i), (z_j, uv_j, D_j)):
        d = sample_depth(D, uv)
        ok = np.isfinite(d) & (z > 0)
        out.append(float(np.median(np.log(d[ok] / z[ok]))) if ok.sum() else float("nan"))
    return out[0], out[1]


def pair_evidence(est: InitialEstimate, i: int, j: int, geom: Optional[MatchGeometry], cfg: EvidenceConfig) -> dict:
    uv_i, uv_j, conf, _ = est.pair_matches(i, j, cfg.tau_vis)
    T_ij = relative_pose(torch.from_numpy(est.T[i]), torch.from_numpy(est.T[j])).numpy()
    T_ji = np.linalg.inv(T_ij)
    row = {"matches": int(len(uv_i)), "match_conf_median": float(np.median(conf)) if len(conf) else float("nan")}
    # 1. reproj and 2. vis: matches carried through D and T, both directions
    e_ij, viol_ij = _reproj_and_vis(uv_i, uv_j, est.depth[i], est.depth[j], est.K[i], est.K[j], T_ij, cfg.vis_depth_rel_tol)
    e_ji, viol_ji = _reproj_and_vis(uv_j, uv_i, est.depth[j], est.depth[i], est.K[j], est.K[i], T_ji, cfg.vis_depth_rel_tol)
    e = np.concatenate([e_ij, e_ji])
    viol = np.concatenate([viol_ij, viol_ji])
    row.update({"valid_reproj": int(len(e) >= cfg.min_matches),
                "reproj_median_px": float(np.median(e)) if len(e) else float("nan"),
                "reproj_inlier_frac": float(np.mean(e < cfg.reproj_inlier_px)) if len(e) else float("nan"),
                "valid_vis": int(len(viol) >= cfg.min_matches),
                "vis_violation_frac": float(np.mean(viol)) if len(viol) else float("nan")})
    # 3. epi, 4. pose, 5. scale: need the pose estimated from M alone
    nan = float("nan")
    row.update({"valid_epi": 0, "epi_sampson_median_px": nan, "epi_inlier_frac": nan, "match_parallax_deg": nan,
                "valid_pose": 0, "pose_rotation_gap_deg": nan, "pose_direction_gap_deg": nan,
                "valid_scale": 0, "scale_log_ratio_i": nan, "scale_log_ratio_j": nan})
    if geom is not None:
        row.update({"valid_epi": 1, "epi_sampson_median_px": float(np.median(geom.sampson_px)),
                    "epi_inlier_frac": float(np.mean(geom.sampson_px < cfg.ransac_threshold_px)),
                    "match_parallax_deg": geom.parallax_deg})
        if geom.parallax_deg >= cfg.min_parallax_deg:
            s_i, s_j = _triangulated_depth_log_ratio(uv_i[geom.inliers], uv_j[geom.inliers], est.depth[i], est.depth[j],
                                                     est.K[i], est.K[j], T_ij)
            row.update({"valid_pose": 1, "pose_rotation_gap_deg": _angle_deg(geom.R @ T_ij[:3, :3].T),
                        "pose_direction_gap_deg": _dir_angle_deg(geom.t, T_ij[:3, 3]),
                        "valid_scale": int(np.isfinite(s_i) and np.isfinite(s_j)),
                        "scale_log_ratio_i": s_i, "scale_log_ratio_j": s_j})
    return row


# New - 2026-11-12
@dataclass
class PairContext:
    est: InitialEstimate            # est.K holds the configured intrinsics
    cfg: EvidenceConfig
    i: int
    j: int
    uv_i: np.ndarray                # (M, 2) float64, matches in view i
    uv_j: np.ndarray                # (M, 2) float64, the same matches in view j
    geom: Optional[MatchGeometry]   # relative pose from the matches alone
    gray: Optional[np.ndarray]      # (N, H, W) float32 in [0, 1]; None without images
    T_ij: np.ndarray = field(init=False)
    T_ji: np.ndarray = field(init=False)

    def __post_init__(self):
        assert self.uv_i.shape == self.uv_j.shape and self.uv_i.shape[1:] == (2,), (self.uv_i.shape, self.uv_j.shape)
        T = torch.from_numpy(self.est.T)
        self.T_ij = relative_pose(T[self.i], T[self.j]).numpy()
        self.T_ji = relative_pose(T[self.j], T[self.i]).numpy()

    def directions(self) -> Tuple[Tuple[str, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...]:
        # (suffix, a, b, uv_a, uv_b, T_ab, T_ba); T_ab maps camera-a to camera-b coordinates
        return (("ij", self.i, self.j, self.uv_i, self.uv_j, self.T_ij, self.T_ji),
                ("ji", self.j, self.i, self.uv_j, self.uv_i, self.T_ji, self.T_ij))


EvidenceGroup = Callable[[PairContext, dict], Dict[str, float]]
EVIDENCE_GROUPS: Registry[EvidenceGroup] = Registry("evidence group")
IMAGE_GROUPS: Set[str] = set()
ParamsT = TypeVar("ParamsT", bound="GroupParams")


def evidence_group(name: str, needs_images: bool = False) -> Callable[[EvidenceGroup], EvidenceGroup]:
    # a group writes valid_<name> and <name>_* columns; readers take the text before the first underscore as the group
    assert "_" not in name, f"evidence group name '{name}' has an underscore"
    if needs_images:
        IMAGE_GROUPS.add(name)
    return EVIDENCE_GROUPS.register(name)


def needs_images(cfg: EvidenceConfig) -> bool:
    return any(g in IMAGE_GROUPS for g in cfg.extra_groups)


class GroupParams:
    @classmethod
    def from_dict(cls: Type[ParamsT], d: dict) -> ParamsT:
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"{cls.__name__} keys {sorted(d)} != expected {sorted(names)}"
        return cls(**d)


# New - 2026-11-12
@dataclass(frozen=True)
class ShapeParams(GroupParams):
    rel_tol: float
    min_point_parallax_deg: float


@dataclass(frozen=True)
class PnpParams(GroupParams):
    ransac_threshold_px: float
    confidence: float
    iterations: int
    min_inliers: int

    def __post_init__(self):
        assert self.min_inliers >= 5, "solvePnPRansac with EPnP needs at least five points"


@dataclass(frozen=True)
class DenseParams(GroupParams):
    stride: int
    rel_tol: float
    min_pixels: int

    def __post_init__(self):
        assert self.stride >= 1 and self.rel_tol > 0 and self.min_pixels >= 1, self


@dataclass(frozen=True)
class PhotoParams(GroupParams):
    window: int
    low_ncc: float
    min_std: float
    rel_tol: float
    min_pixels: int

    def __post_init__(self):
        assert self.window >= 3 and self.window % 2 == 1 and self.min_std > 0 and self.min_pixels >= 1, self


# New - 2026-11-12
def _angles_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    cos = np.sum(a * b, 1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-30)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


# New - 2026-11-12
@evidence_group("shape")
def shape_evidence(ctx: PairContext, params: dict) -> Dict[str, float]:
    # pose-free: points triangulated with the match-only pose, whose unknown scale cancels in the gap between views
    p = ShapeParams.from_dict(params)
    est, g, nan = ctx.est, ctx.geom, float("nan")
    row = {"valid_shape": 0, "shape_points": 0, "shape_log_mad_i": nan, "shape_log_mad_j": nan,
           "shape_off_frac_i": nan, "shape_off_frac_j": nan, "shape_scale_gap": nan}
    if g is None:
        return row
    uv_i, uv_j = ctx.uv_i[g.inliers], ctx.uv_j[g.inliers]
    X, z_j = _triangulate(_normalized(uv_i, est.K[ctx.i]), _normalized(uv_j, est.K[ctx.j]), g.R, g.t)
    C_j = -g.R.T @ g.t
    d_i, d_j = sample_depth(est.depth[ctx.i], uv_i), sample_depth(est.depth[ctx.j], uv_j)
    keep = ((X[:, 2] > 0) & (z_j > 0) & (_angles_deg(X, X - C_j) >= p.min_point_parallax_deg)
            & np.isfinite(d_i) & np.isfinite(d_j))
    row["shape_points"] = int(keep.sum())
    if g.parallax_deg < ctx.cfg.min_parallax_deg or keep.sum() < ctx.cfg.min_matches:
        return row
    l_i, l_j = np.log(d_i[keep] / X[keep, 2]), np.log(d_j[keep] / z_j[keep])
    for v, l in (("i", l_i), ("j", l_j)):
        dev = np.abs(l - np.median(l))
        row.update({f"shape_log_mad_{v}": float(np.median(dev)),
                    f"shape_off_frac_{v}": float(np.mean(dev > np.log1p(p.rel_tol)))})
    row.update({"valid_shape": 1, "shape_scale_gap": float(abs(np.median(l_i) - np.median(l_j)))})
    return row


# New - 2026-11-12
def _pnp(uv_a: np.ndarray, uv_b: np.ndarray, D_a: np.ndarray, K_a: np.ndarray, K_b: np.ndarray, p: PnpParams,
         seed: int) -> Tuple[Optional[np.ndarray], float]:
    # T_ab from D_a at the matches and b's pixels; None below min_inliers; the inlier fraction is NaN if RANSAC failed
    d = sample_depth(D_a, uv_a)
    ok = np.isfinite(d)
    if ok.sum() < p.min_inliers:
        return None, float("nan")
    obj = backproject(torch.from_numpy(uv_a[ok]), torch.from_numpy(d[ok]), torch.from_numpy(K_a)).numpy()
    img = uv_b[ok]
    cv2.setRNGSeed(seed)
    found, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, K_b, None, iterationsCount=p.iterations,
                                               reprojectionError=p.ransac_threshold_px, confidence=p.confidence,
                                               flags=cv2.SOLVEPNP_EPNP)
    if not found or inl is None:
        return None, float("nan")
    inl = inl.ravel()
    if len(inl) < p.min_inliers:
        return None, len(inl) / len(obj)
    rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], K_b, None, rvec, tvec)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
    return T, len(inl) / len(obj)


# New - 2026-11-12
@evidence_group("pnp")
def pnp_evidence(ctx: PairContext, params: dict) -> Dict[str, float]:
    # the pose one view's depth and the matches imply, against the predicted pose and the match-only rotation
    p = PnpParams.from_dict(params)
    est, g, nan = ctx.est, ctx.geom, float("nan")
    use = g.inliers if g is not None else np.ones(len(ctx.uv_i), bool)
    row, solved = {}, []
    for s, a, b, uv_a, uv_b, T_ab, _ in ctx.directions():
        T, inlier_frac = _pnp(uv_a[use], uv_b[use], est.depth[a], est.K[a], est.K[b], p, ctx.cfg.seed)
        solved.append(T is not None)
        gaps = dict.fromkeys(("rotation_gap_deg", "direction_gap_deg", "scale_log_ratio"), nan)
        essential = nan
        if T is not None:
            n_pnp, n_pred = np.linalg.norm(T[:3, 3]), np.linalg.norm(T_ab[:3, 3])
            gaps = {"rotation_gap_deg": _angle_deg(T[:3, :3] @ T_ab[:3, :3].T),
                    "direction_gap_deg": _dir_angle_deg(T[:3, 3], T_ab[:3, 3]),
                    "scale_log_ratio": float(np.log(n_pnp / n_pred)) if min(n_pnp, n_pred) > 1e-12 else nan}
            if g is not None:
                essential = _angle_deg(T[:3, :3] @ (g.R if a == ctx.i else g.R.T).T)
        row.update({f"pnp_{k}_{s}": v for k, v in gaps.items()})
        row.update({f"pnp_inlier_frac_{s}": inlier_frac, f"pnp_essential_rotation_gap_deg_{s}": essential})
    return {"valid_pnp": int(all(solved)), **row}


# New - 2026-11-12
@evidence_group("dense")
def dense_evidence(ctx: PairContext, params: dict) -> Dict[str, float]:
    # MVS-style: a stride grid of a, lifted with D_a and moved by T, against b's own depth where it lands
    p = DenseParams.from_dict(params)
    est, nan, tol = ctx.est, float("nan"), float(np.log1p(p.rel_tol))
    row, enough = {}, []
    for s, a, b, _, _, T_ab, T_ba in ctx.directions():
        H, W = est.depth[a].shape
        uv = pixel_grid(H, W, torch.float64)[::p.stride, ::p.stride].reshape(-1, 2).numpy()
        d = est.depth[a][::p.stride, ::p.stride].reshape(-1).astype(np.float64)
        has = np.isfinite(d) & (d > 0)
        uv, d = uv[has], d[has]
        q, z, inside, d_b = _carry(uv, d, est.depth[b], est.K[a], est.K[b], T_ab)
        on = inside & np.isfinite(d_b)
        enough.append(bool(on.sum() >= p.min_pixels))
        stats = dict.fromkeys(("consistent_frac", "front_frac", "abs_log_median", "log_median", "roundtrip_px_median"), nan)
        if on.sum() >= p.min_pixels:
            r = np.log(z[on] / d_b[on])
            back, _ = _reproject_np(q[on], d_b[on], est.K[b], est.K[a], T_ba)
            stats = {"consistent_frac": float(np.mean(np.abs(r) <= tol)), "front_frac": float(np.mean(r < -tol)),
                     "abs_log_median": float(np.median(np.abs(r))), "log_median": float(np.median(r)),
                     "roundtrip_px_median": float(np.median(np.linalg.norm(back - uv[on], axis=1)))}
        row[f"dense_inside_frac_{s}"] = float(on.mean()) if len(on) else nan
        row.update({f"dense_{k}_{s}": v for k, v in stats.items()})
    return {"valid_dense": int(all(enough)), **row}


# New - 2026-11-12
def _box_mean(x: torch.Tensor, w: int) -> torch.Tensor:
    # (C, H, W) -> (C, H - w + 1, W - w + 1): the mean over every w x w window that lies inside the image
    return F.avg_pool2d(F.avg_pool2d(x[None], (1, w), stride=1), (w, 1), stride=1)[0]


# New - 2026-11-12
def _window_ncc(gray_a: np.ndarray, gray_b: np.ndarray, D_a: np.ndarray, D_b: np.ndarray, K_a: np.ndarray,
                K_b: np.ndarray, T_ab: np.ndarray, p: PhotoParams) -> Tuple[np.ndarray, float]:
    # NCC of a's usable windows with b warped onto a through D_a and T, and the usable windows' share of a's pixels
    H, W = D_a.shape
    uv = pixel_grid(H, W, torch.float64).reshape(-1, 2).numpy()
    d = D_a.reshape(-1).astype(np.float64)
    has = np.isfinite(d) & (d > 0)
    q, z, inside, d_b = _carry(uv, np.where(has, d, 1.0), D_b, K_a, K_b, T_ab)
    seen = has & inside & (z <= (1 + p.rel_tol) * np.where(np.isfinite(d_b), d_b, 0.0))
    # integer pixels are centres, so with align_corners=True -1 and 1 are the centres of the first and last pixel
    q = np.where(seen[:, None], q, 0.0)
    grid = np.stack([2 * q[:, 0] / (W - 1) - 1, 2 * q[:, 1] / (H - 1) - 1], -1).reshape(1, H, W, 2)
    warped = F.grid_sample(torch.from_numpy(gray_b)[None, None], torch.from_numpy(grid.astype(np.float32)),
                           mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
    m = torch.from_numpy(seen.reshape(H, W).astype(np.float32))
    A, B = torch.from_numpy(gray_a), warped * m
    full, mA, mB, mAA, mBB, mAB = _box_mean(torch.stack([m, A, B, A * A, B * B, A * B]), p.window)
    var_a, var_b = (mAA - mA * mA).clamp_min(0), (mBB - mB * mB).clamp_min(0)
    den = torch.sqrt(var_a * var_b)
    ncc = torch.where(den > 1e-12, (mAB - mA * mB) / den.clamp_min(1e-12), torch.zeros_like(den)).clamp(-1, 1)
    usable = (full > 1 - 1e-4) & (var_a >= p.min_std ** 2)
    return ncc[usable].numpy().astype(np.float64), float(usable.sum()) / (H * W)


# New - 2026-11-12
@evidence_group("photo", needs_images=True)
def photo_evidence(ctx: PairContext, params: dict) -> Dict[str, float]:
    p = PhotoParams.from_dict(params)
    assert ctx.gray is not None, "the photo group needs the images"
    est, nan = ctx.est, float("nan")
    row, enough = {}, []
    for s, a, b, _, _, T_ab, _ in ctx.directions():
        ncc, usable_frac = _window_ncc(ctx.gray[a], ctx.gray[b], est.depth[a], est.depth[b], est.K[a], est.K[b], T_ab, p)
        ok = len(ncc) >= p.min_pixels
        enough.append(ok)
        row.update({f"photo_ncc_median_{s}": float(np.median(ncc)) if ok else nan,
                    f"photo_low_ncc_frac_{s}": float(np.mean(ncc < p.low_ncc)) if ok else nan,
                    f"photo_valid_frac_{s}": usable_frac})
    return {"valid_photo": int(all(enough)), **row}


# New - 2026-11-12
def tuple_evidence(est: InitialEstimate, cfg: EvidenceConfig, images: Optional[np.ndarray] = None) -> List[dict]:
    # New - 2026-11-10: every check below reads est.K, so the configured intrinsics are swapped in once
    est = dataclasses.replace(est, K=ESTIMATE_INTRINSICS[cfg.intrinsics](est))
    N = est.n_views
    assert images is not None or not needs_images(cfg), f"evidence groups {cfg.extra_groups} need the images"
    assert images is None or (images.dtype == np.uint8 and images.shape == (*est.depth.shape, 3)), \
        f"images {images.shape} {images.dtype} do not match depth maps {est.depth.shape}"
    geoms: Dict[Tuple[int, int], Optional[MatchGeometry]] = {}
    rows = []
    for i, j in itertools.combinations(range(N), 2):
        uv_i, uv_j, _, _ = est.pair_matches(i, j, cfg.tau_vis)
        geoms[(i, j)] = match_geometry(uv_i, uv_j, est.K[i], est.K[j], cfg)
        rows.append({"view_i": i, "view_j": j, **pair_evidence(est, i, j, geoms[(i, j)], cfg)})
    # 6. cycle: closure of the match-estimated rotations around every triplet
    closure: Dict[Tuple[int, int], List[float]] = {p: [] for p in geoms}
    for i, j, k in itertools.combinations(range(N), 3):
        g = [geoms[(i, j)], geoms[(j, k)], geoms[(i, k)]]
        if all(x is not None and x.parallax_deg >= cfg.min_parallax_deg for x in g):
            c = _angle_deg(g[1].R @ g[0].R @ g[2].R.T)
            for p in ((i, j), (j, k), (i, k)):
                closure[p].append(c)
    # the backbone's own confidences, kept next to the evidence as the comparison signal
    depth_conf = [float(np.median(est.depth_conf[k])) for k in range(N)]
    for r in rows:
        c = closure[(r["view_i"], r["view_j"])]
        r.update({"valid_cycle": int(len(c) > 0), "cycle_rotation_median_deg": float(np.median(c)) if c else float("nan"),
                  "depth_conf_median_i": depth_conf[r["view_i"]], "depth_conf_median_j": depth_conf[r["view_j"]]})
    if cfg.extra_groups:
        _add_extra_groups(rows, est, cfg, geoms, images)
    return rows


# New - 2026-11-12
def _add_extra_groups(rows: List[dict], est: InitialEstimate, cfg: EvidenceConfig,
                      geoms: Dict[Tuple[int, int], Optional[MatchGeometry]], images: Optional[np.ndarray]) -> None:
    # 7. extra groups in config order, every group of a pair reading one shared context
    gray = None if images is None else images.mean(-1, dtype=np.float32) / 255
    for r in rows:
        i, j = r["view_i"], r["view_j"]
        uv_i, uv_j, _, _ = est.pair_matches(i, j, cfg.tau_vis)
        ctx = PairContext(est, cfg, i, j, uv_i, uv_j, geoms[(i, j)], gray)
        for name in cfg.extra_groups:
            out = EVIDENCE_GROUPS[name](ctx, cfg.group_params[name])
            assert all(k == f"valid_{name}" or k.startswith(f"{name}_") for k in out), (name, sorted(out))
            r.update(out)
