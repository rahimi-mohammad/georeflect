from __future__ import annotations

import dataclasses
import itertools
import json
import os
from dataclasses import dataclass, fields
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from georeflect.diagnoser.pair_maps import area_resize, scale_K
from georeflect.estimates import ESTIMATE_INTRINSICS, InitialEstimate
from georeflect.evidence import EvidenceConfig, NormalsParams, normal_modes
from georeflect.geometry import pixel_grid, pose_inverse
from georeflect.reference_errors import (ErrorConfig, depth_scale, pair_match_errors, pair_pose_errors, reference_tracks,
                                         view_depth_errors)
from georeflect.sampling import sample_depth
from georeflect.trained_correctors.pipeline import FAULTS, FLAG, PAIR, VIEW, VIEW_DIAGNOSIS, DiagnosisSpec, p_column, view_diagnosis

LOG_RATIO_SUFFIX = "__depth_log_ratio"
NO_LOG_RATIO = int(np.iinfo(np.int16).min)
TARGET_CLIP = 3.0
PAIR_ERRORS = ["rotation_error_deg", "translation_direction_error_deg", "depth_abs_rel_i", "depth_abs_rel_j", "matches",
               "matches_with_reference", "match_epe_median_px", "match_outlier_frac", "match_false_visible_frac"]
LABEL_ERRORS = ["rotation_error_deg", "translation_direction_error_deg", "depth_abs_rel_i", "depth_abs_rel_j", "match_outlier_frac"]
VIEW_KEYS = ["rgb", "depth", "conf", "target", "weight", "K", "K_low", "T", "ref_T", "abs_rel", "valid_px", "modes",
             "mode_support", "frames"]
MAP_KEYS = {"view_rgb", "view_depth", "view_conf", "view_target", "view_weight"}
MATCH_DTYPES = {"uv_i": np.float32, "uv_j": np.float32, "conf_i": np.float16, "conf_j": np.float16, "vis_i": np.float16,
                "vis_j": np.float16, "side": np.int8, "depth_i": np.float32, "depth_j": np.float32, "depth_conf_i": np.float16,
                "depth_conf_j": np.float16, "epe": np.float32, "decidable": np.bool_}
PAIR_KEYS = ["dataset", "scene", "n_views", "tuple_name", "view_i", "view_j"]
VIEW_ROW_KEYS = ["dataset", "scene", "n_views", "tuple_name", "view"]


# New - 2026-11-21
@dataclass(frozen=True)
class CorrectorInputsConfig:
    errors: str
    evidence: str
    height: int
    width: int
    # the full-resolution log depth ratio is stored as int16 in units of this step
    log_ratio_step: float

    def __post_init__(self):
        assert self.height > 0 and self.width > 0, (self.height, self.width)
        assert 0 < self.log_ratio_step <= 1e-3, f"log_ratio_step {self.log_ratio_step}: at most 0.001, e.g. 0.0001"

    @classmethod
    def from_json(cls, path: str) -> "CorrectorInputsConfig":
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"config keys {sorted(d)} != expected {sorted(names)}"
        return cls(**d)


def _nearest(x: np.ndarray, uv: np.ndarray) -> np.ndarray:
    H, W = x.shape
    u = np.clip(np.round(uv[:, 0]), 0, W - 1).astype(np.int64)
    v = np.clip(np.round(uv[:, 1]), 0, H - 1).astype(np.int64)
    return x[v, u]


# New - 2026-11-21: everything the trained correctors read of one tuple, and the reference they are scored against
def tuple_inputs(est: InitialEstimate, ref_depth: np.ndarray, ref_T: np.ndarray, rgb: np.ndarray, cfg: CorrectorInputsConfig,
                 ecfg: ErrorConfig, vcfg: EvidenceConfig) -> dict:
    assert ref_depth.shape == est.depth.shape, (ref_depth.shape, est.depth.shape)
    assert ecfg.tau_vis == vcfg.tau_vis, f"errors tau_vis {ecfg.tau_vis} != evidence tau_vis {vcfg.tau_vis}: the two would see different matches"
    assert "normals" in vcfg.group_params, "the surface directions read group_params['normals']; name an evidence config that has the normals group"
    est = dataclasses.replace(est, K=ESTIMATE_INTRINSICS[vcfg.intrinsics](est))
    N, H, W = est.depth.shape
    assert rgb.shape == (N, H, W, 3) and rgb.dtype == np.uint8, (rgb.shape, rgb.dtype)
    hw = (cfg.height, cfg.width)
    # 1. depth: the tuple scale and each view's error as scripts/measure_errors.py measures them, and log(D_ref / (s D)) per pixel
    s = depth_scale(est.depth, ref_depth)
    views = view_depth_errors(est.depth, ref_depth, s, ecfg.depth_ratio_threshold)
    valid = (ref_depth > 0) & (est.depth > 0) & np.isfinite(est.depth)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.where(valid, np.log(ref_depth.astype(np.float64) / (s * est.depth.astype(np.float64))), 0.0)
    quantized = np.clip(np.round(log_ratio / cfg.log_ratio_step), NO_LOG_RATIO + 1, -(NO_LOG_RATIO + 1)).astype(np.int16)
    quantized[~valid] = NO_LOG_RATIO
    weight = area_resize(valid.astype(np.float32), hw)
    target = np.where(weight > 0, area_resize(log_ratio.astype(np.float32), hw) / np.maximum(weight, 1e-6), 0.0)
    low_depth = area_resize(est.depth, hw)
    # 2. the dominant surface directions of every view
    normals = NormalsParams.from_dict(vcfg.group_params["normals"])
    modes = np.zeros((N, normals.max_modes, 3), np.float32)
    support = np.zeros((N, normals.max_modes), np.float32)
    for k in range(N):
        m, sup, n = normal_modes(est.depth[k], est.K[k], normals)
        modes[k, :len(m)], support[k, :len(m)] = m, sup / max(n, 1)
    out = {"rgb": np.clip(np.round(area_resize(rgb.astype(np.float32), hw)), 0, 255).astype(np.uint8),
           "depth": low_depth.astype(np.float16), "conf": area_resize(est.depth_conf, hw).astype(np.float16),
           "target": np.clip(target, -TARGET_CLIP, TARGET_CLIP).astype(np.float16), "weight": weight.astype(np.float16),
           "K": est.K.astype(np.float32), "K_low": scale_K(est.K, (H, W), hw).astype(np.float32),
           "T": est.T.astype(np.float64), "ref_T": np.asarray(ref_T, np.float64),
           "abs_rel": np.array([v["depth_abs_rel"] for v in views], np.float64),
           "valid_px": np.array([v["depth_valid_px"] for v in views], np.int32), "modes": modes, "mode_support": support,
           "frames": est.frame_indices.astype(np.int32), "log_ratio": quantized, "depth_scale": s,
           "log_depth_median": float(np.median(np.log(np.maximum(low_depth, 1e-8)))), "pairs": [], "errors": [], "matches": []}
    # 3. per pair: its errors, and its matches with what the reference says about each
    uv_ref, visible, decidable = reference_tracks(est, ref_depth, out["ref_T"], est.K, ecfg.ref_depth_rel_tol)
    for i, j in itertools.combinations(range(N), 2):
        rot, tdir = pair_pose_errors(est.T, out["ref_T"], i, j)
        out["errors"].append({"rotation_error_deg": rot, "translation_direction_error_deg": tdir,
                              "depth_abs_rel_i": views[i]["depth_abs_rel"], "depth_abs_rel_j": views[j]["depth_abs_rel"],
                              **pair_match_errors(est, uv_ref, visible, decidable, i, j, ecfg)})
        uv_i, uv_j, _, idx = est.pair_matches(i, j, vcfg.tau_vis)
        both = visible[idx, i] & visible[idx, j]
        epe = np.maximum(np.linalg.norm(uv_i - uv_ref[idx, i], axis=-1), np.linalg.norm(uv_j - uv_ref[idx, j], axis=-1))
        q = est.tracks_query_view[idx]
        out["matches"].append({
            "uv_i": uv_i, "uv_j": uv_j, "conf_i": est.tracks_conf[idx, i], "conf_j": est.tracks_conf[idx, j],
            "vis_i": est.tracks_vis[idx, i], "vis_j": est.tracks_vis[idx, j], "side": np.where(q == i, 0, np.where(q == j, 1, 2)),
            "depth_i": sample_depth(est.depth[i], uv_i), "depth_j": sample_depth(est.depth[j], uv_j),
            "depth_conf_i": _nearest(est.depth_conf[i], uv_i), "depth_conf_j": _nearest(est.depth_conf[j], uv_j),
            "epe": np.where(both, epe, np.nan), "decidable": decidable[idx]})
        out["pairs"].append((i, j))
    return out


# New - 2026-11-21: the tuples of one scene as flat arrays, and the full-resolution log depth ratio of its views
def scene_arrays(tuples: List[Tuple[str, dict]]) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    assert tuples, "a scene without tuples"
    names, start, n_views, scale, med = [], [], [], [], []
    views = {k: [] for k in VIEW_KEYS}
    view_tuple, view_index, pair_tuple, pair_i, pair_j, lengths, log_ratio = [], [], [], [], [], [], []
    errors = {k: [] for k in PAIR_ERRORS}
    match = {k: [] for k in MATCH_DTYPES}
    v = 0
    for t, (name, m) in enumerate(tuples):
        N = len(m["T"])
        names.append(name), start.append(v), n_views.append(N), scale.append(m["depth_scale"]), med.append(m["log_depth_median"])
        for k in VIEW_KEYS:
            views[k].append(m[k])
        view_tuple += [t] * N
        view_index += list(range(N))
        log_ratio.append(m["log_ratio"])
        for (i, j), e, mm in zip(m["pairs"], m["errors"], m["matches"]):
            pair_tuple.append(t), pair_i.append(i), pair_j.append(j), lengths.append(len(mm["epe"]))
            for k in PAIR_ERRORS:
                errors[k].append(e[k])
            for k in MATCH_DTYPES:
                match[k].append(mm[k])
        v += N
    arrays = {"tuple_name": np.array(names), "tuple_view_start": np.array(start, np.int32),
              "tuple_n_views": np.array(n_views, np.int16), "tuple_depth_scale": np.array(scale, np.float64),
              "tuple_log_depth_median": np.array(med, np.float32),
              **{f"view_{k}": np.concatenate(views[k]) for k in VIEW_KEYS},
              "view_tuple": np.array(view_tuple, np.int32), "view_index": np.array(view_index, np.int16),
              "pair_tuple": np.array(pair_tuple, np.int32), "pair_i": np.array(pair_i, np.int16),
              "pair_j": np.array(pair_j, np.int16), **{f"pair_{k}": np.array(errors[k], np.float64) for k in PAIR_ERRORS},
              "match_offsets": np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)}
    for k, dt in MATCH_DTYPES.items():
        tail = (2,) if k.startswith("uv") else ()
        arrays[f"match_{k}"] = np.concatenate(match[k]).astype(dt) if match[k] else np.zeros((0, *tail), dt)
    return arrays, np.concatenate(log_ratio)


def scene_file(root: str, scene: str) -> str:
    return os.path.join(root, f"{scene}.npz")


def log_ratio_file(root: str, scene: str) -> str:
    return os.path.join(root, f"{scene}{LOG_RATIO_SUFFIX}.npz")


def _save(path: str, **arrays) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + ".partial.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def save_scene(root: str, scene: str, dataset: str, arrays: Dict[str, np.ndarray], log_ratio: np.ndarray, meta: dict) -> None:
    assert log_ratio.dtype == np.int16 and len(log_ratio) == len(arrays["view_tuple"]), (log_ratio.dtype, log_ratio.shape)
    meta = {"scene": scene, "dataset": dataset, "full_hw": list(log_ratio.shape[1:]), **meta}
    _save(log_ratio_file(root, scene), log_ratio=log_ratio, meta=np.array(json.dumps(meta)))
    _save(scene_file(root, scene), meta=np.array(json.dumps(meta)), **arrays)


def is_scene_file(path: str) -> bool:
    return path.endswith(".npz") and not path.endswith(".partial.npz") and not path.endswith(f"{LOG_RATIO_SUFFIX}.npz")


# New - 2026-11-21: one pair batch; matches are padded to (B, M) and 'mask' says which are real
@dataclass
class PairBatch:
    index: torch.Tensor          # (B,) long, rows of store.pairs
    x_i: torch.Tensor            # (B, M, 2) float32 normalized image coordinates in view i
    x_j: torch.Tensor
    mask: torch.Tensor           # (B, M) bool
    conf_i: torch.Tensor         # (B, M) float32 track confidence and visibility
    conf_j: torch.Tensor
    vis_i: torch.Tensor
    vis_j: torch.Tensor
    side: torch.Tensor           # (B, M) long: 0 queried in view i, 1 in view j, 2 in another view of the tuple
    depth_i: torch.Tensor        # (B, M) float32 predicted depth at the match, NaN where there is none
    depth_j: torch.Tensor
    depth_conf_i: torch.Tensor
    depth_conf_j: torch.Tensor
    epe: torch.Tensor            # (B, M) float32 px against the reference, NaN where the reference cannot say
    focal: torch.Tensor          # (B,) float32 mean focal length of the two views in px
    R: torch.Tensor              # (B, 3, 3) float64 predicted relative rotation of T_ij
    t: torch.Tensor              # (B, 3) float64
    R_ref: torch.Tensor
    t_ref: torch.Tensor
    modes_i: torch.Tensor        # (B, S, 3) float32 dominant surface directions in the camera frame, zero rows where absent
    modes_j: torch.Tensor
    support_i: torch.Tensor      # (B, S) float32 share of the view's normals in each direction, 0 where absent
    support_j: torch.Tensor
    diagnosis: torch.Tensor      # (B, 4) float32 the diagnoser's probabilities of the pair's faults, 0.5 without a diagnosis


# New - 2026-11-21: one view batch at the low resolution, with the other views of each view's tuple
@dataclass
class ViewBatch:
    index: torch.Tensor          # (B,) long, rows of store.views
    rgb: torch.Tensor            # (B, 3, h, w) float32 in [-0.5, 0.5]
    depth: torch.Tensor          # (B, h, w) float32
    log_conf: torch.Tensor
    log_depth_rel: torch.Tensor  # log depth minus the tuple's median log depth
    target: torch.Tensor         # (B, h, w) mean of log(D_ref / (s D)) over the valid pixels of the cell
    weight: torch.Tensor         # (B, h, w) share of the cell with a reference
    K_inv: torch.Tensor          # (B, 3, 3) float32 inverse intrinsics at the low resolution
    T: torch.Tensor              # (B, 4, 4) float32
    other_depth: torch.Tensor    # (B, O, h, w)
    other_K: torch.Tensor
    other_T: torch.Tensor
    other_present: torch.Tensor  # (B, O) bool
    diagnosis: torch.Tensor      # (B, 3) float32 the view's depth, pose and match probabilities, 0.5 without a diagnosis
    # New - 2026-12-05: the other views' images, for the photometric self-supervision of the depth corrector
    other_rgb: Optional[torch.Tensor] = None  # (B, O, 3, h, w) float32 in [-0.5, 0.5]


# New - 2026-11-21: all scenes on one device; the maps are loaded only for the correctors that read them
class InputStore:
    def __init__(self, files: List[str], device: str, maps: bool):
        files = sorted(f for f in files if is_scene_file(f))
        assert files, "no corrector input files; run scripts/build_corrector_inputs.py for these tuples first"
        self.device, self.maps = device, maps
        self.log_ratio_files: Dict[str, str] = {}
        cols: Dict[str, list] = {}
        views, pairs, metas = [], [], []
        v0 = 0

        def add(key: str, value: np.ndarray) -> None:
            cols.setdefault(key, []).append(value)

        for path in files:
            with np.load(path) as z:
                a = {k: z[k] for k in z.files if maps or k not in MAP_KEYS}
            meta = json.loads(str(a["meta"]))
            metas.append(meta)
            scene, dataset = meta["scene"], meta["dataset"]
            self.log_ratio_files[scene] = log_ratio_file(os.path.dirname(path), scene)
            V, P = len(a["view_tuple"]), len(a["pair_tuple"])
            n_of_view = a["tuple_n_views"][a["view_tuple"]].astype(int)
            views.append(pd.DataFrame({"dataset": dataset, "scene": scene, "n_views": n_of_view,
                                       "tuple_name": a["tuple_name"][a["view_tuple"]], "view": a["view_index"].astype(int),
                                       "frame": a["view_frames"].astype(int), "depth_abs_rel": a["view_abs_rel"],
                                       "depth_valid_px": a["view_valid_px"].astype(int), "scene_view": np.arange(V)}))
            start = a["tuple_view_start"][a["pair_tuple"]].astype(np.int64)
            pairs.append(pd.DataFrame({"dataset": dataset, "scene": scene, "n_views": a["tuple_n_views"][a["pair_tuple"]].astype(int),
                                       "tuple_name": a["tuple_name"][a["pair_tuple"]], "view_i": a["pair_i"].astype(int),
                                       "view_j": a["pair_j"].astype(int), **{k: a[f"pair_{k}"] for k in PAIR_ERRORS}}))
            add("pair_va", v0 + start + a["pair_i"]), add("pair_vb", v0 + start + a["pair_j"])
            add("lengths", np.diff(a["match_offsets"]))
            # the other views of each view's tuple, as rows of the store
            first = v0 + a["tuple_view_start"][a["view_tuple"]].astype(np.int64)
            add("view_first", first), add("view_n", n_of_view), add("view_self", v0 + np.arange(V))
            add("log_depth_median", a["tuple_log_depth_median"][a["view_tuple"]])
            for k in ("K", "K_low", "T", "ref_T", "modes", "mode_support"):
                add(k, a[f"view_{k}"])
            for k in MATCH_DTYPES:
                add(f"match_{k}", a[f"match_{k}"])
            if maps:
                for k in ("rgb", "depth", "conf", "target", "weight"):
                    add(k, a[f"view_{k}"])
            v0 += V
        self.meta = metas[0]
        assert all(m["config"] == self.meta["config"] and m["full_hw"] == self.meta["full_hw"] for m in metas), \
            "the scene files were built with different configs; rebuild them with one corrector inputs config"
        self.views = pd.concat(views, ignore_index=True)
        self.pairs = pd.concat(pairs, ignore_index=True)
        self.pairs["labelled"] = np.isfinite(self.pairs[LABEL_ERRORS].to_numpy(float)).all(1).astype(int)
        cat = lambda k: np.concatenate(cols[k])  # noqa: E731
        t = lambda k, dt: torch.from_numpy(cat(k)).to(device=device, dtype=dt)  # noqa: E731
        self.pair_va, self.pair_vb = t("pair_va", torch.long), t("pair_vb", torch.long)
        lengths = cat("lengths")
        self.n_matches = int(lengths.sum())
        self.match_offsets = torch.from_numpy(np.concatenate([[0], np.cumsum(lengths)])).to(device=device, dtype=torch.long)
        self.K_low = t("K_low", torch.float32)
        # inverted once here: batched inverses of small matrices are slow on a GPU
        self.K_inv = torch.from_numpy(np.linalg.inv(cat("K").astype(np.float64))).to(device)
        self.K_low_inv = torch.from_numpy(np.linalg.inv(cat("K_low").astype(np.float64))).to(device=device, dtype=torch.float32)
        self.focal = torch.from_numpy(cat("K")[:, [0, 1], [0, 1]].astype(np.float64).mean(1)).to(device=device, dtype=torch.float32)
        self.T, self.ref_T = t("T", torch.float64), t("ref_T", torch.float64)
        self.modes, self.mode_support = t("modes", torch.float32), t("mode_support", torch.float32)
        # one extra row at the end stands in for the padded matches of a batch
        self.match = {}
        for k, dt in MATCH_DTYPES.items():
            x = torch.from_numpy(cat(f"match_{k}"))
            self.match[k] = torch.cat([x, torch.zeros((1, *x.shape[1:]), dtype=x.dtype)]).to(device)
        first, n, me = cat("view_first"), cat("view_n"), cat("view_self")
        O = max(int(n.max()) - 1, 1)
        slots = first[:, None] + np.arange(O + 1)[None]
        keep = (slots != me[:, None]) & (np.arange(O + 1)[None] < n[:, None])
        others = np.full((len(me), O), -1, np.int64)
        for row in range(O + 1):
            # column of each kept slot = how many kept slots precede it
            col = keep[:, :row].sum(1)
            hit = keep[:, row]
            others[hit, col[hit]] = slots[hit, row]
        self.view_others = torch.from_numpy(others).to(device)
        self.view_abs_rel = torch.from_numpy(self.views.depth_abs_rel.to_numpy(float)).to(device)
        # New - 2026-11-22: filled by attach_diagnosis
        self.has_diagnosis = False
        self.pair_diagnosis = torch.full((len(self.pairs), len(FAULTS)), 0.5, device=device)
        self.view_diagnosis = torch.full((len(self.views), len(VIEW_DIAGNOSIS)), 0.5, device=device)
        if maps:
            self.rgb = t("rgb", torch.uint8).permute(0, 3, 1, 2).contiguous()
            self.depth = t("depth", torch.float16)
            self.log_conf = torch.log(t("conf", torch.float32).clamp_min(1.0)).half()
            self.target, self.weight = t("target", torch.float16), t("weight", torch.float16)
            self.log_depth_rel = (torch.log(self.depth.float().clamp_min(1e-8))
                                  - t("log_depth_median", torch.float32)[:, None, None]).half()
        print(json.dumps({"input_store": len(files), "pairs": len(self.pairs), "labelled": int(self.pairs.labelled.sum()),
                          "views": len(self.views), "matches": self.n_matches, "maps": maps, "device": device,
                          "gb_on_device": round(self.nbytes() / 1e9, 2)}), flush=True)

    def nbytes(self) -> int:
        tensors = [self.pair_va, self.pair_vb, self.match_offsets, self.K_inv, self.K_low, self.K_low_inv, self.T, self.ref_T,
                   self.modes, self.mode_support, self.view_others, *self.match.values()]
        if self.maps:
            tensors += [self.rgb, self.depth, self.log_conf, self.target, self.weight, self.log_depth_rel]
        return sum(x.element_size() * x.nelement() for x in tensors)

    # New - 2026-11-22: the diagnoser's held-out predictions for the stored pairs, and what they say about each view
    def attach_diagnosis(self, pairs: pd.DataFrame, spec: DiagnosisSpec) -> None:
        columns = [p_column(f) for f in FAULTS] + [f"{FLAG}_{f}" for f in FAULTS]
        m = self.pairs[PAIR].merge(pairs[PAIR + columns], on=PAIR, how="left", validate="one_to_one")
        known = m[p_column(FAULTS[0])].notna().to_numpy()
        labelled = self.pairs.labelled.to_numpy() == 1
        assert known[labelled].all(), (f"{int((~known & labelled).sum())} labelled pairs have no diagnosis; the diagnoser's predictions "
                                       "must cover the stored tuple set")
        for f in FAULTS:
            self.pairs[f"{FLAG}_{f}"] = m[f"{FLAG}_{f}"].fillna(0).to_numpy().astype(int)
        self.pair_diagnosis = torch.from_numpy(m[[p_column(f) for f in FAULTS]].fillna(0.5).to_numpy(np.float32)).to(self.device)
        v = self.views[VIEW].merge(view_diagnosis(pairs, spec), on=VIEW, how="left", validate="one_to_one")
        self.views[f"{FLAG}_depth"] = v[f"{FLAG}_depth"].fillna(0).to_numpy().astype(int)
        self.view_diagnosis = torch.from_numpy(v[[p_column(k) for k in VIEW_DIAGNOSIS]].fillna(0.5).to_numpy(np.float32)).to(self.device)
        self.has_diagnosis = True
        print(json.dumps({"diagnosis": spec.diagnoser, "pairs_with_a_diagnosis": int(known.sum()),
                          "flagged_pairs": {f: int(self.pairs[f"{FLAG}_{f}"].sum()) for f in FAULTS},
                          "flagged_views_depth": int(self.views[f"{FLAG}_depth"].sum())}), flush=True)

    def scene_table(self) -> pd.DataFrame:
        return self.views[["scene", "dataset"]].drop_duplicates().sort_values("scene").reset_index(drop=True)

    @property
    def full_hw(self) -> Tuple[int, int]:
        return tuple(self.meta["full_hw"])

    @property
    def log_ratio_step(self) -> float:
        return float(self.meta["config"]["log_ratio_step"])

    def pair_batch(self, idx: torch.Tensor, max_matches: Optional[int], generator: Optional[torch.Generator]) -> PairBatch:
        assert idx.ndim == 1 and idx.dtype == torch.long and len(idx) > 0, (idx.shape, idx.dtype)
        idx = idx.to(self.device)
        start = self.match_offsets[idx]
        length = self.match_offsets[idx + 1] - start
        longest = int(length.max())
        M = max(1, longest if max_matches is None else min(longest, max_matches))
        if longest > M:
            assert generator is not None, "taking a random part of the matches needs a generator"
            keys = torch.rand(len(idx), longest, generator=generator).to(self.device)
            keys = keys.masked_fill(torch.arange(longest, device=self.device)[None] >= length[:, None], 2.0)
            pos = keys.argsort(1)[:, :M]
        else:
            pos = torch.arange(M, device=self.device)[None].expand(len(idx), M)
        mask = pos < length[:, None]
        g = torch.where(mask, start[:, None] + pos, torch.full_like(pos, self.n_matches))
        m = {k: x[g] for k, x in self.match.items()}
        va, vb = self.pair_va[idx], self.pair_vb[idx]

        def normalized(uv: torch.Tensor, K_inv: torch.Tensor) -> torch.Tensor:
            uv1 = torch.cat([uv.double(), torch.ones_like(uv[..., :1], dtype=torch.float64)], -1)
            return (uv1 @ K_inv.transpose(1, 2))[..., :2].float()

        T_ij = self.T[vb] @ pose_inverse(self.T[va])
        G_ij = self.ref_T[vb] @ pose_inverse(self.ref_T[va])
        f32 = lambda k: m[k].float()  # noqa: E731
        return PairBatch(index=idx, x_i=normalized(m["uv_i"], self.K_inv[va]), x_j=normalized(m["uv_j"], self.K_inv[vb]), mask=mask,
                         conf_i=f32("conf_i"), conf_j=f32("conf_j"), vis_i=f32("vis_i"), vis_j=f32("vis_j"),
                         side=m["side"].long(), depth_i=f32("depth_i"), depth_j=f32("depth_j"),
                         depth_conf_i=f32("depth_conf_i"), depth_conf_j=f32("depth_conf_j"), epe=f32("epe"),
                         focal=(self.focal[va] + self.focal[vb]) / 2,
                         R=T_ij[:, :3, :3], t=T_ij[:, :3, 3], R_ref=G_ij[:, :3, :3], t_ref=G_ij[:, :3, 3],
                         modes_i=self.modes[va], modes_j=self.modes[vb], support_i=self.mode_support[va],
                         support_j=self.mode_support[vb], diagnosis=self.pair_diagnosis[idx])

    def view_batch(self, idx: torch.Tensor) -> ViewBatch:
        assert self.maps, "this store was loaded without the maps; build it with maps=True for the depth corrector"
        assert idx.ndim == 1 and idx.dtype == torch.long and len(idx) > 0, (idx.shape, idx.dtype)
        idx = idx.to(self.device)
        others = self.view_others[idx]
        o = others.clamp_min(0)
        return ViewBatch(index=idx, rgb=self.rgb[idx].float() / 255 - 0.5, depth=self.depth[idx].float(),
                         log_conf=self.log_conf[idx].float(), log_depth_rel=self.log_depth_rel[idx].float(),
                         target=self.target[idx].float(), weight=self.weight[idx].float(), K_inv=self.K_low_inv[idx],
                         T=self.T[idx].float(), other_depth=self.depth[o].float(), other_K=self.K_low[o],
                         other_T=self.T[o].float(), other_present=others >= 0, diagnosis=self.view_diagnosis[idx],
                         other_rgb=self.rgb[o].float() / 255 - 0.5)

    def log_ratio(self, scene: str) -> np.ndarray:
        path = self.log_ratio_files[scene]
        assert os.path.exists(path), f"no full-resolution depth ratios at {path}; rebuild the corrector inputs of scene '{scene}'"
        with np.load(path) as z:
            return z["log_ratio"]


# New - 2026-11-21: every pixel of view a, lifted with D_a and moved into view b: log of its depth there over D_b at the pixel it
# lands on, and whether it lands inside b; the same quantity as pair_maps.cross_consistency, with the inverse intrinsics given
def carried_log_ratio(depth_a: torch.Tensor, depth_b: torch.Tensor, K_inv_a: torch.Tensor, K_b: torch.Tensor, T_ab: torch.Tensor,
                      clamp: float) -> Tuple[torch.Tensor, torch.Tensor]:
    N, h, w = depth_a.shape
    uv = pixel_grid(h, w, dtype=depth_a.dtype, device=depth_a.device).reshape(1, -1, 2)
    rays = torch.cat([uv, torch.ones_like(uv[..., :1])], -1) @ K_inv_a.transpose(1, 2)
    Y = (rays * depth_a.reshape(N, -1, 1)) @ T_ab[:, :3, :3].transpose(1, 2) + T_ab[:, None, :3, 3]
    z = Y[..., 2]
    q = (Y @ K_b.transpose(1, 2))[..., :2] / z.clamp_min(1e-8)[..., None]
    gx, gy = 2 * q[..., 0] / (w - 1) - 1, 2 * q[..., 1] / (h - 1) - 1
    d_b = F.grid_sample(depth_b[:, None], torch.stack([gx, gy], -1).reshape(N, h, w, 2), mode="bilinear", padding_mode="zeros",
                        align_corners=True)[:, 0]
    z = z.reshape(N, h, w)
    inside = (z > 1e-6) & (gx.abs() <= 1).reshape(N, h, w) & (gy.abs() <= 1).reshape(N, h, w) & (depth_a > 0)
    valid = inside & (d_b > 1e-6)
    ratio = torch.log(z.clamp_min(1e-6) / d_b.clamp_min(1e-6)).clamp(-clamp, clamp)
    return torch.where(valid, ratio, torch.zeros_like(ratio)), valid


# New - 2026-11-21: how a view's depth disagrees with the depth of the other views of its tuple
def others_consistency(depth: torch.Tensor, vb: ViewBatch, clamp: float) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    B, O = vb.other_present.shape
    h, w = depth.shape[-2:]
    assert depth.shape == (B, h, w) and vb.other_depth.shape == (B, O, h, w), (depth.shape, vb.other_depth.shape)

    def rep(x: torch.Tensor) -> torch.Tensor:
        return x[:, None].expand(B, O, *x.shape[1:]).reshape(B * O, *x.shape[1:])

    T_ko = vb.other_T.reshape(B * O, 4, 4) @ pose_inverse(rep(vb.T))
    ratio, valid = carried_log_ratio(rep(depth), vb.other_depth.reshape(B * O, h, w), rep(vb.K_inv),
                                     vb.other_K.reshape(B * O, 3, 3), T_ko, clamp)
    ratio = ratio.reshape(B, O, h, w)
    valid = valid.reshape(B, O, h, w) & vb.other_present[:, :, None, None]
    n = valid.sum(1).float()
    mean = (ratio * valid).sum(1) / n.clamp_min(1)
    mean_abs = (ratio.abs() * valid).sum(1) / n.clamp_min(1)
    least = torch.where(valid, ratio.abs(), torch.full_like(ratio, clamp)).min(1).values
    least = torch.where(n > 0, least, torch.zeros_like(least))
    share = n / vb.other_present.sum(1).clamp_min(1)[:, None, None]
    # (B, 4, h, w): mean signed and absolute log ratio, the best-agreeing view, the share of the other views that see the pixel
    channels = torch.stack([mean / clamp, mean_abs / clamp, least / clamp, share], 1)
    covered = (n > 0).float()
    area = covered.sum((1, 2)).clamp_min(1)
    stats = {"consistency_abs": (mean_abs * covered).sum((1, 2)) / area, "consistency_mean": (mean * covered).sum((1, 2)) / area,
             "consistency_covered_frac": covered.mean((1, 2)), "other_views": vb.other_present.sum(1).float()}
    return channels, stats


# New - 2026-12-05: every pixel of view a, lifted with D_a and moved into view b, takes the colour of b where it lands
def warp_rgb(depth_a: torch.Tensor, rgb_b: torch.Tensor, K_inv_a: torch.Tensor, K_b: torch.Tensor, T_ab: torch.Tensor
             ) -> Tuple[torch.Tensor, torch.Tensor]:
    N, h, w = depth_a.shape
    assert rgb_b.shape == (N, 3, h, w), (rgb_b.shape, depth_a.shape)
    uv = pixel_grid(h, w, dtype=depth_a.dtype, device=depth_a.device).reshape(1, -1, 2)
    rays = torch.cat([uv, torch.ones_like(uv[..., :1])], -1) @ K_inv_a.transpose(1, 2)
    Y = (rays * depth_a.reshape(N, -1, 1)) @ T_ab[:, :3, :3].transpose(1, 2) + T_ab[:, None, :3, 3]
    z = Y[..., 2]
    q = (Y @ K_b.transpose(1, 2))[..., :2] / z.clamp_min(1e-8)[..., None]
    gx, gy = 2 * q[..., 0] / (w - 1) - 1, 2 * q[..., 1] / (h - 1) - 1
    warped = F.grid_sample(rgb_b, torch.stack([gx, gy], -1).reshape(N, h, w, 2), mode="bilinear", padding_mode="border",
                           align_corners=True)
    inside = (z.reshape(N, h, w) > 1e-6) & (gx.abs() <= 1).reshape(N, h, w) & (gy.abs() <= 1).reshape(N, h, w) & (depth_a > 0)
    return warped, inside


# New - 2026-12-05: structural dissimilarity (1 - SSIM) / 2 over 3 x 3 windows of images in [0, 1]
def ssim_dissimilarity(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    x, y = F.pad(x, (1, 1, 1, 1), mode="reflect"), F.pad(y, (1, 1, 1, 1), mode="reflect")
    mx, my = F.avg_pool2d(x, 3, 1), F.avg_pool2d(y, 3, 1)
    sx, sy = F.avg_pool2d(x * x, 3, 1) - mx ** 2, F.avg_pool2d(y * y, 3, 1) - my ** 2
    sxy = F.avg_pool2d(x * y, 3, 1) - mx * my
    ssim = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sx + sy + c2))
    return ((1 - ssim) / 2).clamp(0, 1)


# New - 2026-12-05: photometric error of a view's depth against the other views of its tuple: per pixel the smallest error over
# the other views that see it (occlusions leave one view out), mixing structural dissimilarity and absolute colour difference
def photometric_error(depth: torch.Tensor, vb: ViewBatch, ssim_weight: float) -> Tuple[torch.Tensor, torch.Tensor]:
    assert vb.other_rgb is not None, "the view batch carries no images of the other views"
    assert 0 <= ssim_weight <= 1, ssim_weight
    B, O = vb.other_present.shape
    h, w = depth.shape[-2:]

    def rep(x: torch.Tensor) -> torch.Tensor:
        return x[:, None].expand(B, O, *x.shape[1:]).reshape(B * O, *x.shape[1:])

    T_ko = vb.other_T.reshape(B * O, 4, 4) @ pose_inverse(rep(vb.T))
    warped, inside = warp_rgb(rep(depth), vb.other_rgb.reshape(B * O, 3, h, w), rep(vb.K_inv), vb.other_K.reshape(B * O, 3, 3), T_ko)
    target = rep(vb.rgb)
    error = ssim_weight * ssim_dissimilarity(target + 0.5, warped + 0.5).mean(1) + (1 - ssim_weight) * (target - warped).abs().mean(1)
    valid = inside.reshape(B, O, h, w) & vb.other_present[:, :, None, None]
    error = torch.where(valid, error.reshape(B, O, h, w), torch.full_like(error.reshape(B, O, h, w), float("inf")))
    seen = valid.any(1)
    best = error.min(1).values
    return torch.where(seen, best, torch.zeros_like(best)), seen


# New - 2026-12-05: edge-aware smoothness of a per-pixel field: its gradients count less where the image has an edge
def edge_aware_smoothness(field: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
    dx, dy = (field[:, :, 1:] - field[:, :, :-1]).abs(), (field[:, 1:, :] - field[:, :-1, :]).abs()
    ix = (rgb[:, :, :, 1:] - rgb[:, :, :, :-1]).abs().mean(1)
    iy = (rgb[:, :, 1:, :] - rgb[:, :, :-1, :]).abs().mean(1)
    return (dx * torch.exp(-ix)).mean((1, 2)) + (dy * torch.exp(-iy)).mean((1, 2))
