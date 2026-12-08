from __future__ import annotations

import argparse
import json
import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from georeflect.data.locate import config_name, find_files, scene_paths
from georeflect.data.scene import PreparedScene
from georeflect.data.tuples import TuplesConfig
from georeflect.runmeta import run_metadata
from georeflect.trained_correctors.inputs import InputStore
from georeflect.trained_correctors.pipeline import load_diagnosis
from georeflect.trained_correctors.training import TrainedCorrectorConfig, load_checkpoint
from georeflect.trained_correctors.variants import PAIR, TrainedCorrector

# the exported edit must give the error that the scored tables list for the item: relative and absolute slack
RELATIVE_TOLERANCE, ABSOLUTE_TOLERANCE = 0.02, 0.005
# mean grey-level gap allowed between the stored low-resolution image and the full image averaged down to it
MAX_IMAGE_GAP = 12.0


def _np(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


# New - 2026-11-22: one item through the match corrector: every match with its error and whether it is kept
@torch.no_grad()
def match_edit(corrector: TrainedCorrector, store: InputStore, row: int) -> Tuple[dict, dict]:
    idx = torch.tensor([row], dtype=torch.long)
    b = store.pair_batch(idx, None, None)
    p = torch.sigmoid(corrector.logits(b))
    keep = (p >= corrector.p.keep_threshold) & b.mask
    out = corrector.measure(b, keep, p)
    s, e = int(store.match_offsets[row]), int(store.match_offsets[row + 1])
    assert b.mask.shape[1] == e - s and bool(b.mask.all()), (tuple(b.mask.shape), e - s)
    proposed = bool(out["proposed"][0] > 0)
    kept = _np(keep[0]) if proposed else np.ones(e - s, bool)
    arrays = {"uv_i": _np(store.match["uv_i"][s:e]).astype(np.float32), "uv_j": _np(store.match["uv_j"][s:e]).astype(np.float32),
              "epe": _np(store.match["epe"][s:e]).astype(np.float32), "keep": kept, "probability": _np(p[0]).astype(np.float32),
              "outlier_px": np.float32(corrector.outlier_px),
              # New - 2026-11-22: what the reference match of a point needs: the view its point was chosen in, and the reference pose
              "side": _np(store.match["side"][s:e]).astype(np.int8), "R_reference": _np(b.R_ref[0]).astype(np.float64),
              "t_reference": _np(b.t_ref[0]).astype(np.float64)}
    return arrays, {"proposed": proposed, "error_before": float(out["error_before"][0]), "error_after": float(out["error_after"][0])}


# New - 2026-11-22: one item through a pose corrector: the relative pose before and after its edit, and the reference
@torch.no_grad()
def pose_edit(corrector: TrainedCorrector, store: InputStore, row: int) -> Tuple[dict, dict]:
    idx = torch.tensor([row], dtype=torch.long)
    b = store.pair_batch(idx, None, None)
    w, d, v, damping = corrector.learned(b, b.R.float(), b.t.float())
    out = corrector.measure(b, w, d, v, damping, learned=True)
    step = corrector.solve(b, b.R, b.t, w, d, v, damping)
    R1, t1 = corrector.after(b.R, b.t, step)
    again = float(corrector.error(R1, t1, b, smooth=False)[0])
    assert abs(again - float(out["error_after"][0])) < 1e-6, (again, float(out["error_after"][0]))
    arrays = {"R_before": _np(b.R[0]).astype(np.float64), "t_before": _np(b.t[0]).astype(np.float64), "R_after": _np(R1[0]).astype(np.float64),
              "t_after": _np(t1[0]).astype(np.float64), "R_reference": _np(b.R_ref[0]).astype(np.float64),
              "t_reference": _np(b.t_ref[0]).astype(np.float64), "match_weight": _np(w[0]).astype(np.float32)}
    return arrays, {"proposed": bool(out["proposed"][0] > 0), "error_before": float(out["error_before"][0]),
                    "error_after": float(out["error_after"][0]), "step_deg": float(out["step_deg"][0])}


# New - 2026-11-22: one view through the depth corrector: its log-depth step at the full resolution and the stored log(D_ref / (s D))
@torch.no_grad()
def depth_edit(corrector: TrainedCorrector, store: InputStore, row: int) -> Tuple[dict, dict]:
    idx = torch.tensor([row], dtype=torch.long)
    vb = store.view_batch(idx)
    delta, _ = corrector.delta(vb, torch.zeros_like(vb.depth))
    H, W = store.full_hw
    up = F.interpolate(delta[:, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    view = store.views.iloc[row]
    ratio = store.log_ratio(view.scene)[int(view.scene_view)]
    assert ratio.shape == (H, W) and ratio.dtype == np.int16, (ratio.shape, ratio.dtype)
    out = corrector.propose(store, idx, torch.from_numpy(ratio[None]).to(store.device))
    arrays = {"log_step": _np(up).astype(np.float32), "log_ratio": ratio, "log_ratio_step": np.float64(store.log_ratio_step),
              "log_step_low": _np(delta[0]).astype(np.float32)}
    return arrays, {"proposed": True, "error_before": float(out["error_before"][0]), "error_after": float(out["error_after"][0])}


EDITS = {"match": match_edit, "rotation": pose_edit, "translation": pose_edit, "depth": depth_edit}


def image_gap(full: np.ndarray, low: torch.Tensor) -> float:
    x = torch.from_numpy(full).permute(2, 0, 1)[None].float()
    down = F.interpolate(x, size=tuple(low.shape[-2:]), mode="area")[0]
    return float((down - low.float().cpu()).abs().mean())


# New - 2026-11-22: runs the trained correctors on the items named in a config and saves what a picture of each edit needs
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="corrector examples config: the items to export")
    p.add_argument("--corrector-configs", nargs="+", required=True, help="one trained corrector config per variable of the examples")
    p.add_argument("--tuples", required=True)
    p.add_argument("--inputs-roots", nargs="+", required=True, help="searched recursively for <corrector inputs>/<tuples>/*.npz")
    p.add_argument("--run-roots", nargs="+", required=True, help="searched recursively for <corrector config>/<tuples>/fold_*/checkpoint.pt")
    p.add_argument("--diagnosis-roots", nargs="*", default=[])
    p.add_argument("--data-roots", nargs="+", required=True, help="searched recursively for <prepared>/scenes")
    p.add_argument("--out-root", required=True)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    with open(a.config) as f:
        ecfg = json.load(f)
    name, tuples_name = config_name(a.config), config_name(a.tuples)
    assert ecfg["tuples"] == tuples_name, f"the examples were picked on '{ecfg['tuples']}', not on '{tuples_name}'"
    cfgs: Dict[str, Tuple[str, TrainedCorrectorConfig]] = {}
    for path in a.corrector_configs:
        c = TrainedCorrectorConfig.from_json(path)
        assert c.variable not in cfgs, f"two configs for the {c.variable} corrector; give one per variable"
        cfgs[c.variable] = (config_name(path), c)
    examples = ecfg["examples"]
    missing = sorted({e["variable"] for e in examples} - set(cfgs))
    assert not missing, f"no corrector config for {missing}; pass one with --corrector-configs"
    inputs = {c.inputs for _, c in cfgs.values()}
    assert len(inputs) == 1, f"the configs read different corrector inputs {sorted(inputs)}"
    scenes = sorted({e["scene"] for e in examples})
    files = [f for f in find_files(a.inputs_roots, inputs.pop(), tuples_name, "*.npz") if os.path.splitext(os.path.basename(f))[0] in scenes]
    assert len(files) == len(scenes), f"corrector inputs found for {len(files)} of the scenes {scenes}"
    store = InputStore(files, a.device, maps=True)
    specs = {json.dumps(c.diagnosis, sort_keys=True) for _, c in cfgs.values() if c.diagnosis}
    assert len(specs) <= 1, f"the configs name different diagnoses {sorted(specs)}"
    if specs:
        spec = next(c for _, c in cfgs.values() if c.diagnosis).spec()
        store.attach_diagnosis(load_diagnosis(a.diagnosis_roots, spec, tuples_name), spec)
    paths = scene_paths(a.data_roots, TuplesConfig.from_json(a.tuples).prepared)
    out = os.path.join(a.out_root, name, tuples_name)
    os.makedirs(out, exist_ok=True)
    frames = store.views.frame.to_numpy()
    loaded: Dict[str, PreparedScene] = {}
    rows = []
    for e in examples:
        cname, _ = cfgs[e["variable"]]
        found = find_files(a.run_roots, cname, tuples_name, f"fold_{e['fold']}__*", "checkpoint.pt")
        assert len(found) == 1, f"expected one checkpoint of '{cname}' for fold {e['fold']} under {a.run_roots}, found {found}"
        corrector, ck = load_checkpoint(found[0], a.device)
        assert e["scene"] in ck["scenes"]["test"], f"{found[0]} does not hold out scene '{e['scene']}': {ck['scenes']['test']}"
        corrector.check_diagnosis(store)
        # 1. the row of the item, 2. its edit, 3. the images and the reference the picture needs
        pair = corrector.level == PAIR
        t = store.pairs if pair else store.views
        hit = (t.scene == e["scene"]) & (t.tuple_name == e["tuple_name"])
        hit &= ((t.view_i == e["view_i"]) & (t.view_j == e["view_j"])) if pair else (t["view"] == e["view"])
        assert int(hit.sum()) == 1, f"{e['name']}: {int(hit.sum())} rows match"
        row = int(np.flatnonzero(hit.to_numpy())[0])
        arrays, numbers = EDITS[e["variable"]](corrector, store, row)
        if e["scene"] not in loaded:
            loaded = {e["scene"]: PreparedScene.load(paths[e["scene"]])}
        sc = loaded[e["scene"]]
        views = [int(store.pair_va[row]), int(store.pair_vb[row])] if pair else [row]
        gaps = []
        for tag, v in zip(("i", "j"), views):
            f = int(frames[v])
            arrays.update({f"image_{tag}": sc.images[f], f"K_{tag}": sc.K[f].astype(np.float64),
                           f"reference_depth_{tag}": sc.gt_depth[f].astype(np.float32), f"frame_{tag}": np.int64(f)})
            gaps.append(image_gap(sc.images[f], store.rgb[v]))
        slack = ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * abs(e["error_after"])
        agrees = abs(numbers["error_after"] - e["error_after"]) <= slack and abs(numbers["error_before"] - e["error_before"]) <= slack
        np.savez_compressed(os.path.join(out, f"{e['name']}.npz"), **arrays)
        rows.append({"name": e["name"], "variable": e["variable"], "outcome": e["outcome"], "scene": e["scene"], "tuple_name": e["tuple_name"],
                     "view_i": e["view_i"], "view_j": e["view_j"], "view": e["view"], "fold": e["fold"], **numbers,
                     "listed_error_before": e["error_before"], "listed_error_after": e["error_after"], "agrees_with_the_tables": int(agrees),
                     "image_gap": max(gaps), "checkpoint": found[0]})
        print(json.dumps({k: rows[-1][k] for k in ("name", "error_before", "error_after", "listed_error_after", "agrees_with_the_tables",
                                                    "image_gap")}), flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out, "examples.csv"), index=False)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(run_metadata(a.config, {"examples": ecfg, "tuples": tuples_name, "corrector_configs": {v: n for v, (n, _) in cfgs.items()}},
                               None), f, indent=1)
    bad = table[table.agrees_with_the_tables == 0].name.tolist()
    assert not bad, f"the exported edits of {bad} do not give the errors listed in {a.config}; check that --run-roots holds the scored checkpoints"
    far = table[table.image_gap > MAX_IMAGE_GAP].name.tolist()
    assert not far, f"the full images of {far} do not match the stored low-resolution images; check the frame indices and --data-roots"


if __name__ == "__main__":
    main()
