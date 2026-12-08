from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os

import numpy as np
import torch

from georeflect.data.locate import config_name, find_files
from georeflect.diagnoser.data import n_folds, scene_table
from georeflect.diagnoser.pair_maps import MapStore
from georeflect.diagnoser.train_maps import DiagnoserMapsConfig, join_store, predict_logits
from georeflect.diagnoser.training import checkpoint_diagnoser, fold_record, load_checkpoint, load_pairs, row_keys, write_eval
from georeflect.diagnosis_analysis import require_columns
from georeflect.runmeta import run_metadata


# New - 2026-11-12: load_pairs takes a list of tuple sets; missing rounds are reported
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--tuples", required=True)
    p.add_argument("--errors-roots", nargs="+", required=True)
    p.add_argument("--evidence-roots", nargs="+", required=True)
    p.add_argument("--maps-roots", nargs="+", required=True)
    p.add_argument("--run-root", required=True, help="where train_diagnoser_maps.py wrote its folds")
    p.add_argument("--out-root", required=True)
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    cfg = DiagnoserMapsConfig.from_json(a.config)
    name, tuples_name = config_name(a.config), config_name(a.tuples)
    checkpoints = sorted(glob.glob(os.path.join(a.run_root, name, tuples_name, "fold_*", "checkpoint.pt")))
    assert checkpoints, f"no checkpoints under {a.run_root}/{name}/{tuples_name}; train first"
    files = [f for f in find_files(a.maps_roots, cfg.pair_maps, tuples_name, "*.npz") if not f.endswith(".partial.npz")]
    store = MapStore(files, a.device)
    d = join_store(store, load_pairs(a.errors_roots, a.evidence_roots, cfg.errors, cfg.evidence, [tuples_name]))
    rounds = n_folds(cfg.splitter, scene_table(d), cfg.splitter_params)
    if len(checkpoints) != rounds:
        print(f"warning: {len(checkpoints)} checkpoints for the {rounds} rounds of '{cfg.splitter}'; the pooled scores "
              "cover only the trained rounds. Train the missing folds with scripts/train_diagnoser_maps.py.", flush=True)
    preds, folds, histories = [], [], []
    for path in checkpoints:
        # each fold on its own held-out scenes, with the labels and scaling stored in its checkpoint
        model, transform, th, ck = load_checkpoint(path, a.device)
        # New - 2026-12-05: targets and probabilities from the checkpoint's diagnoser variant
        variant = checkpoint_diagnoser(ck)
        part = d[d.scene.isin(ck["scenes"][a.split])]
        y, keep = variant.targets(part, th)
        part = part[keep]
        scalars = transform(part[require_columns(part, transform.features, "the checkpoint's scalar scaling")]
                            .to_numpy(float)).to(a.device)
        idx = torch.from_numpy(part.pair_index.to_numpy(np.int64))
        prob = variant.probabilities(predict_logits(model, store, idx, scalars, cfg.consistency_clamp, cfg.batch_size)).cpu().numpy()
        out, fold, history = fold_record(ck, path, a.split, row_keys(part), y, prob)
        preds.append(out), folds.append(fold), histories.append(history)
    out_dir = os.path.join(a.out_root, name, tuples_name, a.split)
    write_eval(out_dir, name, preds, folds, histories, variant)
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(run_metadata(a.config, {**dataclasses.asdict(cfg), "tuples": tuples_name, "split": a.split,
                                          "checkpoints": len(checkpoints)}, cfg.seed), f, indent=1)


if __name__ == "__main__":
    main()
