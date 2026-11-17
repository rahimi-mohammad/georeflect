from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os

import torch

from georeflect.data.locate import config_name
from georeflect.diagnoser.data import n_folds, scene_table
from georeflect.diagnoser.training import (DiagnoserConfig, fold_record, labeled_arrays, load_checkpoint, load_pairs,
                                           predict_proba, write_eval)
from georeflect.diagnosis_analysis import tuple_sets_name
from georeflect.runmeta import run_metadata


# New - 2026-11-12: several tuple sets, read from and written under their names joined with "__and__"
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--tuples", nargs="+", required=True, help="tuples configs; their joined tables are concatenated")
    p.add_argument("--errors-roots", nargs="+", required=True)
    p.add_argument("--evidence-roots", nargs="+", required=True)
    p.add_argument("--run-root", required=True, help="where train_diagnoser.py wrote its folds")
    p.add_argument("--out-root", required=True)
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    cfg = DiagnoserConfig.from_json(a.config)
    tuples_names = [config_name(t) for t in a.tuples]
    name, tuples_name = config_name(a.config), tuple_sets_name(tuples_names)
    checkpoints = sorted(glob.glob(os.path.join(a.run_root, name, tuples_name, "fold_*", "checkpoint.pt")))
    assert checkpoints, f"no checkpoints under {a.run_root}/{name}/{tuples_name}; train first"
    df = load_pairs(a.errors_roots, a.evidence_roots, cfg.errors, cfg.evidence, tuples_names)
    rounds = n_folds(cfg.splitter, scene_table(df), cfg.splitter_params)
    if len(checkpoints) != rounds:
        print(f"warning: {len(checkpoints)} checkpoints for the {rounds} rounds of '{cfg.splitter}'; the pooled scores "
              "cover only the trained rounds. Train the missing folds with scripts/train_diagnoser.py.", flush=True)
    preds, folds, histories = [], [], []
    for path in checkpoints:
        # each fold is scored on its own held-out scenes, with the labels and scaling stored in its checkpoint
        model, transform, th, ck = load_checkpoint(path, a.device)
        X, y, rows = labeled_arrays(df[df.scene.isin(ck["scenes"][a.split])], th, transform, ck["config"]["labeler"])
        out, fold, history = fold_record(ck, path, a.split, rows, y.numpy(), predict_proba(model, X, a.device).numpy())
        preds.append(out), folds.append(fold), histories.append(history)
    out_dir = os.path.join(a.out_root, name, tuples_name, a.split)
    write_eval(out_dir, name, preds, folds, histories)
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(run_metadata(a.config, {**dataclasses.asdict(cfg), "tuples": tuples_name, "split": a.split,
                                          "checkpoints": len(checkpoints)}, cfg.seed), f, indent=1)


if __name__ == "__main__":
    main()
