from __future__ import annotations

import argparse
import dataclasses
import json
import os

import torch

from georeflect.data.locate import config_name
from georeflect.diagnoser.data import n_folds, scene_table
from georeflect.diagnoser.training import (DiagnoserConfig, fold_dirname, load_pairs, prepare_fold, save_checkpoint,
                                           train_fold)
from georeflect.diagnoser.variants import diagnoser_of
from georeflect.diagnosis_analysis import tuple_sets_name
from georeflect.runmeta import run_metadata


# New - 2026-11-12: several tuple sets train one diagnoser; its folder is named after all of them, joined with "__and__"
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--tuples", nargs="+", required=True, help="tuples configs; their joined tables are concatenated")
    p.add_argument("--errors-roots", nargs="+", required=True)
    p.add_argument("--evidence-roots", nargs="+", required=True)
    p.add_argument("--out-root", required=True)
    # New - 2026-11-12: several rounds in one process share one table load
    p.add_argument("--fold", type=int, nargs="+", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    cfg = DiagnoserConfig.from_json(a.config)
    tuples_names = [config_name(t) for t in a.tuples]
    name, tuples_name = config_name(a.config), tuple_sets_name(tuples_names)
    df = load_pairs(a.errors_roots, a.evidence_roots, cfg.errors, cfg.evidence, tuples_names)
    rounds = n_folds(cfg.splitter, scene_table(df), cfg.splitter_params)
    bad = [f for f in a.fold if not 0 <= f < rounds]
    assert not bad, f"folds {bad} out of range: splitter '{cfg.splitter}' has {rounds} rounds on these scenes"
    for fold in a.fold:
        train_one(cfg, df, fold, rounds, name, tuples_name, a)


# New - 2026-11-12
def train_one(cfg: DiagnoserConfig, df, fold: int, rounds: int, name: str, tuples_name: str, a) -> None:
    # 1. split by scene, label, scale
    data = prepare_fold(df, cfg, fold)
    # New - 2026-11-19: the variant's own fields (classes, or target order and decision thresholds) and the input blocks
    variant = diagnoser_of(dataclasses.asdict(cfg))
    described = {**variant.checkpoint_fields(), "input_blocks": data.inputs.layout()}
    print(json.dumps({"diagnoser_config": name, "tuples": tuples_name, "fold": fold, "rounds": rounds, "device": a.device,
                      **dataclasses.asdict(cfg), **described, "scenes": data.scenes, "thresholds": data.thresholds.values(),
                      "pairs": {s: int(len(y)) for s, y in data.y.items()}}), flush=True)
    # 2. train with validation, 3. save
    model, history, summary = train_fold(cfg, data, fold, a.device)
    out = os.path.join(a.out_root, name, tuples_name, fold_dirname(fold, data.scenes))
    meta = run_metadata(a.config, {**dataclasses.asdict(cfg), "tuples": tuples_name, "fold": fold}, cfg.seed)
    save_checkpoint(os.path.join(out, "checkpoint.pt"), model, cfg, data, fold, summary, meta)
    history.to_csv(os.path.join(out, "history.csv"), index=False)
    with open(os.path.join(out, "train_summary.json"), "w") as f:
        json.dump({**described, "scenes": data.scenes, "thresholds": data.thresholds.values(), **summary, **meta}, f, indent=1)
    kept = ("best_epoch", f"best_val_{variant.selection}", "epochs_run")
    print(json.dumps({"fold": fold, "test": data.scenes["test"], **{k: summary[k] for k in kept}}), flush=True)


if __name__ == "__main__":
    main()
