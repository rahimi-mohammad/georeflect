from __future__ import annotations

import argparse
import dataclasses
import json
import os

import torch

from georeflect.data.locate import config_name, find_files
from georeflect.diagnoser.data import deal_out_scenes, fold_of_dir, n_folds, scene_table
from georeflect.diagnoser.training import (DiagnoserConfig, checkpoint_diagnoser, checkpoint_inputs, fold_record,
                                           load_checkpoint, load_pairs, predict_proba, target_arrays, write_eval)
from georeflect.diagnoser.variants import diagnoser_of
from georeflect.diagnosis_analysis import tuple_sets_name
from georeflect.runmeta import run_metadata


# New - 2026-11-12: several tuple sets, read from and written under their names joined with "__and__"
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--tuples", nargs="+", required=True, help="tuples configs; their joined tables are concatenated")
    p.add_argument("--errors-roots", nargs="+", required=True)
    p.add_argument("--evidence-roots", nargs="+", required=True)
    p.add_argument("--run-root", required=True, help="searched recursively for <config>/<tuples>/fold_*/checkpoint.pt")
    p.add_argument("--out-root", required=True)
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # New - 2026-12-05
    p.add_argument("--run-tuples", nargs="+", default=None,
                   help="transfer: tuples configs the rounds were trained on; the scenes of --tuples are dealt out over those rounds")
    a = p.parse_args()
    cfg = DiagnoserConfig.from_json(a.config)
    tuples_names = [config_name(t) for t in a.tuples]
    name, tuples_name = config_name(a.config), tuple_sets_name(tuples_names)
    # New - 2026-11-19: the run root may sit anywhere above the folds, e.g. the inputs of a job that scores older checkpoints
    run_name = tuple_sets_name([config_name(t) for t in a.run_tuples]) if a.run_tuples else tuples_name
    checkpoints = find_files([a.run_root], name, run_name, "fold_*", "checkpoint.pt")
    assert checkpoints, f"no '{name}/{run_name}/fold_*/checkpoint.pt' under {a.run_root}; train first"
    fold_dirs = [os.path.basename(os.path.dirname(c)) for c in checkpoints]
    assert len(set(fold_dirs)) == len(fold_dirs), f"several copies of one fold under {a.run_root}: {checkpoints}; narrow --run-root"
    df = load_pairs(a.errors_roots, a.evidence_roots, cfg.errors, cfg.evidence, tuples_names)
    # New - 2026-12-05: in a transfer every round scores the scenes dealt to it instead of its own held-out scenes
    dealt = deal_out_scenes(df.scene.unique(), [fold_of_dir(c) for c in checkpoints]) if a.run_tuples else None
    rounds = len(checkpoints) if a.run_tuples else n_folds(cfg.splitter, scene_table(df), cfg.splitter_params)
    if len(checkpoints) != rounds:
        print(f"warning: {len(checkpoints)} checkpoints for the {rounds} rounds of '{cfg.splitter}'; the pooled scores "
              "cover only the trained rounds. Train the missing folds with scripts/train_diagnoser.py.", flush=True)
    # New - 2026-11-19: the config names the diagnoser variant; every checkpoint must have been trained as that variant
    expected = diagnoser_of(dataclasses.asdict(cfg)).checkpoint_fields()
    preds, folds, histories, layouts = [], [], [], []
    for path in checkpoints:
        # each fold is scored on its own held-out scenes, with the targets, inputs and scaling stored in its checkpoint
        model, _, th, ck = load_checkpoint(path, a.device)
        variant, inputs = checkpoint_diagnoser(ck), checkpoint_inputs(ck)
        assert variant.checkpoint_fields() == expected, (
            f"{path} was trained as {variant.checkpoint_fields()}, the config says {expected}; retrain or use its config")
        scenes = dealt[fold_of_dir(path)] if dealt is not None else ck["scenes"][a.split]
        if not scenes:
            continue
        X, y, rows = target_arrays(df[df.scene.isin(scenes)], th, inputs, variant)
        prob = predict_proba(model, X, a.device, variant=variant).numpy()
        out, fold, history = fold_record(ck, path, a.split, rows, y.numpy(), prob)
        preds.append(out), folds.append(fold), histories.append(history), layouts.append({"inputs": inputs.name, **inputs.layout()})
    assert all(layout == layouts[0] for layout in layouts), f"the folds were trained on different inputs: {layouts}"
    out_dir = os.path.join(a.out_root, name, tuples_name, a.split)
    write_eval(out_dir, name, preds, folds, histories, variant)
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump({**expected, "input_blocks": layouts[0],
                   **run_metadata(a.config, {**dataclasses.asdict(cfg), "tuples": tuples_name, "split": a.split,
                                             "checkpoints": len(checkpoints), "run_tuples": run_name,
                                             "dealt_scenes": dealt}, cfg.seed)}, f, indent=1)


if __name__ == "__main__":
    main()
