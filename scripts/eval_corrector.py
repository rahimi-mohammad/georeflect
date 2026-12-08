from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os

import pandas as pd
import torch

from georeflect.data.locate import config_name, find_files
from georeflect.diagnoser.data import deal_out_scenes, fold_of_dir, n_folds
from georeflect.runmeta import run_metadata
from georeflect.trained_correctors.inputs import InputStore
from georeflect.trained_correctors.pipeline import load_diagnosis
from georeflect.trained_correctors.tables import summarize_examples
from georeflect.trained_correctors.training import TrainedCorrectorConfig, load_checkpoint, propose_rows, rows_of_scenes
from georeflect.trained_correctors.variants import VIEW


# New - 2026-11-21: every round's corrector on its own held-out scenes; one row per pair (or view) with the error before and after
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="+", required=True)
    p.add_argument("--tuples", required=True)
    p.add_argument("--inputs-roots", nargs="+", required=True)
    p.add_argument("--run-root", required=True, help="where scripts/train_corrector.py wrote its rounds")
    p.add_argument("--out-root", required=True)
    p.add_argument("--diagnosis-roots", nargs="*", default=[],
                   help="searched recursively for <diagnoser config>/<tuples>/test/predictions.csv; needed by configs with a 'diagnosis'")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # New - 2026-12-05
    p.add_argument("--run-tuples", default=None,
                   help="transfer: tuples config the rounds were trained on; the scenes of --tuples are dealt out over those rounds")
    a = p.parse_args()
    cfgs = [TrainedCorrectorConfig.from_json(c) for c in a.configs]
    inputs = {c.inputs for c in cfgs}
    assert len(inputs) == 1, f"the configs read different corrector inputs {sorted(inputs)}; score them in separate calls"
    tuples_name = config_name(a.tuples)
    files = find_files(a.inputs_roots, cfgs[0].inputs, tuples_name, "*.npz")
    store = InputStore(files, a.device, maps=any(c.level() == VIEW for c in cfgs))
    # New - 2026-11-22
    specs = {json.dumps(c.diagnosis, sort_keys=True) for c in cfgs if c.diagnosis}
    assert len(specs) <= 1, f"the configs name different diagnoses {sorted(specs)}; score them in separate calls"
    if specs:
        spec = next(c for c in cfgs if c.diagnosis).spec()
        store.attach_diagnosis(load_diagnosis(a.diagnosis_roots, spec, tuples_name), spec)
    for path, cfg in zip(a.configs, cfgs):
        name = config_name(path)
        # New - 2026-12-05: a transfer reads the rounds of another tuples set, from any kernel under the run root
        if a.run_tuples:
            checkpoints = find_files([a.run_root], name, config_name(a.run_tuples), "fold_*", "checkpoint.pt")
            folds_found = [fold_of_dir(c) for c in checkpoints]
            assert len(set(folds_found)) == len(folds_found), f"several copies of one round under {a.run_root}: {checkpoints}"
            dealt = deal_out_scenes(store.scene_table().scene, folds_found)
        else:
            checkpoints = sorted(glob.glob(os.path.join(a.run_root, name, tuples_name, "fold_*", "checkpoint.pt")))
            dealt = None
        assert checkpoints, f"no checkpoints under {a.run_root} for {name}; run scripts/train_corrector.py first"
        rounds = len(checkpoints) if dealt is not None else n_folds(cfg.splitter, store.scene_table(), cfg.splitter_params)
        if len(checkpoints) != rounds:
            print(f"warning: {len(checkpoints)} checkpoints for the {rounds} rounds of '{cfg.splitter}'; the table covers only "
                  "the trained rounds. Train the missing folds with scripts/train_corrector.py.", flush=True)
        parts, folds, histories = [], [], []
        cutoff = None
        for ck_path in checkpoints:
            corrector, ck = load_checkpoint(ck_path, a.device)
            cutoff = corrector.cutoff
            scenes = dealt[fold_of_dir(ck_path)] if dealt is not None else ck["scenes"]["test"]
            if not scenes:
                continue
            rows = propose_rows(corrector, store, rows_of_scenes(store, corrector, scenes), a.batch_size)
            parts.append(rows.assign(fold=ck["fold"], test_name=ck["scenes"]["test_name"]))
            folds.append({"fold": ck["fold"], "test_name": ck["scenes"]["test_name"], "test_scenes": " ".join(scenes),
                          "val_scenes": " ".join(ck["scenes"]["val"]), "rows": len(rows), **ck["summary"]["rows"],
                          **{k: ck["summary"][k] for k in ("best_epoch", "best_val_loss", "epochs_run", "seconds", "parameters")}})
            histories.append(pd.read_csv(os.path.join(os.path.dirname(ck_path), "history.csv")).assign(fold=ck["fold"]))
        examples = pd.concat(parts, ignore_index=True)
        out = os.path.join(a.out_root, name, tuples_name)
        os.makedirs(out, exist_ok=True)
        examples.to_csv(os.path.join(out, "examples.csv"), index=False)
        pd.DataFrame(folds).to_csv(os.path.join(out, "folds.csv"), index=False)
        pd.concat(histories, ignore_index=True).to_csv(os.path.join(out, "histories.csv"), index=False)
        summary = summarize_examples(examples, cfg.variable, cfg.corrector, cutoff)
        summary.to_csv(os.path.join(out, "summary.csv"), index=False)
        with open(os.path.join(out, "meta.json"), "w") as f:
            json.dump(run_metadata(path, {**dataclasses.asdict(cfg), "tuples": tuples_name, "checkpoints": len(checkpoints),
                                          "run_tuples": config_name(a.run_tuples) if a.run_tuples else tuples_name,
                                          "cutoff": cutoff}, cfg.seed), f, indent=1)
        print(pd.DataFrame(folds).to_string(index=False, float_format=lambda x: f"{x:.4g}"), flush=True)
        print(summary.to_string(index=False, float_format=lambda x: f"{x:.3g}"), flush=True)


if __name__ == "__main__":
    main()
