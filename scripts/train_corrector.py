from __future__ import annotations

import argparse
import cProfile
import dataclasses
import io
import json
import os
import pstats

import torch

from georeflect.data.locate import config_name, find_files
from georeflect.diagnoser.data import n_folds
from georeflect.runmeta import run_metadata
from georeflect.trained_correctors.inputs import InputStore
from georeflect.trained_correctors.pipeline import load_diagnosis
from georeflect.trained_correctors.training import (TrainedCorrectorConfig, fold_dirname, initialize_from, keep_start_round,
                                                    make_corrector, round_data, save_checkpoint, train_round)
from georeflect.trained_correctors.variants import VIEW


# New - 2026-11-21: several configs share one store; each is trained for the given rounds
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="+", required=True, help="trained corrector configs, trained one after the other")
    p.add_argument("--tuples", required=True)
    p.add_argument("--inputs-roots", nargs="+", required=True, help="searched recursively for <corrector inputs>/<tuples>/*.npz")
    p.add_argument("--out-root", required=True)
    # New - 2026-11-22
    p.add_argument("--diagnosis-roots", nargs="*", default=[],
                   help="searched recursively for <diagnoser config>/<tuples>/test/predictions.csv; needed by configs with a 'diagnosis'")
    p.add_argument("--init-roots", nargs="*", default=[],
                   help="searched recursively for the checkpoints of the configs named by 'init_from'")
    p.add_argument("--folds", type=int, nargs="*", default=None, help="default: every round of the splitter")
    p.add_argument("--smoke-epochs", type=int, default=None, help="cap on the epochs, for a run that only checks the code")
    p.add_argument("--profile", action="store_true", help="print where the time of each round goes; set CUDA_LAUNCH_BLOCKING=1 with it")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    cfgs = [TrainedCorrectorConfig.from_json(c) for c in a.configs]
    inputs = {c.inputs for c in cfgs}
    assert len(inputs) == 1, f"the configs read different corrector inputs {sorted(inputs)}; train them in separate calls"
    tuples_name = config_name(a.tuples)
    # the fastest convolution routines; runs are seeded but not bit-identical on a GPU
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = True, False
    files = find_files(a.inputs_roots, cfgs[0].inputs, tuples_name, "*.npz")
    store = InputStore(files, a.device, maps=any(c.level() == VIEW for c in cfgs))
    # New - 2026-11-22: one diagnosis for the whole store
    specs = {json.dumps(c.diagnosis, sort_keys=True) for c in cfgs if c.diagnosis}
    assert len(specs) <= 1, f"the configs name different diagnoses {sorted(specs)}; train them in separate calls"
    if specs:
        spec = next(c for c in cfgs if c.diagnosis).spec()
        store.attach_diagnosis(load_diagnosis(a.diagnosis_roots, spec, tuples_name), spec)
    for path, cfg in zip(a.configs, cfgs):
        name = config_name(path)
        rounds = n_folds(cfg.splitter, store.scene_table(), cfg.splitter_params)
        folds = list(range(rounds)) if a.folds is None else a.folds
        assert all(0 <= f < rounds for f in folds), f"folds {folds} out of range: '{cfg.splitter}' has {rounds} rounds here"
        for fold in folds:
            # 1. split and label, 2. train, 3. save
            corrector = make_corrector(cfg, store).to(a.device)
            data = round_data(store, corrector, cfg, fold)
            start = initialize_from(corrector, a.init_roots, cfg.init_from, tuples_name, fold, data.scenes, a.device) if cfg.init_from else {}
            print(json.dumps({"trained_corrector": name, "fold": fold, "scenes": data.scenes, "smoke_epochs": a.smoke_epochs, **start,
                              "rows": {"train_natural": len(data.natural["train"]), "train_pool": len(data.pool["train"]),
                                       "val_natural": len(data.natural["val"]), "val_pool": len(data.pool["val"]),
                                       "test": len(data.test)}, **dataclasses.asdict(cfg)}), flush=True)
            # New - 2026-11-21: with --profile, the functions that take the time of this round
            profiler = cProfile.Profile() if a.profile else None
            if profiler is not None:
                profiler.enable()
            # New - 2026-11-27
            if cfg.init_from and not (len(data.natural["train"]) and len(data.natural["val"])):
                history, summary = keep_start_round(corrector, data, fold, cfg.variable)
            else:
                history, summary = train_round(store, cfg, corrector, data, fold, a.smoke_epochs)
            if profiler is not None:
                profiler.disable()
                text = io.StringIO()
                pstats.Stats(profiler, stream=text).sort_stats("cumulative").print_stats(45)
                print(text.getvalue(), flush=True)
            out = os.path.join(a.out_root, name, tuples_name, fold_dirname(fold, data.scenes))
            meta = run_metadata(path, {**dataclasses.asdict(cfg), "tuples": tuples_name, "fold": fold,
                                       "smoke_epochs": a.smoke_epochs}, cfg.seed)
            save_checkpoint(os.path.join(out, "checkpoint.pt"), corrector, cfg, data.scenes, fold, summary, meta)
            history.to_csv(os.path.join(out, "history.csv"), index=False)
            with open(os.path.join(out, "train_summary.json"), "w") as f:
                json.dump({"scenes": data.scenes, **summary, **start, **meta}, f, indent=1)
            print(json.dumps({"trained_corrector": name, "fold": fold, **summary}), flush=True)


if __name__ == "__main__":
    main()
