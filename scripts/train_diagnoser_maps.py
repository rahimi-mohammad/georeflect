from __future__ import annotations

import argparse
import dataclasses
import json
import os

import torch

from georeflect.data.locate import config_name, find_files
from georeflect.diagnoser.data import n_folds, scene_table
from georeflect.diagnoser.pair_maps import MapStore
from georeflect.diagnoser.train_maps import DiagnoserMapsConfig, join_store, prepare_maps_fold, train_maps_fold
from georeflect.diagnoser.training import fold_dirname, load_pairs, save_checkpoint
from georeflect.diagnoser.variants import diagnoser_of
from georeflect.runmeta import run_metadata


# New - 2026-11-12: load_pairs takes a list of tuple sets; folds are checked against the splitter's rounds
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--tuples", required=True)
    p.add_argument("--errors-roots", nargs="+", required=True)
    p.add_argument("--evidence-roots", nargs="+", required=True)
    p.add_argument("--maps-roots", nargs="+", required=True, help="searched recursively for <pair_maps>/<tuples>/*.npz")
    p.add_argument("--out-root", required=True)
    p.add_argument("--folds", type=int, nargs="+", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    cfg = DiagnoserMapsConfig.from_json(a.config)
    name, tuples_name = config_name(a.config), config_name(a.tuples)
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True
    # 1. maps for every stored pair, once per process
    files = [f for f in find_files(a.maps_roots, cfg.pair_maps, tuples_name, "*.npz") if not f.endswith(".partial.npz")]
    store = MapStore(files, a.device)
    d = join_store(store, load_pairs(a.errors_roots, a.evidence_roots, cfg.errors, cfg.evidence, [tuples_name]))
    rounds = n_folds(cfg.splitter, scene_table(d), cfg.splitter_params)
    assert all(0 <= f < rounds for f in a.folds), f"folds {a.folds} out of range: '{cfg.splitter}' has {rounds} rounds here"
    for fold in a.folds:
        # 2. split, label and scale per fold, 3. train, 4. save
        data = prepare_maps_fold(d, cfg, fold, a.device)
        print(json.dumps({"diagnoser_maps": name, "fold": fold, "scenes": data.scenes, "thresholds": data.thresholds.values(),
                          "pairs": {s: int(len(y)) for s, y in data.y.items()}, **dataclasses.asdict(cfg)}), flush=True)
        model, history, summary = train_maps_fold(store, cfg, data, fold, a.device)
        out = os.path.join(a.out_root, name, tuples_name, fold_dirname(fold, data.scenes))
        meta = run_metadata(a.config, {**dataclasses.asdict(cfg), "tuples": tuples_name, "fold": fold}, cfg.seed)
        save_checkpoint(os.path.join(out, "checkpoint.pt"), model, cfg, data, fold, summary, meta)
        history.to_csv(os.path.join(out, "history.csv"), index=False)
        with open(os.path.join(out, "train_summary.json"), "w") as f:
            json.dump({"outputs": list(diagnoser_of(dataclasses.asdict(cfg)).outputs), "scenes": data.scenes, "thresholds": data.thresholds.values(), **summary, **meta},
                      f, indent=1)


if __name__ == "__main__":
    main()
