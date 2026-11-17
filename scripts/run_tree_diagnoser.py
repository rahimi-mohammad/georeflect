from __future__ import annotations

import argparse
import dataclasses
import json
import os

import pandas as pd

from georeflect.data.locate import config_name
from georeflect.diagnoser.data import CLASSES, n_folds, scene_table
from georeflect.diagnoser.training import classification_metrics, fold_dirname, load_pairs, write_eval
from georeflect.diagnoser.trees import TreeDiagnoserConfig, fit_tree_round, predict_six_way, prepare_tree_round, save_tree_round
from georeflect.diagnosis_analysis import tuple_sets_name
from georeflect.runmeta import run_metadata


# New - 2026-11-12: every round of the splitter in one process; scores in the same tables as eval_diagnoser.py
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="configs/diagnoser_trees/*.json")
    p.add_argument("--tuples", nargs="+", required=True, help="tuples configs; their joined tables are concatenated")
    p.add_argument("--errors-roots", nargs="+", required=True)
    p.add_argument("--evidence-roots", nargs="+", required=True)
    p.add_argument("--out-root", required=True)
    p.add_argument("--split", default="test", choices=["val", "test"])
    a = p.parse_args()
    cfg = TreeDiagnoserConfig.from_json(a.config)
    tuples_names = [config_name(t) for t in a.tuples]
    name, tuples_name = config_name(a.config), tuple_sets_name(tuples_names)
    df = load_pairs(a.errors_roots, a.evidence_roots, cfg.errors, cfg.evidence, tuples_names)
    rounds = n_folds(cfg.splitter, scene_table(df), cfg.splitter_params)
    print(json.dumps({"tree_diagnoser": name, "tuples": tuples_name, "rounds": rounds, "pairs": len(df),
                      **dataclasses.asdict(cfg)}), flush=True)
    out = os.path.join(a.out_root, name, tuples_name)
    preds, folds, histories = [], [], []
    for fold in range(rounds):
        # 1. split, label, fit; 2. save the round; 3. score its held-out scenes
        data = prepare_tree_round(df, cfg, fold)
        model, summary = fit_tree_round(cfg, data)
        meta = run_metadata(a.config, {**dataclasses.asdict(cfg), "tuples": tuples_name, "fold": fold}, cfg.seed)
        save_tree_round(os.path.join(out, "rounds", fold_dirname(fold, data.scenes), "model.joblib"), model, cfg, data,
                        fold, summary, meta)
        prob = predict_six_way(model, data.X[a.split])
        pred = data.rows[a.split].assign(fold=fold, label=data.y[a.split], prediction=prob.argmax(1))
        for k, c in enumerate(CLASSES):
            pred[f"p_{c}"] = prob[:, k]
        preds.append(pred)
        folds.append({"fold": fold, "scenes": " ".join(data.scenes[a.split]), "n_iter": summary["n_iter"],
                      **classification_metrics(data.y[a.split], prob.argmax(1))})
        histories.append(pd.DataFrame([{"fold": fold, "test_scenes": " ".join(data.scenes["test"]), **summary,
                                        "train_class_counts": json.dumps(summary["train_class_counts"])}]))
        print(json.dumps({"fold": fold, "test": data.scenes["test_name"], "val_macro_f1": round(summary["val_macro_f1"], 4),
                          f"{a.split}_macro_f1": round(folds[-1]["macro_f1"], 4)}), flush=True)
    out_dir = os.path.join(out, a.split)
    write_eval(out_dir, name, preds, folds, histories)
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(run_metadata(a.config, {**dataclasses.asdict(cfg), "tuples": tuples_name, "split": a.split,
                                          "rounds": rounds}, cfg.seed), f, indent=1)


if __name__ == "__main__":
    main()
