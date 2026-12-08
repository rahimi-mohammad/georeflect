from __future__ import annotations

import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# New - 2026-11-27: the backbones whose outputs the correctors read; every name below starts with the backbone's label
BACKBONES = ["vggt_1b", "vggt_omega_416"]
THRESHOLDS = {"kind": "absolute", "depth_abs_rel": 0.05, "rotation_deg": 2.0, "translation_direction_deg": 5.0,
              "match_outlier_frac": 0.2}
# New - 2026-11-21: the scene-disjoint rounds of each dataset, as the diagnoser configs have them
SPLITS = {
    "eth3d": ("leave_one_scene_out_of_dataset", {"test_dataset": "eth3d", "train_datasets": ["eth3d"], "n_val_scenes": 2},
              "test_eth3d__train_eth3d"),
    "scannetpp": ("scene_groups_of_dataset", {"test_dataset": "scannetpp", "train_datasets": ["scannetpp"], "n_groups": 10,
                                              "n_val_scenes": 5}, "test_scannetpp_10_groups__train_scannetpp"),
}
SET_NET = {"width": 128, "blocks": 6, "max_matches": 512}
STEP = {**SET_NET, "iterations": 3, "damping_init_log_rotation": 4.0, "damping_init_log_translation": 0.5,
        "direction_weight_init_log": 3.0, "equal_weights_damping": 0.001}
# New - 2026-11-21: per variable: corrector, its parameters, the injected faults, the batch size, and how its values are named
CORRECTORS = {
    "match": ("keep_probability", {**SET_NET, "keep_threshold": 0.5}, {}, 128,
              lambda p: f"keep_probability_{p['width']}x{p['blocks']}__keep_{p['keep_threshold']:g}", lambda j: ""),
    "rotation": ("weighted_step", {**STEP, "bound_deg": 5.0, "other_bound_deg": 30.0},
                 {"min_deg": 2.0, "max_deg": 7.0, "per_natural": 1.0}, 128,
                 lambda p: f"weighted_step_{p['width']}x{p['blocks']}__bound_{p['bound_deg']:g}deg",
                 lambda j: f"__injected_{j['min_deg']:g}_{j['max_deg']:g}deg"),
    "translation": ("weighted_step", {**STEP, "bound_deg": 15.0, "other_bound_deg": 10.0},
                    {"min_deg": 5.0, "max_deg": 20.0, "per_natural": 1.0}, 128,
                    lambda p: f"weighted_step_{p['width']}x{p['blocks']}__bound_{p['bound_deg']:g}deg",
                    lambda j: f"__injected_{j['min_deg']:g}_{j['max_deg']:g}deg"),
    "depth": ("residual_unet", {"channels": [32, 64, 96], "bound": 0.15, "consistency_clamp": 1.0},
              {"min_log_scale": 0.05, "max_log_scale": 0.15, "max_field": 0.05, "field_grid": 4, "per_natural": 1.0}, 32,
              lambda p: f"residual_unet_{'_'.join(map(str, p['channels']))}__bound_{p['bound']:g}",
              lambda j: f"__injected_scale_{j['min_log_scale']:g}_{j['max_log_scale']:g}_field_{j['max_field']:g}"),
}
TRAINING = {"optimizer_params": {"lr": 0.0003, "weight_decay": 0.0001}, "grad_clip_norm": 1.0, "max_epochs": 100, "patience": 15}
# New - 2026-11-22: the four-flag diagnoser whose held-out predictions switch the correctors of the second stage
DIAGNOSER = ("{prefix}__evidence_and_normals__evidence_v2_context__fault_flags__absolute_depth_0.05_rot_2_tdir_5"
             "_match_0.2__multilabel_mlp_64_64__flag_at_0.5__{split}__seed_{seed}")
VIEW = {"view_reduction": "median", "view_flag_at": 0.5}
STAGES = ["true_labels", "diagnoser_flags"]


def thresholds_label(t: dict) -> str:
    return (f"absolute_depth_{t['depth_abs_rel']:g}_rot_{t['rotation_deg']:g}_tdir_{t['translation_direction_deg']:g}"
            f"_match_{t['match_outlier_frac']:g}")


# New - 2026-11-27
def prefix(backbone: str) -> str:
    assert backbone in BACKBONES, f"unknown backbone '{backbone}'; known: {BACKBONES}"
    return f"{backbone}__known_intrinsics"


def inputs_name(backbone: str) -> str:
    name = f"{prefix(backbone)}__tau_vis_0.5__normals__88x128__log_ratio_step_0.0001"
    assert os.path.isfile(os.path.join(ROOT, "configs", "corrector_inputs", f"{name}.json")), f"no corrector inputs config '{name}'"
    return name


def diagnosis(backbone: str, dataset: str, seed: int) -> dict:
    name = DIAGNOSER.format(prefix=prefix(backbone), split=SPLITS[dataset][2], seed=seed)
    assert os.path.isfile(os.path.join(ROOT, "configs", "diagnoser", f"{name}.json")), f"no diagnoser config '{name}'"
    return {"diagnoser": name, **VIEW}


def first_stage_name(backbone: str, variable: str, dataset: str, seed: int) -> str:
    _, params, injection, _, label, injected = CORRECTORS[variable]
    return (f"{prefix(backbone)}__{variable}__{label(params)}{injected(injection) if injection else ''}"
            f"__{thresholds_label(THRESHOLDS)}__{SPLITS[dataset][2]}__seed_{seed}")


# New - 2026-11-21: one trained-corrector config per variable for a dataset and a seed; each file is named after its values
# New - 2026-11-22: stage 'diagnoser_flags' = the same correctors switched by the diagnoser's flags, reading its probabilities,
# with no injected faults, each round starting from the same round of the true-label config
def main() -> None:
    p = argparse.ArgumentParser()
    # New - 2026-11-27
    p.add_argument("--backbone", choices=BACKBONES, required=True)
    p.add_argument("--dataset", choices=sorted(SPLITS), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--stage", choices=STAGES, default="true_labels")
    p.add_argument("--out-dir", default=os.path.join(ROOT, "configs", "trained_correctors"))
    a = p.parse_args()
    splitter, splitter_params, split_label = SPLITS[a.dataset]
    os.makedirs(a.out_dir, exist_ok=True)
    for variable, (corrector, params, injection, batch_size, label, _) in CORRECTORS.items():
        cfg = {"variable": variable, "corrector": corrector, "corrector_params": params, "inputs": inputs_name(a.backbone),
               "thresholds": THRESHOLDS, "injection": injection, "splitter": splitter, "splitter_params": splitter_params,
               **TRAINING, "batch_size": batch_size, "seed": a.seed}
        name = first_stage_name(a.backbone, variable, a.dataset, a.seed)
        if a.stage == "diagnoser_flags":
            cfg.update({"corrector_params": {**params, "diagnosis_inputs": True}, "injection": {}, "switch": "diagnoser_flags",
                        "diagnosis": diagnosis(a.backbone, a.dataset, a.seed), "init_from": name})
            name = (f"{prefix(a.backbone)}__{variable}__{label(params)}__switch_diagnoser_flags__reads_diagnosis__from_true_labels"
                    f"__{thresholds_label(THRESHOLDS)}__{split_label}__seed_{a.seed}")
        path = os.path.join(a.out_dir, f"{name}.json")
        with open(path, "w") as f:
            json.dump(cfg, f, indent=2)
            f.write("\n")
        print(path, flush=True)


if __name__ == "__main__":
    main()
