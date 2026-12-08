from __future__ import annotations

import argparse
import json
import os

from make_corrector_configs import BACKBONES, ROOT, SPLITS, VIEW, diagnosis

GATE = "mlp_16__calibration_scenes_0.2__max_risk_0.1__seed_0"
# switch, what the gate reads, whether the pipeline uses the diagnoser
PIPELINES = [("true_labels", "evidence", False), ("everywhere", "evidence", False), ("diagnoser_flags", "evidence", True),
             ("diagnoser_flags", "evidence_and_diagnosis", True), ("everywhere", "evidence_and_diagnosis", True)]


# New - 2026-11-22: the ways of running the correctors that are compared, each as one config named after its values
def main() -> None:
    p = argparse.ArgumentParser()
    # New - 2026-11-27: the diagnosis names its backbone; the VGGT-1B configs written before 2026-11-27 lack it in their names
    p.add_argument("--backbone", choices=BACKBONES, required=True)
    p.add_argument("--dataset", choices=sorted(SPLITS), required=True)
    p.add_argument("--seed", type=int, required=True, help="seed of the diagnoser whose predictions are the diagnosis")
    p.add_argument("--out-dir", default=os.path.join(ROOT, "configs", "pipelines"))
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    label = (f"{a.backbone}__multilabel_mlp_64_64_with_normals__{SPLITS[a.dataset][2]}__seed_{a.seed}"
             f"__view_{VIEW['view_reduction']}_{VIEW['view_flag_at']:g}")
    for switch, gate_inputs, diagnosed in PIPELINES:
        cfg = {"gate": GATE, "switch": switch, "gate_inputs": gate_inputs,
               "diagnosis": diagnosis(a.backbone, a.dataset, a.seed) if diagnosed else {}}
        name = f"{switch}__gate_reads_{gate_inputs}__gate_{GATE}" + (f"__diagnosis_{label}" if diagnosed else "")
        path = os.path.join(a.out_dir, f"{name}.json")
        with open(path, "w") as f:
            json.dump(cfg, f, indent=2)
            f.write("\n")
        print(path, flush=True)


if __name__ == "__main__":
    main()
